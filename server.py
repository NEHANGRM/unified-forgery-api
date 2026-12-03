"""
Lightweight Cloud Inference Server for Epoch 20 TorchScript Executable.

Memory-optimized (~370 MB RSS on CPU) so it fits inside 512 MB free-tier hosts
(Render Free Docker, SnapDeploy, etc.) without torchvision, scipy, or matplotlib.
Loads epoch_020_executable.pt directly via torch.jit.load and exposes /api/health,
/api/samples, /api/classify, and /api/classify_sample/{sample_id}, plus serves web/.
"""

import base64
import gc
import io
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageOps

torch.set_num_threads(1)

TYPES = ["copy_move", "splicing", "inpainting"]
APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "epoch_020_executable.pt"
METRICS_PATH = APP_DIR / "val_metrics_epoch20.json"
SAMPLES_DIR = APP_DIR / "demo_samples"
WEB_DIR = APP_DIR / "web"

IMAGE_SIZE = 512
TAU_DET = 0.50
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _build_lut(stops: List[Tuple[int, int, int]]) -> np.ndarray:
    """Build a 256x3 uint8 colormap lookup table by linear interpolation."""
    anchors = np.linspace(0.0, 255.0, len(stops))
    xs = np.arange(256, dtype=np.float32)
    stops_arr = np.array(stops, dtype=np.float32)
    lut = np.stack([np.interp(xs, anchors, stops_arr[:, ch]) for ch in range(3)], axis=1)
    return np.clip(lut, 0, 255).astype(np.uint8)


# Perceptually ordered heat/affinity palettes matching Turbo & Inferno
_TURBO_LUT = _build_lut([
    (48, 18, 59), (65, 69, 171), (70, 134, 250), (40, 188, 235),
    (50, 242, 152), (164, 252, 60), (238, 207, 58), (251, 126, 33),
    (208, 47, 5), (122, 4, 3),
])
_INFERNO_LUT = _build_lut([
    (0, 0, 4), (31, 12, 72), (85, 15, 109), (136, 34, 106),
    (186, 54, 85), (227, 89, 51), (249, 140, 10), (249, 201, 50),
    (252, 255, 164),
])


def _apply_lut(norm_0_1: np.ndarray, lut: np.ndarray) -> np.ndarray:
    idx = np.clip((norm_0_1 * 255.0).astype(np.int32), 0, 255)
    return lut[idx]


def _extract_bounding_boxes(binary_mask: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Find bounding boxes (ymin, xmin, ymax, xmax) of 4-connected components via run union-find."""
    h, w = binary_mask.shape
    parent: List[int] = []
    boxes: List[List[int]] = []  # [ymin, xmin, ymax, xmax]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> int:
        ra, rb = find(a), find(b)
        if ra == rb:
            return ra
        if ra > rb:
            ra, rb = rb, ra
        parent[rb] = ra
        ba, bb = boxes[ra], boxes[rb]
        if bb[0] < ba[0]:
            ba[0] = bb[0]
        if bb[1] < ba[1]:
            ba[1] = bb[1]
        if bb[2] > ba[2]:
            ba[2] = bb[2]
        if bb[3] > ba[3]:
            ba[3] = bb[3]
        return ra

    prev_runs: List[Tuple[int, int, int]] = []
    for y in range(h):
        row = binary_mask[y]
        if not np.any(row):
            prev_runs = []
            continue
        padded = np.concatenate(([False], row, [False]))
        starts = np.flatnonzero(~padded[:-1] & padded[1:])
        ends = np.flatnonzero(padded[:-1] & ~padded[1:])
        cur_runs: List[Tuple[int, int, int]] = []
        pi = 0
        plen = len(prev_runs)
        for s_raw, e_raw in zip(starts, ends):
            s, e = int(s_raw), int(e_raw)
            lbl = len(parent)
            parent.append(lbl)
            boxes.append([y, s, y + 1, e])
            while pi < plen and prev_runs[pi][1] <= s:
                pi += 1
            k = pi
            while k < plen and prev_runs[k][0] < e:
                lbl = union(lbl, prev_runs[k][2])
                k += 1
            cur_runs.append((s, e, lbl))
        prev_runs = cur_runs

    roots = {find(i) for i in range(len(parent))}
    return [(boxes[r][0], boxes[r][1], boxes[r][2], boxes[r][3]) for r in sorted(roots)]


class StandaloneClassifier:
    """Self-contained TorchScript forensic classifier using minimal RAM."""

    def __init__(self, model_path: Path, image_size: int = IMAGE_SIZE):
        self.device = torch.device("cpu")
        self.image_size = image_size
        self.checkpoint_name = model_path.name
        self.epoch = 20
        self.best_score = 0.8476

        self.model = torch.jit.load(str(model_path), map_location="cpu")
        self.model.eval()

    @staticmethod
    def _pil_to_base64(img: Image.Image, fmt: str = "JPEG", quality: int = 92) -> str:
        buf = io.BytesIO()
        img.save(buf, format=fmt, quality=quality)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
        return f"data:{mime};base64,{b64}"

    def _preprocess(self, pil_resized: Image.Image) -> torch.Tensor:
        arr = np.asarray(pil_resized, dtype=np.float32) / 255.0
        arr = (arr - MEAN) / STD
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0)

    def _build_localizations(
        self,
        mask_prob: np.ndarray,
        orig_pil: Image.Image,
        is_tampered: bool,
    ) -> Tuple[Image.Image, Image.Image, Image.Image, List[Dict[str, Any]], float]:
        orig_w, orig_h = orig_pil.size
        pil_resized = orig_pil.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        orig_arr = np.array(pil_resized)

        norm_map = np.clip(mask_prob, 0.0, 1.0)
        if not is_tampered:
            norm_map = norm_map * 0.15

        colored_map = _apply_lut(norm_map, _TURBO_LUT)
        heatmap_pil = Image.fromarray(colored_map)

        alpha = 0.50 if is_tampered else 0.25
        overlay_arr = (orig_arr * (1.0 - alpha) + colored_map * alpha).astype(np.uint8)
        overlay_pil = Image.fromarray(overlay_arr)

        bbox_pil = pil_resized.copy()
        draw = ImageDraw.Draw(bbox_pil)
        detected_boxes: List[Dict[str, Any]] = []

        peak_val = float(np.max(mask_prob))
        area_thresh = 0.50 if peak_val >= 0.50 else max(0.35, peak_val * 0.65)

        if is_tampered:
            binary_mask = norm_map >= area_thresh
            raw_boxes = _extract_bounding_boxes(binary_mask)
            total_pixels = self.image_size * self.image_size

            for idx, (ymin, xmin, ymax, xmax) in enumerate(raw_boxes):
                w_box = xmax - xmin
                h_box = ymax - ymin
                area_pct = ((w_box * h_box) / total_pixels) * 100.0
                if area_pct < 0.35:
                    continue

                region_peak = float(np.max(norm_map[ymin:ymax, xmin:xmax]))
                detected_boxes.append({
                    "box_norm": [
                        round(xmin / self.image_size, 3),
                        round(ymin / self.image_size, 3),
                        round(xmax / self.image_size, 3),
                        round(ymax / self.image_size, 3),
                    ],
                    "box_orig": [
                        int(xmin * (orig_w / self.image_size)),
                        int(ymin * (orig_h / self.image_size)),
                        int(xmax * (orig_w / self.image_size)),
                        int(ymax * (orig_h / self.image_size)),
                    ],
                    "area_pct": round(area_pct, 2),
                    "peak_intensity": round(region_peak, 3),
                })

                draw.rectangle([xmin, ymin, xmax, ymax], outline=(239, 68, 68), width=3)
                c_len = min(16, w_box // 3, h_box // 3)
                for p1, p2 in [
                    ((xmin, ymin), (xmin + c_len, ymin)),
                    ((xmin, ymin), (xmin, ymin + c_len)),
                    ((xmax, ymin), (xmax - c_len, ymin)),
                    ((xmax, ymin), (xmax, ymin + c_len)),
                    ((xmin, ymax), (xmin + c_len, ymax)),
                    ((xmin, ymax), (xmin, ymax - c_len)),
                    ((xmax, ymax), (xmax - c_len, ymax)),
                    ((xmax, ymax), (xmax, ymax - c_len)),
                ]:
                    draw.line([p1, p2], fill=(251, 191, 36), width=4)

                tag = f"TAMPERED #{idx+1} ({region_peak*100:.0f}%)"
                draw.rectangle([xmin, max(0, ymin - 18), min(self.image_size, xmin + 130), ymin], fill=(239, 68, 68))
                draw.text((xmin + 4, max(1, ymin - 16)), tag, fill=(255, 255, 255))

        return heatmap_pil, overlay_pil, bbox_pil, detected_boxes, area_thresh

    def _cm_affinity_b64(self, cm_map_logits: torch.Tensor) -> str:
        cm_np = torch.sigmoid(cm_map_logits).squeeze().detach().cpu().numpy()
        cm_norm = (cm_np - cm_np.min()) / (cm_np.max() - cm_np.min() + 1e-8)
        cm_pil = Image.fromarray((cm_norm * 255).astype(np.uint8)).resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        cm_colored = _apply_lut(np.asarray(cm_pil, dtype=np.float32) / 255.0, _INFERNO_LUT)
        return self._pil_to_base64(Image.fromarray(cm_colored))

    def predict_bytes(self, image_bytes: bytes, filename: str = "uploaded_image") -> Dict[str, Any]:
        t0 = time.time()
        orig_pil = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
        orig_dims = orig_pil.size
        pil_resized = orig_pil.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        tensor_img = self._preprocess(pil_resized)

        with torch.no_grad():
            mask_logits, det_logit, type_logits, cm_map_logits = self.model(tensor_img)

        p_forged = float(torch.sigmoid(det_logit).item())
        is_tampered = p_forged >= TAU_DET
        verdict = "Tampered" if is_tampered else "Authentic"
        det_conf = round((p_forged if is_tampered else (1.0 - p_forged)) * 100.0, 2)

        type_probs_raw = torch.sigmoid(type_logits).squeeze(0).cpu().numpy()
        type_probs = {t: float(type_probs_raw[i]) for i, t in enumerate(TYPES)}
        primary_idx = int(np.argmax(type_probs_raw))
        primary_key = TYPES[primary_idx]
        display_map = {"copy_move": "Copy-Move", "splicing": "Splicing", "inpainting": "Inpainting"}
        primary_display = display_map[primary_key] if is_tampered else "Authentic"
        primary_conf = round(float(type_probs_raw[primary_idx]) * 100.0, 2)

        mask_prob = torch.sigmoid(mask_logits).squeeze().cpu().numpy()
        heatmap_pil, overlay_pil, bbox_pil, detected_boxes, area_thresh = self._build_localizations(
            mask_prob, orig_pil, is_tampered
        )

        peak_anomaly = round(float(np.max(mask_prob)), 3)
        tampered_area_pct = round(float(np.mean(mask_prob >= area_thresh) * 100.0), 2) if is_tampered else 0.0
        bin_arr = (mask_prob >= area_thresh).astype(np.uint8) * 255 if is_tampered else np.zeros_like(mask_prob, dtype=np.uint8)
        binary_mask_pil = Image.fromarray(bin_arr).convert("RGB")
        cm_b64 = self._cm_affinity_b64(cm_map_logits)

        del mask_logits, det_logit, type_logits, cm_map_logits, tensor_img
        gc.collect()

        latency_ms = round((time.time() - t0) * 1000.0, 1)

        return {
            "status": "success",
            "filename": filename,
            "framework": "Unified Multi-Task Forensic ViT (DINOv3 ViT-S/16 + LoRA + Copy-Move Branch)",
            "verdict": verdict,
            "verdict_code": 1 if is_tampered else 0,
            "is_tampered": is_tampered,
            "confidence_score": det_conf,
            "detection": {
                "verdict": verdict,
                "confidence": det_conf,
                "authentic_probability": round((1.0 - p_forged) * 100.0, 2),
                "tampered_probability": round(p_forged * 100.0, 2),
            },
            "forgery_classification": {
                "predicted_type": primary_display,
                "predicted_key": primary_key if is_tampered else "authentic",
                "confidence": primary_conf,
                "breakdown": {
                    "copy_move": round(type_probs["copy_move"] * 100.0, 2),
                    "splicing": round(type_probs["splicing"] * 100.0, 2),
                    "inpainting": round(type_probs["inpainting"] * 100.0, 2),
                },
            },
            "localization": {
                "tampered_area_percentage": tampered_area_pct,
                "peak_anomaly_score": peak_anomaly,
                "regions_detected_count": len(detected_boxes),
                "bounding_boxes": detected_boxes,
            },
            "metadata": {
                "original_dimensions": list(orig_dims),
                "input_resolution": [self.image_size, self.image_size],
                "patches_grid": [self.image_size // 16, self.image_size // 16],
                "inference_time_ms": latency_ms,
                "device": str(self.device),
                "checkpoint": self.checkpoint_name,
                "epoch": self.epoch,
                "model_name": f"DINOv3 ViT-S/16 + LoRA ({self.checkpoint_name})",
            },
            "visualizations": {
                "original": self._pil_to_base64(pil_resized),
                "heatmap": self._pil_to_base64(heatmap_pil),
                "overlay": self._pil_to_base64(overlay_pil),
                "binary_mask": self._pil_to_base64(binary_mask_pil, fmt="PNG"),
                "bounding_box": self._pil_to_base64(bbox_pil),
                "cm_affinity": cm_b64,
            },
        }


app = FastAPI(title="Unified Image Forgery Analysis Cloud API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

classifier: Optional[StandaloneClassifier] = None


@app.on_event("startup")
def on_startup():
    global classifier
    classifier = StandaloneClassifier(MODEL_PATH)
    print(f"[INFO] Cloud server loaded {MODEL_PATH.name} on {classifier.device}", flush=True)


@app.get("/api/health")
async def health_check():
    val_metrics = None
    if METRICS_PATH.is_file():
        try:
            val_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "status": "online",
        "engine": "Unified Multi-Task Forensic ViT (DINOv3 ViT-S/16 + LoRA + Copy-Move Branch)",
        "backbone": "DINOv3 ViT-S/16 + LoRA (r=64, alpha=128) + Copy-Move Self-Correlation",
        "checkpoint": classifier.checkpoint_name if classifier else "uninitialized",
        "epoch": classifier.epoch if classifier else None,
        "best_score": classifier.best_score if classifier else None,
        "device": str(classifier.device) if classifier else "uninitialized",
        "model_loaded": classifier is not None,
        "val_metrics": val_metrics,
        "classes": {
            "stage_1": ["Authentic", "Tampered"],
            "stage_2": ["Copy-Move", "Splicing", "Inpainting"],
        },
    }


@app.get("/api/samples")
async def list_samples():
    if not SAMPLES_DIR.is_dir():
        return {"samples": []}
    samples_meta = [
        {
            "id": "copymove_dining_clone",
            "filename": "copymove_dining_clone.jpg",
            "title": "Living Room Copy-Move Clone",
            "category": "Copy-Move",
            "description": "Duplicated dining table and subject cloned across the left wall with feathered blending.",
            "expected": "Tampered (Copy-Move)",
        },
        {
            "id": "splicing_alpine_composite",
            "filename": "splicing_alpine_composite.jpg",
            "title": "Alpine Slope Spliced Scene",
            "category": "Splicing",
            "description": "Cross-camera interior composite spliced onto an outdoor alpine ski photograph with JPEG/frequency mismatch.",
            "expected": "Tampered (Splicing)",
        },
        {
            "id": "inpainting_bridge_sky",
            "filename": "inpainting_bridge_sky.jpg",
            "title": "Harbour Sky Inpainted Removal",
            "category": "Inpainting",
            "description": "Two aircraft seamlessly removed from cloudy harbour sky using harmonic diffusion inpainting.",
            "expected": "Tampered (Inpainting)",
        },
        {
            "id": "authentic_bedroom_interior",
            "filename": "authentic_bedroom_interior.jpg",
            "title": "Authentic Bedroom Interior",
            "category": "Authentic",
            "description": "Unmodified natural indoor photograph with consistent camera noise and coherent lighting.",
            "expected": "Authentic",
        },
        {
            "id": "authentic_baseball_field",
            "filename": "authentic_baseball_field.jpg",
            "title": "Authentic Baseball Field",
            "category": "Authentic",
            "description": "Original unmanipulated outdoor action photograph with natural sensor noise and motion blur.",
            "expected": "Authentic",
        },
    ]
    out = []
    for s in samples_meta:
        fp = SAMPLES_DIR / s["filename"]
        if fp.is_file():
            with Image.open(fp) as im:
                thumb = im.copy()
                thumb.thumbnail((180, 180))
                buf = io.BytesIO()
                thumb.save(buf, format="JPEG", quality=80)
                s["thumbnail_base64"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
            out.append(s)
    return {"samples": out}


@app.post("/api/classify")
async def classify_upload(file: UploadFile = File(...)):
    if not classifier:
        raise HTTPException(status_code=503, detail="Model still initializing")
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty upload")
    try:
        with Image.open(io.BytesIO(contents)) as im:
            im.verify()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")
    return JSONResponse(content=classifier.predict_bytes(contents, filename=file.filename or "upload.jpg"))


@app.post("/api/classify_sample/{sample_id}")
async def classify_sample(sample_id: str):
    if not classifier:
        raise HTTPException(status_code=503, detail="Model still initializing")
    fp = (SAMPLES_DIR / f"{Path(sample_id).name}.jpg").resolve()
    if not str(fp).startswith(str(SAMPLES_DIR.resolve())) or not fp.is_file():
        raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")
    res = classifier.predict_bytes(fp.read_bytes(), filename=fp.name)
    res["is_sample"] = True
    return JSONResponse(content=res)


if (WEB_DIR / "css").is_dir():
    app.mount("/css", StaticFiles(directory=str(WEB_DIR / "css")), name="css")
if (WEB_DIR / "js").is_dir():
    app.mount("/js", StaticFiles(directory=str(WEB_DIR / "js")), name="js")


@app.get("/")
async def serve_index():
    idx = WEB_DIR / "index.html"
    if idx.is_file():
        return FileResponse(str(idx))
    return {"status": "online", "message": "Forensic Inference API Ready", "health": "/api/health"}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
