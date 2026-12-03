# Unified Image Forgery Analysis — Cloud Inference API

Standalone FastAPI + TorchScript inference server running the compiled `epoch_020_executable.pt` model (`DINOv3 ViT-S/16 + LoRA + Copy-Move Branch`) on CPU.

- **Endpoints**: `GET /api/health`, `GET /api/samples`, `POST /api/classify`, `POST /api/classify_sample/{sample_id}`
- **Render Blueprint**: Includes `Dockerfile` + `render.yaml` (`plan: free`, `runtime: docker`, single worker, ~407 MB peak RSS).
- **Web UI**: Also serves the bundled frontend from `web/` at `/`.
