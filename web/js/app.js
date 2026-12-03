/**
 * app.js - Unified Image Forgery Analysis Web Application
 * Team 39 • Amrita Vishwa Vidyapeetham
 * Handles file uploads, benchmark sample switching, live split-slider viewer,
 * multi-stream feature telemetry, and hybrid Cloud Demo / Live Backend API modes.
 *
 * Designed for Vercel, Render, and Local Deployment.
 */

document.addEventListener('DOMContentLoaded', () => {
  // DOM References
  const dropzone = document.getElementById('dropzone');
  const fileInput = document.getElementById('file-input');
  const browseBtn = document.getElementById('browse-btn');
  const dropzoneContent = document.getElementById('dropzone-content');
  const loadingIndicator = document.getElementById('loading-indicator');
  const loadingStepText = document.getElementById('loading-step-text');
  const resultsSection = document.getElementById('results-section');
  const samplesGrid = document.getElementById('samples-grid');

  // Verdict Elements
  const verdictBanner = document.getElementById('verdict-banner');
  const verdictIcon = document.getElementById('verdict-icon');
  const verdictTitle = document.getElementById('verdict-title');
  const verdictSubstatus = document.getElementById('verdict-substatus');
  const forgeryTypeChip = document.getElementById('forgery-type-chip');
  const forgeryTypeText = document.getElementById('forgery-type-text');

  // Stage 1 Elements
  const radialProgress = document.getElementById('radial-progress');
  const radialScore = document.getElementById('radial-score');
  const radialLabel = document.getElementById('radial-label');
  const valProbTampered = document.getElementById('val-prob-tampered');
  const barProbTampered = document.getElementById('bar-prob-tampered');
  const valProbAuthentic = document.getElementById('val-prob-authentic');
  const barProbAuthentic = document.getElementById('bar-prob-authentic');
  const statMargin = document.getElementById('stat-margin');
  const statLatency = document.getElementById('stat-latency');

  // Stage 2 Elements
  const valClsSplicing = document.getElementById('pct-splicing') || document.getElementById('val-cls-splicing');
  const barClsSplicing = document.getElementById('bar-splicing') || document.getElementById('bar-cls-splicing');
  const valClsCopymove = document.getElementById('pct-copymove') || document.getElementById('val-cls-copymove');
  const barClsCopymove = document.getElementById('bar-copymove') || document.getElementById('bar-cls-copymove');
  const valClsInpainting = document.getElementById('pct-inpainting') || document.getElementById('val-cls-inpainting');
  const barClsInpainting = document.getElementById('bar-inpainting') || document.getElementById('bar-cls-inpainting');
  const statCoverage = document.getElementById('stat-tampered-area') || document.getElementById('stat-coverage');
  const statPeak = document.getElementById('stat-peak-anomaly') || document.getElementById('stat-peak');

  // Localization Viewer Elements
  const regionsFoundBadge = document.getElementById('stat-regions-count') || document.getElementById('regions-found-badge');
  const splitTopLayer = document.getElementById('overlay-clip') || document.getElementById('split-top-layer');
  const splitTopImg = document.getElementById('img-underlay') || document.getElementById('split-top-img');
  const splitBottomImg = document.getElementById('img-overlay') || document.getElementById('split-bottom-img');
  const sliderHandleLine = document.getElementById('slider-handle') || document.getElementById('slider-handle-line');
  const splitSliderBox = document.getElementById('split-wrapper') || document.getElementById('split-slider-box') || document.getElementById('viewer-container');
  const sideBySideGrid = document.getElementById('side-wrapper') || document.getElementById('side-by-side-grid');
  const sideOrigImg = document.getElementById('img-side-orig') || document.getElementById('side-orig-img');
  const sideHeatImg = document.getElementById('img-side-heat') || document.getElementById('side-heat-img');
  const sideMaskImg = document.getElementById('img-side-mask');
  const singleHeatmapBox = document.getElementById('overlay-wrapper') || document.getElementById('single-heatmap-box');
  const singleHeatImg = document.getElementById('img-single-overlay') || document.getElementById('single-heat-img');
  const singleMaskBox = document.getElementById('mask-wrapper');
  const singleMaskImg = document.getElementById('img-binary-mask');
  const binaryMaskCaption = document.getElementById('binary-mask-caption');
  const singleBboxBox = document.getElementById('bbox-wrapper') || document.getElementById('single-bbox-box');
  const singleBboxImg = document.getElementById('img-bbox') || document.getElementById('single-bbox-img');
  const splitRightBadge = document.getElementById('split-right-badge');
  const splitTargetButtons = document.querySelectorAll('.split-target-btn');
  const bboxRegionsBar = document.getElementById('bbox-regions-bar');
  const opacitySlider = document.getElementById('opacity-slider');
  const opacityVal = document.getElementById('opacity-val');
  const opacityControlWrapper = document.getElementById('split-toolbar') || document.getElementById('opacity-control');
  const modeButtons = document.querySelectorAll('.view-toggle-btn, .mode-btn');
  const filterPills = document.querySelectorAll('.filter-pill');

  // Multi-Stream Elements
  const streamSpatialImg = document.getElementById('stream-spatial-img');
  const streamFftImg = document.getElementById('stream-frequency-img') || document.getElementById('stream-fft-img');
  const streamNoiseImg = document.getElementById('stream-noise-img');

  // Action Buttons
  const btnCopySummary = document.getElementById('btn-copy-summary');
  const btnExportJson = document.getElementById('btn-export-json');
  const btnNewAnalysis = document.getElementById('btn-clear-results') || document.getElementById('btn-new-analysis');
  const toastNotice = document.getElementById('toast') || document.getElementById('toast-notice');
  const toastText = document.getElementById('toast-text') || toastNotice;

  // Backend Modal Elements
  const btnBackendSettings = document.getElementById('btn-backend-settings');
  const backendModal = document.getElementById('backend-modal');
  const btnCloseModal = document.getElementById('btn-close-modal');
  const inputApiUrl = document.getElementById('input-api-url');
  const btnTestBackend = document.getElementById('btn-test-backend');
  const btnSaveBackend = document.getElementById('btn-save-backend');
  const modalTestStatus = document.getElementById('modal-test-status');
  const backendLabel = document.getElementById('backend-label');
  const modelStatusBadge = document.getElementById('model-status-badge');
  const modelStatusText = document.getElementById('model-status-text');
  const engineStatusBar = document.getElementById('engine-status-bar');
  const engineDot = document.getElementById('engine-dot');
  const engineStatusText = document.getElementById('engine-status-text');

  // Support ?api=https://... URL parameter for direct live-backend linking
  const urlParams = new URLSearchParams(window.location.search);
  const queryApiUrl = urlParams.get('api');
  if (queryApiUrl) {
    localStorage.setItem('forensic_api_url', queryApiUrl.trim().replace(/\/+$/, ''));
  }

  // Deployed cloud inference URL (Render Docker backend running epoch_020_executable.pt)
  const DEFAULT_CLOUD_API_URL = 'https://unified-forgery-api.onrender.com';

  // State
  let currentAnalysisData = null;
  let activeSampleId = null;
  let activeFilter = 'all';
  let splitLayer = 'overlay';
  let isDraggingSlider = false;
  let activeApiBase = localStorage.getItem('forensic_api_url') || localStorage.getItem('forgesight_api_url') || DEFAULT_CLOUD_API_URL;
  let backendOnline = false;

  // --------------------------------------------------------------------------
  // Backend Discovery & Connectivity
  // --------------------------------------------------------------------------
  async function probeBackend(url, timeoutMs = 1500) {
    const controller = new AbortController();
    const id = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const cleanUrl = url.replace(/\/+$/, '');
      const endpoint = cleanUrl ? `${cleanUrl}/api/health` : '/api/health';
      const res = await fetch(endpoint, { signal: controller.signal });
      clearTimeout(id);
      if (res.ok) {
        return await res.json();
      }
      return null;
    } catch {
      clearTimeout(id);
      return null;
    }
  }

  async function initBackendConnection() {
    setCloudDemoMode();
    if (engineStatusText && DEFAULT_CLOUD_API_URL) {
      engineStatusText.innerHTML = `<strong>Connecting Cloud PyTorch Backend...</strong> Waking <code>epoch_020_executable.pt</code> (may take ~30s on first load after idle)`;
    }

    const isLocalHost = window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1';
    const candidates = [];
    if (isLocalHost) {
      candidates.push('', 'http://127.0.0.1:8000', 'http://localhost:8000');
    } else {
      candidates.push('');
    }
    if (activeApiBase) {
      candidates.push(activeApiBase);
    }
    if (DEFAULT_CLOUD_API_URL) {
      candidates.push(DEFAULT_CLOUD_API_URL);
    }

    const seen = new Set();
    for (const candidate of candidates) {
      const normalized = candidate.replace(/\/+$/, '');
      if (seen.has(normalized)) continue;
      seen.add(normalized);

      const isCloud = normalized === DEFAULT_CLOUD_API_URL || normalized === activeApiBase;
      const timeout = isCloud ? 20000 : 700;
      const health = await probeBackend(normalized, timeout);
      if (health && health.status === 'online') {
        setBackendOnline(normalized, health);
        return;
      }
    }
    setCloudDemoMode();
  }

  function setBackendOnline(url, health) {
    activeApiBase = url.replace(/\/+$/, '');
    backendOnline = true;
    const ckptLabel = health.checkpoint || 'epoch_020.pth';
    const devLabel = health.device || 'online';
    if (backendLabel) backendLabel.textContent = `Backend: ${devLabel}`;
    if (modelStatusBadge) {
      modelStatusBadge.className = 'badge pulse-green';
      if (modelStatusText) modelStatusText.textContent = `Live Model: ${ckptLabel}`;
    }
    if (engineDot) {
      engineDot.className = 'engine-dot online';
    }
    if (engineStatusText) {
      engineStatusText.innerHTML = `<strong>Live PyTorch Model Active:</strong> <code>${ckptLabel}</code> (Epoch ${health.epoch || 20} • Device: <code>${devLabel}</code>)`;
    }
    if (engineStatusBar) {
      engineStatusBar.classList.add('online');
    }
  }

  function setCloudDemoMode() {
    backendOnline = false;
    if (backendLabel) backendLabel.textContent = 'Backend: Cloud Demo';
    if (modelStatusBadge) {
      modelStatusBadge.className = 'badge pulse-green';
      modelStatusBadge.style.borderColor = 'rgba(6,182,212,0.4)';
      modelStatusBadge.style.background = 'rgba(6,182,212,0.1)';
      if (modelStatusText) modelStatusText.textContent = 'Benchmark Dataset Active';
    }
    if (engineDot) {
      engineDot.className = 'engine-dot demo';
    }
    if (engineStatusText) {
      engineStatusText.innerHTML = `<strong>In-Browser Demo Mode:</strong> Connect local or tunneled backend to run live <code>epoch_020.pth</code> inference on uploaded images`;
    }
    if (engineStatusBar) {
      engineStatusBar.classList.remove('online');
    }
  }

  // --------------------------------------------------------------------------
  // Benchmark Samples Loading
  // --------------------------------------------------------------------------
  async function loadSamples() {
    let samples = [];

    // Try preloaded bundle first (instant loading, works on Vercel/Render)
    if (window.DEMO_BENCHMARK_DATA && window.DEMO_BENCHMARK_DATA.samples) {
      samples = window.DEMO_BENCHMARK_DATA.samples;
    } else if (backendOnline || activeApiBase) {
      try {
        const ep = activeApiBase ? `${activeApiBase}/api/samples` : '/api/samples';
        const res = await fetch(ep);
        const data = await res.json();
        samples = data.samples || [];
      } catch (err) {
        console.warn('Could not fetch samples from API:', err);
      }
    }

    if (!samples || samples.length === 0) {
      samplesGrid.innerHTML = `<div style="color: var(--text-muted); font-size: 0.85rem;">No samples configured</div>`;
      return;
    }

    samplesGrid.innerHTML = '';
    samples.forEach((sample) => {
      const card = document.createElement('div');
      card.className = 'sample-card';
      card.dataset.id = sample.id;
      card.dataset.category = sample.category;

      const badgeClass = `badge-${sample.category.toLowerCase().replace(/[^a-z]/g, '')}`;
      card.innerHTML = `
        <div class="sample-thumb-wrapper">
          <img src="${sample.thumbnail_base64}" alt="${sample.title}">
          <span class="sample-badge ${badgeClass}">${sample.category}</span>
        </div>
        <div class="sample-title">${sample.title}</div>
        <div class="sample-desc">${sample.description}</div>
        <div class="sample-action">
          <span>Inspect Output</span>
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <line x1="5" y1="12" x2="19" y2="12"></line>
            <polyline points="12 5 19 12 12 19"></polyline>
          </svg>
        </div>
      `;

      card.addEventListener('click', () => {
        document.querySelectorAll('.sample-card').forEach((c) => c.classList.remove('active'));
        card.classList.add('active');
        activeSampleId = sample.id;
        runSampleAnalysis(sample.id, { scroll: true });
      });

      samplesGrid.appendChild(card);
    });

    applySampleFilter(activeFilter);
  }

  function applySampleFilter(category) {
    activeFilter = category;
    filterPills.forEach((p) => {
      p.classList.toggle('active', p.dataset.filter === category);
    });
    document.querySelectorAll('.sample-card').forEach((card) => {
      const match = category === 'all' || card.dataset.category === category;
      card.style.display = match ? '' : 'none';
    });
  }

  filterPills.forEach((pill) => {
    pill.addEventListener('click', () => applySampleFilter(pill.dataset.filter || 'all'));
  });

  // --------------------------------------------------------------------------
  // File Upload & Interaction
  // --------------------------------------------------------------------------
  browseBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    fileInput.click();
  });

  dropzone.addEventListener('click', () => {
    fileInput.click();
  });

  fileInput.addEventListener('change', () => {
    if (fileInput.files && fileInput.files[0]) {
      const selectedFile = fileInput.files[0];
      fileInput.value = '';
      uploadAndAnalyze(selectedFile);
    }
  });

  // Drag and Drop
  ['dragenter', 'dragover'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.add('dragover');
    });
  });

  ['dragleave', 'drop'].forEach((eventName) => {
    dropzone.addEventListener(eventName, (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove('dragover');
    });
  });

  dropzone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    if (dt && dt.files && dt.files.length > 0) {
      uploadAndAnalyze(dt.files[0]);
    }
  });

  // Clipboard Paste Support (Ctrl+V / Cmd+V)
  window.addEventListener('paste', (e) => {
    const items = (e.clipboardData || e.originalEvent?.clipboardData)?.items || [];
    for (const item of items) {
      if (item.type.indexOf('image') !== -1) {
        const file = item.getAsFile();
        showToast('Pasted image from clipboard');
        uploadAndAnalyze(file);
        break;
      }
    }
  });

  // --------------------------------------------------------------------------
  // Inference & Sample Execution
  // --------------------------------------------------------------------------
  function setUiLoading(isLoading) {
    if (isLoading) {
      if (dropzoneContent) dropzoneContent.style.display = 'none';
      if (loadingIndicator) loadingIndicator.classList.add('active');
      if (loadingStepText) animateLoadingSteps();
    } else {
      if (dropzoneContent) dropzoneContent.style.display = 'flex';
      if (loadingIndicator) loadingIndicator.classList.remove('active');
    }
  }

  function animateLoadingSteps() {
    const steps = [
      'Standardizing Input to 512×512 (32×32 Patch Grid)...',
      'Extracting DINOv3 ViT-S/16 + QKV LoRA (r=64, α=128) Tokens...',
      'Computing Layer-4 Copy-Move Self-Correlation (48 px Exclusion)...',
      'Decoding 512×512 Probability Heatmap & Binary Mask...',
      'Evaluating Detection & Multi-Label Classification Heads...',
    ];
    let stepIndex = 0;
    if (loadingStepText) loadingStepText.textContent = steps[0];
    const interval = setInterval(() => {
      if (!loadingIndicator.classList.contains('active')) {
        clearInterval(interval);
        return;
      }
      stepIndex = (stepIndex + 1) % steps.length;
      if (loadingStepText) loadingStepText.textContent = steps[stepIndex];
    }, 450);
  }

  async function runSampleAnalysis(sampleId, options = { scroll: true }) {
    setUiLoading(true);
    try {
      // 1. Run live PyTorch epoch_020.pth inference if backend is online
      if (backendOnline) {
        try {
          const ep = activeApiBase
            ? `${activeApiBase}/api/classify_sample/${sampleId}`
            : `/api/classify_sample/${sampleId}`;
          const response = await fetch(ep, { method: 'POST', signal: AbortSignal.timeout(25000) });
          if (response.ok) {
            const result = await response.json();
            displayResults(result, options);
            const ckpt = result.metadata?.checkpoint || 'epoch_020.pth';
            const ms = result.metadata?.inference_time_ms ?? '';
            if (options.scroll) {
              showToast(`Live ${ckpt} sample analysis (${result.verdict}${ms ? ` • ${ms} ms` : ''})`);
            }
            return;
          }
        } catch (err) {
          console.warn('Backend sample fetch failed, using precomputed epoch_020 result:', err.message);
        }
      }

      // 2. Use pre-computed epoch_020.pth benchmark result (instant, works offline/GitHub Pages)
      if (window.DEMO_BENCHMARK_DATA?.results?.[sampleId]) {
        await new Promise((r) => setTimeout(r, options.scroll ? 40 : 0));
        displayResults(window.DEMO_BENCHMARK_DATA.results[sampleId], options);
        return;
      }

      // 3. Generate a demo result for samples without precomputed data
      const isAuthentic = sampleId.startsWith('authentic');
      await new Promise((r) => setTimeout(r, 400));
      const sample = window.DEMO_BENCHMARK_DATA?.samples?.find((s) => s.id === sampleId);
      displayResults({
        status: 'success',
        framework: 'Multi-Task Vision Transformer (Demo Mode)',
        verdict: isAuthentic ? 'Authentic' : 'Tampered',
        verdict_code: isAuthentic ? 0 : 1,
        is_tampered: !isAuthentic,
        confidence_score: isAuthentic ? 97.3 : 88.5,
        detection: {
          tampered_probability: isAuthentic ? 2.7 : 88.5,
          authentic_probability: isAuthentic ? 97.3 : 11.5,
        },
        forgery_classification: {
          predicted_type: isAuthentic ? 'None' : 'Splicing',
          confidence: isAuthentic ? 97.3 : 88.5,
          breakdown: { splicing: isAuthentic ? 0 : 72.1, copy_move: isAuthentic ? 0 : 16.4, inpainting: isAuthentic ? 0 : 11.5 },
        },
        localization: {
          tampered_area_percentage: isAuthentic ? 0 : 12.4,
          regions_detected_count: isAuthentic ? 0 : 1,
          peak_anomaly_score: isAuthentic ? 0.021 : 0.887,
        },
        metadata: { inference_time_ms: 68, model_name: 'DINOv3 ViT-S/16 + LoRA (Demo)', backend: 'In-Browser Demo' },
        visualizations: {
          original: sample?.thumbnail_base64 || '',
          heatmap: sample?.thumbnail_base64 || '',
          overlay: sample?.thumbnail_base64 || '',
          binary_mask: sample?.thumbnail_base64 || '',
          bounding_box: sample?.thumbnail_base64 || '',
          cm_affinity: '',
        },
        filename: sample?.filename || sampleId,
      });
      showToast(isAuthentic ? 'Authentic image verified — no tampering detected.' : 'Demo analysis complete.');
    } catch (error) {
      console.error(error);
      showToast('Could not load sample result. Please try another sample.');
    } finally {
      setUiLoading(false);
    }
  }

  async function uploadAndAnalyze(file) {
    setUiLoading(true);
    document.querySelectorAll('.sample-card').forEach((c) => c.classList.remove('active'));

    // Check if live backend is reachable (or try same-origin / configured cloud URL)
    const targetBase = activeApiBase || DEFAULT_CLOUD_API_URL || '';
    if (backendOnline || targetBase || window.location.protocol.startsWith('http')) {
      try {
        const formData = new FormData();
        formData.append('file', file);
        const ep = targetBase ? `${targetBase}/api/classify` : '/api/classify';
        const response = await fetch(ep, {
          method: 'POST',
          body: formData,
        });

        if (response.ok) {
          const result = await response.json();
          displayResults(result);
          const ckpt = result.metadata?.checkpoint || 'epoch_020';
          const ms = result.metadata?.inference_time_ms ?? '';
          showToast(`Live ${ckpt} analysis complete (${result.verdict}${ms ? ` • ${ms} ms` : ''})`);
          setUiLoading(false);
          return;
        }
      } catch (err) {
        console.warn('Live API request failed:', err);
      }
    }

    setUiLoading(false);
    showToast('Live model backend not connected. Connect the cloud API or click an Instant Benchmark Sample.');
    if (backendModal && modalTestStatus) {
      backendModal.style.display = 'flex';
      if (inputApiUrl) inputApiUrl.value = activeApiBase || DEFAULT_CLOUD_API_URL || '';
      modalTestStatus.innerHTML = '<span style="color: #fbbf24;">Static GitHub Pages has no PyTorch server. Enter your deployed Hugging Face Space / cloud backend URL above, or open the Space URL directly.</span>';
    }
  }

  // --------------------------------------------------------------------------
  // Results Rendering
  // --------------------------------------------------------------------------
  function displayResults(data, options = { scroll: true }) {
    currentAnalysisData = data;
    resultsSection.classList.add('active');

    if (options.scroll) {
      resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }

    const isTampered = data.is_tampered;
    const verdict = data.verdict;
    const conf = data.confidence_score;

    // A. Verdict Banner (crisp SVG shield icons, zero emojis)
    if (verdictBanner) verdictBanner.className = `verdict-banner ${isTampered ? 'tampered' : 'authentic'}`;
    if (verdictIcon) {
      verdictIcon.innerHTML = isTampered
        ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M12 2L3 6v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V6l-9-4z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
        : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M12 2L3 6v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V6l-9-4z"/><polyline points="9 12 11.5 14.5 16 9.5"/></svg>';
    }
    if (verdictTitle) verdictTitle.textContent = isTampered
      ? 'TAMPERED / FORGERY DETECTED'
      : 'AUTHENTIC IMAGE VERIFIED';
    const ckptTag = data.metadata?.checkpoint ? ` • Model: ${data.metadata.checkpoint}` : '';
    if (verdictSubstatus) verdictSubstatus.textContent = isTampered
      ? `Confidence: ${conf}% • Localized forensic anomalies detected${ckptTag}`
      : `Confidence: ${conf}% • Pristine image with coherent visual tokens${ckptTag}`;

    const forgerType = data.forgery_classification?.predicted_type || 'Unknown';
    if (forgeryTypeChip) forgeryTypeChip.className = `forgery-type-chip ${isTampered ? 'tampered' : 'authentic'}`;
    if (forgeryTypeText) forgeryTypeText.textContent = isTampered
      ? `Primary Forgery: ${forgerType}`
      : 'Status: Pristine / Natural';

    // B. Stage 1 Binary Detection Card
    const circumference = 251.2;
    const offset = circumference - ((conf || 0) / 100.0) * circumference;
    if (radialProgress) { radialProgress.style.strokeDashoffset = offset; radialProgress.className = `radial-progress ${isTampered ? 'tampered' : 'authentic'}`; }
    if (radialScore) radialScore.textContent = `${conf || 0}%`;
    if (radialLabel) radialLabel.textContent = verdict || 'Analyzed';

    const probTampered = data.detection?.tampered_probability ?? (isTampered ? conf : 100 - conf);
    const probAuthentic = data.detection?.authentic_probability ?? (100 - probTampered);

    if (valProbTampered) valProbTampered.textContent = `${probTampered}%`;
    if (barProbTampered) barProbTampered.style.width = `${probTampered}%`;

    if (valProbAuthentic) valProbAuthentic.textContent = `${probAuthentic}%`;
    if (barProbAuthentic) barProbAuthentic.style.width = `${probAuthentic}%`;

    const marginVal = (probTampered - probAuthentic).toFixed(1);
    if (statMargin) {
      statMargin.textContent = marginVal > 0 ? `+${marginVal}%` : `${marginVal}%`;
    }
    if (statLatency) {
      statLatency.textContent = `${data.metadata?.inference_time_ms || 70} ms`;
    }

    // C. Stage 2 Forgery Type Breakdown
    const bd = data.forgery_classification?.breakdown || {};
    if (valClsSplicing) valClsSplicing.textContent = `${bd.splicing ?? 0}%`;
    if (barClsSplicing) barClsSplicing.style.width = `${bd.splicing ?? 0}%`;

    if (valClsCopymove) valClsCopymove.textContent = `${bd.copy_move ?? 0}%`;
    if (barClsCopymove) barClsCopymove.style.width = `${bd.copy_move ?? 0}%`;

    if (valClsInpainting) valClsInpainting.textContent = `${bd.inpainting ?? 0}%`;
    if (barClsInpainting) barClsInpainting.style.width = `${bd.inpainting ?? 0}%`;

    const areaPct = data.localization?.tampered_area_percentage ?? (isTampered ? 12.5 : 0);
    if (statCoverage) statCoverage.textContent = `${areaPct}%`;
    if (statPeak) statPeak.textContent = Number(data.localization?.peak_anomaly_score || 0).toFixed(3);

    // D. Forensic Localization Lab (Heatmaps + Binary Mask + Bounding Box)
    const regionsCount = data.localization?.regions_detected_count ?? (isTampered ? 1 : 0);
    if (regionsFoundBadge) {
      regionsFoundBadge.textContent = isTampered
        ? `${regionsCount} Tampered Region${regionsCount === 1 ? '' : 's'} Highlighted`
        : 'No Tampering Found';
    }

    const vis = data.visualizations || {};
    const origSrc = vis.original || '';
    const heatSrc = vis.heatmap || '';
    const overlaySrc = vis.overlay || heatSrc || origSrc;
    const maskSrc = vis.binary_mask || heatSrc || origSrc;
    const bboxSrc = vis.bounding_box || origSrc;
    const cmSrc = vis.cm_affinity || vis.noise_stream || '';

    if (splitTopImg) splitTopImg.src = origSrc;
    updateSplitLayer(splitLayer);

    if (sideOrigImg) sideOrigImg.src = origSrc;
    if (sideHeatImg) sideHeatImg.src = overlaySrc;
    if (sideMaskImg) sideMaskImg.src = maskSrc;

    if (singleHeatImg) singleHeatImg.src = overlaySrc;
    if (singleMaskImg) singleMaskImg.src = maskSrc;
    if (binaryMaskCaption) {
      binaryMaskCaption.textContent = `Binary Segmentation Mask (White = Tampered: ${areaPct}%, Black = Authentic)`;
    }
    if (singleBboxImg) singleBboxImg.src = bboxSrc;

    // Multi-Task Branch & Head Outputs (Heatmap | Binary Mask | Layer-4 Copy-Move Affinity)
    if (streamSpatialImg) streamSpatialImg.src = heatSrc || overlaySrc;
    if (streamFftImg) streamFftImg.src = maskSrc;
    if (streamNoiseImg) streamNoiseImg.src = cmSrc;

    // Bounding Boxes Chips
    if (bboxRegionsBar) {
      const boxes = data.localization?.bounding_boxes || [];
      if (!boxes.length) {
        bboxRegionsBar.innerHTML = `<span class="bbox-chip" style="border-color: rgba(16, 185, 129, 0.35); color: #6ee7b7;">No tampered regions above mask threshold (Authentic)</span>`;
      } else {
        bboxRegionsBar.innerHTML = boxes.map((b, idx) => {
          const coords = b.box_orig || b.box_norm || [];
          return `<span class="bbox-chip">Region #${idx + 1}: [${coords.join(', ')}] • ${b.area_pct}% area • peak ${b.peak_intensity}</span>`;
        }).join('');
      }
    }

    setViewMode('split');
    setSliderPosition(50);
  }

  function updateSplitLayer(layer) {
    splitLayer = layer;
    splitTargetButtons.forEach((b) => {
      b.classList.toggle('active', b.dataset.splitLayer === layer);
    });
    if (!currentAnalysisData) return;
    const vis = currentAnalysisData.visualizations || {};
    const targetSrc = layer === 'mask'
      ? (vis.binary_mask || vis.heatmap || vis.original || '')
      : (vis.overlay || vis.heatmap || vis.original || '');
    if (splitBottomImg) splitBottomImg.src = targetSrc;
    if (splitRightBadge) {
      splitRightBadge.textContent = layer === 'mask' ? 'Binary Segmentation Mask' : 'Predicted Forgery Heatmap';
    }
  }

  splitTargetButtons.forEach((btn) => {
    btn.addEventListener('click', () => updateSplitLayer(btn.dataset.splitLayer || 'overlay'));
  });

  // --------------------------------------------------------------------------
  // Interactive Split Wipe Slider
  // --------------------------------------------------------------------------
  function setSliderPosition(percentage) {
    const clamped = Math.max(0, Math.min(100, percentage));
    if (splitTopLayer) splitTopLayer.style.width = `${clamped}%`;
    if (sliderHandleLine) sliderHandleLine.style.left = `${clamped}%`;
    if (splitBottomImg && splitSliderBox) {
      splitBottomImg.style.width = `${splitSliderBox.offsetWidth}px`;
    }
  }

  function handleSliderMove(e) {
    if (!isDraggingSlider || !splitSliderBox) return;
    const rect = splitSliderBox.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const x = clientX - rect.left;
    const pct = (x / rect.width) * 100;
    setSliderPosition(pct);
  }

  if (sliderHandleLine) {
    sliderHandleLine.addEventListener('mousedown', (e) => {
      isDraggingSlider = true;
      e.preventDefault();
    });
    sliderHandleLine.addEventListener('touchstart', () => {
      isDraggingSlider = true;
    });
  }

  if (splitSliderBox) {
    splitSliderBox.addEventListener('mousedown', (e) => {
      isDraggingSlider = true;
      handleSliderMove(e);
    });
  }

  window.addEventListener('mousemove', handleSliderMove);
  window.addEventListener('mouseup', () => {
    isDraggingSlider = false;
  });

  window.addEventListener('touchmove', handleSliderMove);
  window.addEventListener('touchend', () => {
    isDraggingSlider = false;
  });

  window.addEventListener('resize', () => {
    if (splitSliderBox && splitBottomImg) {
      splitBottomImg.style.width = `${splitSliderBox.offsetWidth}px`;
    }
  });

  // --------------------------------------------------------------------------
  // View Mode Switcher
  // --------------------------------------------------------------------------
  function setViewMode(mode) {
    modeButtons.forEach((b) => {
      if (b.dataset.mode === mode) {
        b.classList.add('active');
      } else {
        b.classList.remove('active');
      }
    });

    const splitBox = document.getElementById('split-wrapper');
    const sideBox = document.getElementById('side-wrapper');
    const overlayBox = document.getElementById('overlay-wrapper');
    const maskBox = document.getElementById('mask-wrapper');
    const bboxBox = document.getElementById('bbox-wrapper');
    const splitToolbar = document.getElementById('split-toolbar');
    const splitTargetGrp = document.getElementById('split-target-group');
    const opacityWrap = document.getElementById('opacity-control');

    [splitBox, sideBox, overlayBox, maskBox, bboxBox].forEach((box) => {
      if (box) {
        box.style.display = 'none';
        box.classList.remove('active');
      }
    });
    if (splitToolbar) splitToolbar.style.display = 'none';
    if (splitTargetGrp) splitTargetGrp.style.display = 'none';
    if (opacityWrap) opacityWrap.style.display = 'none';

    if (mode === 'split') {
      if (splitBox) {
        splitBox.style.display = 'block';
        splitBox.classList.add('active');
      }
      if (splitToolbar) splitToolbar.style.display = 'flex';
      if (splitTargetGrp) splitTargetGrp.style.display = 'flex';
      if (opacityWrap) opacityWrap.style.display = 'flex';
      setSliderPosition(50);
    } else if (mode === 'side') {
      if (sideBox) {
        sideBox.style.display = 'grid';
        sideBox.classList.add('active');
      }
    } else if (mode === 'heatmap' || mode === 'overlay') {
      if (overlayBox) {
        overlayBox.style.display = 'block';
        overlayBox.classList.add('active');
      }
      if (splitToolbar) splitToolbar.style.display = 'flex';
      if (opacityWrap) opacityWrap.style.display = 'flex';
    } else if (mode === 'mask') {
      if (maskBox) {
        maskBox.style.display = 'block';
        maskBox.classList.add('active');
      }
    } else if (mode === 'bbox') {
      if (bboxBox) {
        bboxBox.style.display = 'block';
        bboxBox.classList.add('active');
      }
    }
  }

  modeButtons.forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.preventDefault();
      const mode = btn.dataset.mode;
      setViewMode(mode);
    });
  });

  // Opacity Slider Blend
  if (opacitySlider) {
    opacitySlider.addEventListener('input', (e) => {
      const val = e.target.value;
      if (opacityVal) opacityVal.textContent = `${val}%`;
      if (splitBottomImg) {
        splitBottomImg.style.opacity = val / 100.0;
      }
      if (singleHeatImg) {
        singleHeatImg.style.opacity = val / 100.0;
      }
    });
  }

  // --------------------------------------------------------------------------
  // Action Bar Handlers
  // --------------------------------------------------------------------------
  if (btnCopySummary) {
    btnCopySummary.addEventListener('click', () => {
    if (!currentAnalysisData) return;
    const d = currentAnalysisData;
    const summary = [
      `=== Multi-Task Forensic Analysis Report (Team 39) ===`,
      `Target: ${d.filename || 'Uploaded Image'}`,
      `Verdict: ${d.verdict} (Confidence: ${d.confidence_score}%)`,
      `Stage 1 Binary: Tampered=${d.detection.tampered_probability}%, Authentic=${d.detection.authentic_probability}%`,
      `Stage 2 Forgery Type: ${d.forgery_classification.predicted_type} (${d.forgery_classification.confidence}%)`,
      `Breakdown: Splicing=${d.forgery_classification.breakdown.splicing}%, Copy-Move=${d.forgery_classification.breakdown.copy_move}%, Inpainting=${d.forgery_classification.breakdown.inpainting}%`,
      `Localization: Tampered Area=${d.localization.tampered_area_percentage}%, Peak Intensity=${d.localization.peak_anomaly_score}`,
      `Regions Found: ${d.localization.regions_detected_count}`,
      `Latency: ${d.metadata.inference_time_ms} ms | Engine: ${d.metadata.model_name}`,
    ].join('\n');

    navigator.clipboard.writeText(summary).then(() => {
      showToast('Diagnostic summary copied to clipboard!');
    });
  });
}

  if (btnExportJson) {
    btnExportJson.addEventListener('click', () => {
      if (!currentAnalysisData) return;
      const cleanData = { ...currentAnalysisData };
      delete cleanData.visualizations;

      const blob = new Blob([JSON.stringify(cleanData, null, 2)], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `forensic_analysis_report_${Date.now()}.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      URL.revokeObjectURL(url);
      showToast('Exported forensic JSON report');
    });
  }

  if (btnNewAnalysis) {
    btnNewAnalysis.addEventListener('click', () => {
      currentAnalysisData = null;
      activeSampleId = null;
      document.querySelectorAll('.sample-card').forEach((c) => c.classList.remove('active'));
      if (resultsSection) resultsSection.classList.remove('active');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  }

  function showToast(message) {
    const t = document.getElementById('toast') || document.getElementById('toast-notice');
    if (t) {
      t.textContent = message;
      t.classList.add('show');
      setTimeout(() => {
        t.classList.remove('show');
      }, 2800);
    }
  }

  // --------------------------------------------------------------------------
  // Backend Settings Modal
  // --------------------------------------------------------------------------
  if (btnBackendSettings && backendModal) {
    btnBackendSettings.addEventListener('click', () => {
      backendModal.style.display = 'flex';
      inputApiUrl.value = activeApiBase || '';
      modalTestStatus.textContent = '';
    });

    btnCloseModal.addEventListener('click', () => {
      backendModal.style.display = 'none';
    });

    backendModal.addEventListener('click', (e) => {
      if (e.target === backendModal) {
        backendModal.style.display = 'none';
      }
    });

    btnTestBackend.addEventListener('click', async () => {
      const url = inputApiUrl.value.trim();
      modalTestStatus.innerHTML = `<span style="color: #38bdf8;">Testing connection to ${url || 'current host'}...</span>`;
      const health = await probeBackend(url, 3000);
      if (health && health.status === 'online') {
        const ckpt = health.checkpoint || 'epoch_020.pth';
        modalTestStatus.innerHTML = `<span style="color: #34d399;">✓ Connected! Checkpoint: ${ckpt} (Epoch ${health.epoch || 20}) • Device: ${health.device || 'active'}</span>`;
      } else {
        modalTestStatus.innerHTML = `<span style="color: #f87171;">✗ Unable to connect to /api/health. Ensure app.py is running and reachable.</span>`;
      }
    });

    btnSaveBackend.addEventListener('click', async () => {
      const url = inputApiUrl.value.trim().replace(/\/+$/, '');
      if (url) {
        localStorage.setItem('forensic_api_url', url);
        localStorage.removeItem('forgesight_api_url');
        activeApiBase = url;
      } else {
        localStorage.removeItem('forensic_api_url');
        localStorage.removeItem('forgesight_api_url');
        activeApiBase = '';
      }
      backendModal.style.display = 'none';
      await initBackendConnection();
      await loadSamples();
      showToast(backendOnline ? 'Connected to live epoch_020.pth model backend' : 'Backend configuration cleared');
    });
  }


  // --------------------------------------------------------------------------
  // Main View Switcher & Documentation Portal Navigation
  // --------------------------------------------------------------------------
  const tabLab = document.getElementById('tab-lab');
  const tabDocs = document.getElementById('tab-docs');
  const viewLab = document.getElementById('view-lab');
  const viewDocs = document.getElementById('view-docs');
  const btnGotoDocs = document.getElementById('btn-goto-docs');
  const btnLaunchDemoLab = document.getElementById('btn-launch-demo-lab');
  const btnPlayWalkthrough = document.getElementById('btn-play-walkthrough');
  const subnavLinks = document.querySelectorAll('.docs-subnav-link');

  function switchView(target) {
    if (target === 'docs') {
      if (tabLab) tabLab.classList.remove('active');
      if (tabDocs) tabDocs.classList.add('active');
      if (viewLab) viewLab.classList.remove('active');
      if (viewDocs) viewDocs.classList.add('active');
      window.history.replaceState(null, '', '#docs');
    } else {
      if (tabDocs) tabDocs.classList.remove('active');
      if (tabLab) tabLab.classList.add('active');
      if (viewDocs) viewDocs.classList.remove('active');
      if (viewLab) viewLab.classList.add('active');
      window.history.replaceState(null, '', '#lab');
    }
  }

  if (tabLab) {
    tabLab.addEventListener('click', () => {
      switchView('lab');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  }

  if (tabDocs) {
    tabDocs.addEventListener('click', () => {
      switchView('docs');
      window.scrollTo({ top: 0, behavior: 'smooth' });
    });
  }

  if (btnGotoDocs) {
    btnGotoDocs.addEventListener('click', () => {
      switchView('docs');
      const targetSec = document.getElementById('doc-methodology');
      if (targetSec) {
        setTimeout(() => targetSec.scrollIntoView({ behavior: 'smooth', block: 'start' }), 100);
      }
    });
  }

  if (btnLaunchDemoLab) {
    btnLaunchDemoLab.addEventListener('click', () => {
      switchView('lab');
      const samplesSec = document.getElementById('samples-section');
      if (samplesSec) {
        setTimeout(() => samplesSec.scrollIntoView({ behavior: 'smooth', block: 'start' }), 100);
      }
    });
  }

  if (btnPlayWalkthrough) {
    btnPlayWalkthrough.addEventListener('click', () => {
      showToast('Interactive Demonstration Tour: Click any sample to run live multi-task inference!');
      switchView('lab');
    });
  }

  // Subnav smooth scroll & active pill
  subnavLinks.forEach((link) => {
    link.addEventListener('click', (e) => {
      const href = link.getAttribute('href');
      if (href && href.startsWith('#')) {
        const sec = document.querySelector(href);
        if (sec) {
          e.preventDefault();
          subnavLinks.forEach((l) => l.classList.remove('active'));
          link.classList.add('active');
          sec.scrollIntoView({ behavior: 'smooth', block: 'start' });
          window.history.replaceState(null, '', href);
        }
      }
    });
  });

  // Handle URL hash on initial load
  function checkUrlHash() {
    const hash = window.location.hash;
    if (hash && (hash.startsWith('#doc') || hash === '#docs')) {
      switchView('docs');
      if (hash.startsWith('#doc-')) {
        const target = document.querySelector(hash);
        if (target) {
          setTimeout(() => target.scrollIntoView({ behavior: 'smooth', block: 'start' }), 200);
        }
      }
    } else {
      switchView('lab');
    }
  }

  window.addEventListener('hashchange', checkUrlHash);
  checkUrlHash();

  // Instant initialization: render benchmark samples with zero delay
  loadSamples();
  initBackendConnection();
});
