/**
 * Kidney Guard – AI-Based Kidney Stone Detection & Localization Web Application
 * Frontend Logic (Vanilla JavaScript)
 * Connected to FastAPI Backend (YOLOv8 Object Detection, SAHI, & Classification)
 *
 * Medical Research Disclaimer:
 * "Research prototype only. Not intended for medical diagnosis."
 */

document.addEventListener('DOMContentLoaded', () => {
  // ==========================================
  // CONFIGURATION & STATE
  // ==========================================
  const API_BASE = window.location.origin.includes(':5500')
    ? 'http://127.0.0.1:8000'
    : window.location.origin;

  let currentFile = null;
  let currentImageDataUrl = '';
  let latestAnalysis = null;
  let cachedScans = [];
  let currentFilter = 'all';
  let originalDetections = [];

  // Engine configuration state
  let currentMode = 'detect'; // 'detect' (YOLOv8 Detection) or 'classify' (baseline)
  let useSahi = false; // Standard YOLO direct detection is default screening mode
  let confidenceThreshold = 0.40;
  let activeImageView = 'annotated'; // 'annotated', 'original', 'yolo', 'sahi'

  // Allowed Medical Scan File Types
  const ALLOWED_EXTENSIONS = ['jpg', 'jpeg', 'png', 'webp'];
  const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];

  // Session storage keys
  const SS_SCAN_ID   = 'kg_scan_id';
  const SS_FILENAME  = 'kg_scan_filename';
  const SS_ACTIVE_TAB = 'kg_active_tab';

  // ==========================================
  // DOM ELEMENTS – Navigation & Shell
  // ==========================================
  const navItems          = document.querySelectorAll('.nav-item');
  const tabPanes          = document.querySelectorAll('.tab-pane');
  const breadcrumb        = document.getElementById('currentBreadcrumb');
  const historyCounter    = document.getElementById('historyCounter');
  const timeBox           = document.getElementById('currentTimeBox');
  const backendStatus     = document.getElementById('backendStatus');
  const backendStatusText = document.getElementById('backendStatusText');

  // These elements were removed from sidebar; references are null-safe
  const sidebarStatusDot  = document.getElementById('sidebarStatusDot');
  const sidebarStatusText = document.getElementById('sidebarStatusText');
  const sidebarModelLabel = document.getElementById('sidebarModelLabel');

  const dashboardConnection   = document.getElementById('dashboardConnection');
  const dashboardModelLoaded  = document.getElementById('dashboardModelLoaded');
  const dashboardModelTask    = document.getElementById('dashboardModelTask');
  const dashboardActiveWeights = document.getElementById('dashboardActiveWeights');
  const historyError  = document.getElementById('historyError');
  const reportsList   = document.getElementById('reportsList');
  const reportsEmpty  = document.getElementById('reportsEmpty');

  // DOM Elements – Engine Mode & Controls
  const btnModeDetect     = document.getElementById('btnModeDetect');
  const btnModeClassify   = document.getElementById('btnModeClassify');
  const detectOptionsPanel = document.getElementById('detectOptionsPanel');
  const toggleSahi        = document.getElementById('toggleSahi');
  const confThreshSlider  = document.getElementById('confThreshSlider');
  const confThreshDisplay = document.getElementById('confThreshDisplay');
  const btnTriggerCompare = document.getElementById('btnTriggerCompare');

  // DOM Elements – Upload Zone
  const dropZone        = document.getElementById('dropZone');
  const fileInput       = document.getElementById('fileInput');
  const dropZoneIdle    = document.getElementById('dropZoneIdle');
  const previewContainer = document.getElementById('previewContainer');
  const previewImage    = document.getElementById('previewImage');
  const previewFileName = document.getElementById('previewFileName');
  const previewFileSize = document.getElementById('previewFileSize');
  const btnClearImage   = document.getElementById('btnClearImage');
  const btnAnalyze      = document.getElementById('btnAnalyze');
  const analyzeBtnText  = document.getElementById('analyzeBtnText');
  const analyzeSpinner  = document.getElementById('analyzeSpinner');
  const analyzeIcon     = document.getElementById('analyzeIcon');

  // DOM Elements – Error Notice
  const uploadErrorBox     = document.getElementById('uploadErrorBox');
  const uploadErrorMessage = document.getElementById('uploadErrorMessage');
  const btnCloseError      = document.getElementById('btnCloseError');

  // DOM Elements – Results Card
  const resultsCardTitle   = document.getElementById('resultsCardTitle');
  const resultsEngineBadge = document.getElementById('resultsEngineBadge');
  const resultsModelSubtext = document.getElementById('resultsModelSubtext');
  const resultsEmpty       = document.getElementById('resultsEmpty');
  const resultsLoading     = document.getElementById('resultsLoading');
  const resultsActive      = document.getElementById('resultsActive');
  const loadingStepText    = document.getElementById('loadingStepText');
  const loadingSubText     = document.getElementById('loadingSubText');
  const scanProgressBar    = document.getElementById('scanProgressBar');
  const verdictBanner      = document.getElementById('verdictBanner');
  const verdictTitle       = document.getElementById('verdictTitle');
  const verdictSubtitle    = document.getElementById('verdictSubtitle');
  const verdictDescription = document.getElementById('verdictDescription');
  const verdictIconContainer = document.getElementById('verdictIconContainer');
  const confidenceChip     = document.getElementById('confidenceChip');
  const confidenceValue    = document.getElementById('confidenceValue');
  const confidenceNote     = document.getElementById('confidenceNote');
  const probBarsContainer  = document.getElementById('probBarsContainer');
  const probStoneText      = document.getElementById('probStoneText');
  const probStoneBar       = document.getElementById('probStoneBar');
  const probNormalText     = document.getElementById('probNormalText');
  const probNormalBar      = document.getElementById('probNormalBar');
  const heuristicWarningBox  = document.getElementById('heuristicWarningBox');
  const heuristicWarningText = document.getElementById('heuristicWarningText');

  // Viewport & Toggles
  const viewportImgTitle   = document.getElementById('viewportImgTitle');
  const viewportImgToggles = document.getElementById('viewportImgToggles');
  const btnToggleAnnotated = document.getElementById('btnToggleAnnotated');
  const btnToggleOriginal  = document.getElementById('btnToggleOriginal');
  const resultImagePreview = document.getElementById('resultImagePreview');
  const scanIdDisplay      = document.getElementById('scanIdDisplay');

  // Localized Stones
  const localizedStonesCard = document.getElementById('localizedStonesCard');
  const findingsCountBadge  = document.getElementById('findingsCountBadge');
  const stonesTableBody     = document.getElementById('stonesTableBody');

  // Telemetry & Actions
  const teleModelArch   = document.getElementById('teleModelArch');
  const teleTargetClass = document.getElementById('teleTargetClass');
  const teleLatency     = document.getElementById('teleLatency');
  const teleStatus      = document.getElementById('teleStatus');
  const btnDownloadPdf  = document.getElementById('btnDownloadPdf');
  const btnExportJson   = document.getElementById('btnExportJson');
  const btnResetScan    = document.getElementById('btnResetScan');

  // DOM Elements – History
  const historyTableBody = document.getElementById('historyTableBody');
  const historyEmpty     = document.getElementById('historyEmpty');
  const btnClearHistory  = document.getElementById('btnClearHistory');
  const filterButtons    = document.querySelectorAll('.btn-filter');

  // DOM Elements – Modals
  const detailModal      = document.getElementById('detailModal');
  const btnCloseModal    = document.getElementById('btnCloseModal');
  const modalScanTitle   = document.getElementById('modalScanTitle');
  const modalScanBody    = document.getElementById('modalScanBody');
  const compareModal         = document.getElementById('compareModal');
  const btnCloseCompareModal = document.getElementById('btnCloseCompareModal');
  const compYoloCount    = document.getElementById('compYoloCount');
  const compYoloTime     = document.getElementById('compYoloTime');
  const compSahiCount    = document.getElementById('compSahiCount');
  const compSahiTime     = document.getElementById('compSahiTime');
  const compYoloMeter    = document.getElementById('compYoloMeter');
  const compSahiMeter    = document.getElementById('compSahiMeter');
  const compDeltaStones  = document.getElementById('compDeltaStones');
  const compLatencyDelta = document.getElementById('compLatencyDelta');

  // ==========================================
  // INITIALIZATION
  // ==========================================
  function normalizeButtonBehavior() {
    document.querySelectorAll('button').forEach((button) => {
      if (!button.type) button.type = 'button';
    });
  }

  function init() {
    normalizeButtonBehavior();
    updateClock();
    setInterval(updateClock, 1000);
    setupNavigation();
    setupEngineControls();
    setupDropZone();
    setupAnalyzeFlow();
    setupImageViewToggles();
    setupCompareFlow();
    setupHistoryControls();
    setupModal();
    checkBackendHealth();
    setupSettings();
    loadAndRenderHistory();

    // Restore active tab from session
    const savedTab = sessionStorage.getItem(SS_ACTIVE_TAB);
    if (savedTab && savedTab !== 'dashboard') {
      switchTab(savedTab);
    }
  }

  function updateClock() {
    if (timeBox) {
      timeBox.textContent = new Intl.DateTimeFormat(undefined, {
        dateStyle: 'medium',
        timeStyle: 'short'
      }).format(new Date());
    }
  }

  // ==========================================
  // BACKEND HEALTH CHECK
  // ==========================================
  async function checkBackendHealth() {
    try {
      const res = await fetch(`${API_BASE}/api/health`);
      if (!res.ok) throw new Error(`Health check returned ${res.status}`);
      const data = await res.json();
      updateConnectionStatus(true, data);
    } catch (error) {
      updateConnectionStatus(false);
      console.warn('[KidneyGuard] Backend health check unreachable:', error);
    }
  }

  function updateConnectionStatus(connected, health = {}) {
    if (backendStatus) {
      backendStatus.classList.toggle('badge-connected', connected);
      backendStatus.classList.toggle('badge-disconnected', !connected);
    }
    if (backendStatusText) backendStatusText.textContent = connected ? 'Backend connected' : 'Backend unavailable';
    // Null-safe sidebar references (elements removed from sidebar)
    if (sidebarStatusDot) {
      sidebarStatusDot.classList.toggle('connected', connected);
      sidebarStatusDot.classList.toggle('disconnected', !connected);
    }
    if (sidebarStatusText) sidebarStatusText.textContent = connected ? 'Inference service online' : 'Backend unavailable';
    if (sidebarModelLabel) sidebarModelLabel.textContent = connected ? 'API ONLINE' : 'OFFLINE';
    if (dashboardConnection) dashboardConnection.textContent = connected ? 'Connected' : 'Unavailable';
    if (dashboardModelLoaded) dashboardModelLoaded.textContent = connected ? (health.model_loaded ? 'Ready' : 'Not loaded') : 'Unavailable';
    if (dashboardModelTask) dashboardModelTask.textContent = connected ? (health.model_task || 'Not reported') : 'Unavailable';
    updateActiveModelInfo(connected);
  }

  // ==========================================
  // TAB NAVIGATION
  // ==========================================
  function setupNavigation() {
    navItems.forEach(btn => {
      btn.addEventListener('click', (event) => {
        event.preventDefault();
        switchTab(btn.getAttribute('data-tab'));
      });
    });

    const brandLink = document.querySelector('.brand-container');
    if (brandLink) {
      brandLink.addEventListener('click', (event) => {
        event.preventDefault();
        switchTab('dashboard');
      });
    }

    const btnGoToScan = document.getElementById('btnGoToScan');
    if (btnGoToScan) btnGoToScan.addEventListener('click', (e) => { e.preventDefault(); switchTab('scan'); });

    const btnLearnMore = document.getElementById('btnLearnMore');
    if (btnLearnMore) btnLearnMore.addEventListener('click', (e) => { e.preventDefault(); switchTab('about'); });

    const heroScan = document.getElementById('btnHeroScan');
    if (heroScan) heroScan.addEventListener('click', (e) => { e.preventDefault(); switchTab('scan'); });

    document.querySelectorAll('[data-open-tab]').forEach(button => {
      button.addEventListener('click', (event) => {
        event.preventDefault();
        switchTab(button.getAttribute('data-open-tab'));
      });
    });
  }

  function switchTab(tabId) {
    navItems.forEach(b => b.classList.toggle('active', b.getAttribute('data-tab') === tabId));
    tabPanes.forEach(pane => pane.classList.toggle('active', pane.id === `tab-${tabId}`));

    if (breadcrumb) {
      const titles = {
        dashboard: 'Dashboard', scan: 'Scan CT', history: 'Scan History',
        performance: 'Model Performance', reports: 'Reports',
        settings: 'Settings', about: 'Methodology'
      };
      breadcrumb.textContent = titles[tabId] || 'Dashboard';
    }

    // Persist active tab
    sessionStorage.setItem(SS_ACTIVE_TAB, tabId);

    if (tabId === 'history' || tabId === 'reports') {
      loadAndRenderHistory();
    }
  }

  function setupSettings() {
    const themeButton = document.getElementById('btnThemeToggle');
    const savedTheme = window.localStorage.getItem('kidneyGuardTheme');
    setTheme(savedTheme === 'dark' ? 'dark' : 'light');
    if (themeButton) {
      themeButton.addEventListener('click', () => {
        setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
      });
    }
  }

  function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    const themeButton = document.getElementById('btnThemeToggle');
    if (themeButton) {
      themeButton.textContent = theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
      themeButton.setAttribute('aria-pressed', String(theme === 'dark'));
    }
    window.localStorage.setItem('kidneyGuardTheme', theme);
  }

  // ==========================================
  // ENGINE CONTROLS & MODE SWITCHER
  // ==========================================
  function setupEngineControls() {
    if (btnModeDetect && btnModeClassify) {
      btnModeDetect.addEventListener('click', () => {
        currentMode = 'detect';
        btnModeDetect.classList.add('active');
        btnModeClassify.classList.remove('active');
        if (detectOptionsPanel) detectOptionsPanel.style.display = 'flex';
        updateEngineLabels();
      });
      btnModeClassify.addEventListener('click', () => {
        currentMode = 'classify';
        btnModeClassify.classList.add('active');
        btnModeDetect.classList.remove('active');
        if (detectOptionsPanel) detectOptionsPanel.style.display = 'none';
        updateEngineLabels();
      });
    }
    if (toggleSahi) {
      toggleSahi.addEventListener('change', (e) => {
        useSahi = e.target.checked;
        updateEngineLabels();
      });
    }
    if (confThreshSlider && confThreshDisplay) {
      confThreshSlider.addEventListener('input', (e) => {
        confidenceThreshold = parseFloat(e.target.value);
        confThreshDisplay.textContent = `${confidenceThreshold.toFixed(2)} (${Math.round(confidenceThreshold * 100)}%)`;
      });
    }
  }

  function updateEngineLabels() {
    updateActiveModelInfo();
    if (currentMode === 'detect') {
      if (dashboardActiveWeights) dashboardActiveWeights.textContent = 'detect_best.pt';
      if (resultsEngineBadge) resultsEngineBadge.textContent = useSahi ? 'YOLOv8 + SAHI INFERENCE' : 'YOLOv8 DIRECT DETECTION';
      if (resultsCardTitle) resultsCardTitle.textContent = 'Stone localization';
      if (resultsModelSubtext) resultsModelSubtext.textContent = `Predictions and bounding boxes will be returned by ${useSahi ? 'SAHI sliced' : 'standard'} YOLOv8 inference.`;
      if (probBarsContainer) probBarsContainer.style.display = 'none';
      if (viewportImgToggles) viewportImgToggles.style.display = 'flex';
    } else {
      if (dashboardActiveWeights) dashboardActiveWeights.textContent = 'clean_best.pt';
      if (resultsEngineBadge) resultsEngineBadge.textContent = 'YOLOv8 CLASSIFICATION';
      if (resultsCardTitle) resultsCardTitle.textContent = 'Classification output';
      if (resultsModelSubtext) resultsModelSubtext.textContent = 'Classification results will be returned by the connected backend.';
      if (probBarsContainer) probBarsContainer.style.display = 'block';
      if (viewportImgToggles) viewportImgToggles.style.display = 'none';
      if (localizedStonesCard) localizedStonesCard.style.display = 'none';
    }
  }

  function updateActiveModelInfo(connected = backendStatus && backendStatus.classList.contains('badge-connected')) {
    const modelName = document.getElementById('topbarAiSubtext');
    const model = currentMode === 'detect'
      ? 'YOLOv8 detector · detect_best.pt'
      : 'YOLOv8 classifier · clean_best.pt';
    if (modelName) modelName.textContent = connected ? model : `${model} · API offline`;
  }

  // ==========================================
  // VIEWPORT IMAGE TOGGLES (3-way: Original / YOLOv8 / SAHI)
  // ==========================================
  function setupImageViewToggles() {
    if (btnToggleAnnotated) {
      btnToggleAnnotated.addEventListener('click', () => {
        // "Annotated" button now shows the most recently executed model's annotated image
        setActiveImageToggle('annotated');
        if (latestAnalysis) {
          const url = resolveAnnotatedUrl(latestAnalysis);
          if (url) resultImagePreview.src = url;
        }
        if (viewportImgTitle) viewportImgTitle.textContent = 'Annotated CT (Bounding Boxes)';
      });
    }
    if (btnToggleOriginal) {
      btnToggleOriginal.addEventListener('click', () => {
        setActiveImageToggle('original');
        if (latestAnalysis && latestAnalysis.original_image_url) {
          resultImagePreview.src = latestAnalysis.original_image_url;
        } else if (currentImageDataUrl) {
          resultImagePreview.src = currentImageDataUrl;
        }
        if (viewportImgTitle) viewportImgTitle.textContent = 'Original Input CT Scan';
      });
    }

    // Extra toggle buttons injected by renderPredictionResults are handled via delegation
    if (viewportImgToggles) {
      viewportImgToggles.addEventListener('click', (e) => {
        const btn = e.target.closest('[data-img-view]');
        if (!btn || !latestAnalysis) return;
        const view = btn.dataset.imgView;
        setActiveImageToggle(view);
        const urlMap = {
          yolo: latestAnalysis.yolo_annotated_image_url,
          sahi: latestAnalysis.sahi_annotated_image_url,
          original: latestAnalysis.original_image_url,
          annotated: resolveAnnotatedUrl(latestAnalysis)
        };
        const src = urlMap[view];
        if (src) resultImagePreview.src = src;
        const titleMap = {
          yolo: 'YOLOv8 Annotated CT',
          sahi: 'SAHI Annotated CT',
          original: 'Original Input CT Scan',
          annotated: 'Annotated CT (Bounding Boxes)'
        };
        if (viewportImgTitle) viewportImgTitle.textContent = titleMap[view] || 'CT Scan';
      });
    }
  }

  function setActiveImageToggle(view) {
    activeImageView = view;
    if (viewportImgToggles) {
      viewportImgToggles.querySelectorAll('[data-img-view]').forEach(b => {
        b.classList.toggle('active', b.dataset.imgView === view);
      });
      // Also handle legacy btnToggleAnnotated / btnToggleOriginal buttons
      if (btnToggleAnnotated) btnToggleAnnotated.classList.toggle('active', view === 'annotated');
      if (btnToggleOriginal) btnToggleOriginal.classList.toggle('active', view === 'original');
    }
  }

  function resolveAnnotatedUrl(analysis) {
    if (!analysis) return null;
    // Return the most recently used method's annotated image
    if (analysis.inference_mode === 'sahi_sliced' && analysis.sahi_annotated_image_url) {
      return analysis.sahi_annotated_image_url;
    }
    if (analysis.yolo_annotated_image_url) return analysis.yolo_annotated_image_url;
    if (analysis.annotated_image_url) return analysis.annotated_image_url;
    return null;
  }

  // ==========================================
  // COMPARATIVE INFERENCE (STANDARD YOLO vs SAHI)
  // ==========================================
  function setupCompareFlow() {
    if (btnTriggerCompare) {
      btnTriggerCompare.addEventListener('click', async () => {
        if (!currentFile) {
          showUploadError('Please select or upload a CT scan before running comparison.');
          return;
        }
        btnTriggerCompare.disabled = true;
        btnTriggerCompare.textContent = 'Running Comparative Inference...';

        const formData = new FormData();
        formData.append('file', currentFile);

        try {
          const res = await fetch(`${API_BASE}/api/compare`, { method: 'POST', body: formData });
          if (!res.ok) throw new Error(`Comparison API returned ${res.status}`);
          const data = await res.json();
          const standardCount = Number(data.standard_yolo.stone_count) || 0;
          const sahiCount = Number(data.sahi_sliced.stone_count) || 0;
          const maxCount = Math.max(standardCount, sahiCount, 1);
          if (compYoloCount) compYoloCount.textContent = `${standardCount} detections`;
          if (compYoloTime) compYoloTime.textContent = `${(data.standard_yolo.processing_time_ms || 0).toFixed(1)} ms`;
          if (compSahiCount) compSahiCount.textContent = `${sahiCount} detections`;
          if (compSahiTime) compSahiTime.textContent = `${(data.sahi_sliced.processing_time_ms || 0).toFixed(1)} ms`;
          if (compYoloMeter) compYoloMeter.style.width = `${standardCount / maxCount * 100}%`;
          if (compSahiMeter) compSahiMeter.style.width = `${sahiCount / maxCount * 100}%`;
          if (compDeltaStones) {
            const delta = Number(data.small_stones_delta) || 0;
            compDeltaStones.textContent = `${delta > 0 ? '+' : ''}${delta} detections`;
          }
          if (compLatencyDelta) {
            const latencyDelta = Number(data.latency_overhead_ms) || 0;
            compLatencyDelta.textContent = `${latencyDelta > 0 ? '+' : ''}${latencyDelta.toFixed(1)} ms`;
          }
          if (compareModal) compareModal.style.display = 'flex';
        } catch (e) {
          console.error('Comparison error:', e);
          alert(`Comparison failed: ${e.message}`);
        } finally {
          btnTriggerCompare.disabled = false;
          btnTriggerCompare.innerHTML = `
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M16 3h5v5M4 20L21 3M21 16v5h-5M15 15l6 6M4 4l5 5"/></svg>
            Compare Standard YOLO vs SAHI
          `;
        }
      });
    }

    if (btnCloseCompareModal && compareModal) {
      btnCloseCompareModal.addEventListener('click', () => compareModal.style.display = 'none');
      compareModal.addEventListener('click', (e) => { if (e.target === compareModal) compareModal.style.display = 'none'; });
    }
  }

  // ==========================================
  // FILE UPLOAD & VALIDATION
  // ==========================================
  function validateMedicalScanFile(file) {
    if (!file) return { valid: false, error: 'No file selected.' };
    const ext = (file.name || '').split('.').pop().toLowerCase();
    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      return { valid: false, error: `File format ".${ext}" is not supported. Choose a JPG, JPEG, PNG, or WebP image.` };
    }
    if (file.type && !ALLOWED_MIME_TYPES.includes(file.type.toLowerCase())) {
      return { valid: false, error: `MIME type "${file.type}" rejected. Choose a JPG, JPEG, PNG, or WebP image.` };
    }
    const MAX_SIZE = 15 * 1024 * 1024;
    if (file.size > MAX_SIZE) {
      return { valid: false, error: `File size (${formatBytes(file.size)}) exceeds the maximum allowed limit of 15 MB.` };
    }
    return { valid: true };
  }

  function showUploadError(msg) {
    if (uploadErrorMessage) uploadErrorMessage.textContent = msg;
    if (uploadErrorBox) uploadErrorBox.style.display = 'flex';
  }
  function hideUploadError() {
    if (uploadErrorBox) uploadErrorBox.style.display = 'none';
  }
  if (btnCloseError) btnCloseError.addEventListener('click', hideUploadError);

  function setupDropZone() {
    dropZone.addEventListener('click', (event) => {
      if (event.target.closest('button')) return;
      fileInput.click();
    });
    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) handleFileSelected(e.target.files[0]);
    });
    ['dragenter', 'dragover'].forEach(ev => {
      dropZone.addEventListener(ev, (e) => { e.preventDefault(); e.stopPropagation(); dropZone.classList.add('drag-active'); }, false);
    });
    ['dragleave', 'drop'].forEach(ev => {
      dropZone.addEventListener(ev, (e) => { e.preventDefault(); e.stopPropagation(); dropZone.classList.remove('drag-active'); }, false);
    });
    dropZone.addEventListener('drop', (e) => {
      if (e.dataTransfer.files && e.dataTransfer.files[0]) handleFileSelected(e.dataTransfer.files[0]);
    });
    btnClearImage.addEventListener('click', (e) => {
      e.stopPropagation();
      clearScanSession();
      showResultsEmptyState();
      hideUploadError();
    });
  }

  function handleFileSelected(file) {
    hideUploadError();
    const validation = validateMedicalScanFile(file);
    if (!validation.valid) {
      showUploadError(validation.error);
      resetScanInput();
      showResultsEmptyState();
      return;
    }
    currentFile = file;
    // If a different file is selected, clear the saved scan session
    const savedFilename = sessionStorage.getItem(SS_FILENAME);
    if (savedFilename && savedFilename !== file.name) {
      clearSessionScanState();
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      currentImageDataUrl = e.target.result;
      displayPreview(file.name, formatBytes(file.size), currentImageDataUrl);
      showResultsEmptyState();
    };
    reader.onerror = () => {
      showUploadError(`Unable to read file "${file.name}". Please ensure the file is accessible.`);
      resetScanInput();
      showResultsEmptyState();
    };
    reader.readAsDataURL(file);
  }

  function displayPreview(name, size, src) {
    if (previewFileName) previewFileName.textContent = name;
    if (previewFileSize) previewFileSize.textContent = size;
    if (previewImage) previewImage.src = src;
    if (dropZoneIdle) dropZoneIdle.style.display = 'none';
    if (previewContainer) previewContainer.style.display = 'flex';
    if (btnAnalyze) btnAnalyze.disabled = false;
  }

  function resetScanInput() {
    currentFile = null;
    currentImageDataUrl = '';
    if (fileInput) fileInput.value = '';
    if (previewImage) previewImage.src = '';
    if (dropZoneIdle) dropZoneIdle.style.display = 'flex';
    if (previewContainer) previewContainer.style.display = 'none';
    if (btnAnalyze) btnAnalyze.disabled = true;
  }

  /** Clear scan session but keep the file selected */
  function clearSessionScanState() {
    sessionStorage.removeItem(SS_SCAN_ID);
    sessionStorage.removeItem(SS_FILENAME);
  }

  /** Full clear: file + session */
  function clearScanSession() {
    resetScanInput();
    clearSessionScanState();
    latestAnalysis = null;
  }

  function formatBytes(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
  }

  // ==========================================
  // ANALYZE SCAN (REAL INFERENCE PIPELINE)
  // ==========================================
  function setupAnalyzeFlow() {
    btnAnalyze.addEventListener('click', (event) => {
      event.preventDefault();
      if (!currentFile) return;
      executeAnalysis();
    });

    if (btnResetScan) {
      btnResetScan.addEventListener('click', () => {
        clearScanSession();
        showResultsEmptyState();
        hideUploadError();
      });
    }

    if (btnExportJson) btnExportJson.addEventListener('click', exportLatestJson);

    if (btnDownloadPdf) {
      btnDownloadPdf.addEventListener('click', () => {
        if (latestAnalysis && latestAnalysis.scan_id) {
          window.open(`${API_BASE}/api/report/${latestAnalysis.scan_id}`, '_blank');
        } else {
          alert('No active scan record available for PDF download.');
        }
      });
    }
  }

  async function executeAnalysis() {
    if (!currentFile) {
      showUploadError('Please select or upload a valid CT scan image.');
      return;
    }
    const check = validateMedicalScanFile(currentFile);
    if (!check.valid) {
      showUploadError(check.error);
      resetScanInput();
      showResultsEmptyState();
      return;
    }

    // Enter Loading State
    if (btnAnalyze) btnAnalyze.disabled = true;
    if (analyzeBtnText) analyzeBtnText.textContent = currentMode === 'detect' ? 'Running YOLOv8 Localization...' : 'Running Classification...';
    if (analyzeSpinner) analyzeSpinner.style.display = 'inline-block';
    if (analyzeIcon) analyzeIcon.style.display = 'none';
    if (resultsEmpty) resultsEmpty.style.display = 'none';
    if (resultsActive) resultsActive.style.display = 'none';
    if (resultsLoading) resultsLoading.style.display = 'flex';
    if (scanProgressBar) scanProgressBar.style.width = '35%';
    if (loadingStepText) loadingStepText.textContent = 'Uploading scan and evaluating CT heuristics...';
    if (loadingSubText) loadingSubText.textContent = currentMode === 'detect'
      ? `Executing ${useSahi ? 'SAHI 256×256 sliced inference' : 'direct YOLOv8 detection'} on detect_best.pt...`
      : 'Computing class probabilities via clean_best.pt...';

    const formData = new FormData();
    formData.append('file', currentFile);

    try {
      if (loadingStepText) loadingStepText.textContent = currentMode === 'detect'
        ? 'Localizing renal calculi and computing bounding boxes...'
        : 'Evaluating convolutional feature activations...';

      let endpoint = `${API_BASE}/api/predict`;
      if (currentMode === 'detect') {
        const query = new URLSearchParams({
          use_sahi: String(useSahi),
          confidence_threshold: String(confidenceThreshold)
        });

        // Reuse scan_id if same file was already analysed in this session
        const savedScanId = sessionStorage.getItem(SS_SCAN_ID);
        const savedFilename = sessionStorage.getItem(SS_FILENAME);
        const canReuseScan = savedScanId && savedFilename && savedFilename === currentFile.name;

        // Also check in-memory latestAnalysis as fallback
        const memCanReuse = latestAnalysis
          && latestAnalysis.scan_id
          && latestAnalysis.filename === currentFile.name
          && latestAnalysis.status === 'SUCCESS';

        const reuseId = canReuseScan ? savedScanId : (memCanReuse ? latestAnalysis.scan_id : null);
        if (reuseId) {
          query.set('scan_id', reuseId);
        }
        endpoint = `${API_BASE}/api/detect?${query.toString()}`;
      }

      if (loadingStepText) loadingStepText.textContent = 'Formatting spatial telemetry and saving scan record...';

      const response = await fetch(endpoint, { method: 'POST', body: formData });

      if (!response.ok) {
        const errJson = await response.json().catch(() => ({}));
        throw new Error(errJson.detail || `Server returned status ${response.status}`);
      }

      const data = await response.json();
      setTimeout(() => {
        renderPredictionResults(data);
        loadAndRenderHistory();
      }, 250);

    } catch (err) {
      console.error('[KidneyGuard] Analysis failed:', err);
      showUploadError(`Analysis error: ${err.message}`);
      showResultsEmptyState();
    } finally {
      if (btnAnalyze) btnAnalyze.disabled = false;
      if (analyzeBtnText) analyzeBtnText.textContent = 'Analyze CT Image';
      if (analyzeSpinner) analyzeSpinner.style.display = 'none';
      if (analyzeIcon) analyzeIcon.style.display = 'inline-block';
      if (resultsLoading) resultsLoading.style.display = 'none';
    }
  }

  // ==========================================
  // RENDER PREDICTION RESULTS
  // ==========================================
  function renderPredictionResults(data) {
    latestAnalysis = data;

    // Persist scan session so second model run reuses same scan_id
    if (data.scan_id) {
      sessionStorage.setItem(SS_SCAN_ID, data.scan_id);
      sessionStorage.setItem(SS_FILENAME, data.filename || (currentFile ? currentFile.name : ''));
      sessionStorage.setItem(SS_ACTIVE_TAB, 'scan');
    }

    if (resultsActive) resultsActive.style.display = 'block';

    const verdict = data.verdict || 'UNKNOWN';
    const isDetection = ('stone_count' in data);
    const stoneCount = Number(data.stone_count) || 0;
    const isUncertain = (verdict === 'UNCERTAIN RESULT' || data.status === 'UNCERTAIN_RESULT');
    const inferredWithSahi = data.inference_mode === 'sahi_sliced';

    // ---- 1. Verdict Banner ----
    if (isUncertain) {
      verdictBanner.className = 'verdict-banner stone-uncertain';
      verdictIconContainer.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="#fbbf24" stroke-width="2.2"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>`;
      verdictTitle.textContent = 'UNCERTAIN RESULT';
      verdictSubtitle.textContent = 'OUT-OF-DISTRIBUTION INPUT';
      verdictDescription.textContent = data.clinical_message || 'Image characteristics inconsistent with abdominal CT. Analysis suppressed.';
      confidenceValue.textContent = 'N/A';
      if (confidenceNote) confidenceNote.textContent = 'Inference Suppressed (Non-CT Input)';

    } else if (isDetection) {
      // Use status_label from backend for clean display
      const statusLabel = data.status_label || (stoneCount > 0 ? 'Stone-like detection identified' : 'No stone-like detection identified');

      if (stoneCount > 0) {
        verdictBanner.className = 'verdict-banner stone-positive';
        verdictIconContainer.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2.2"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>`;
        verdictTitle.textContent = stoneCount === 1 ? '1 KIDNEY STONE LOCALIZED' : `${stoneCount} KIDNEY STONES LOCALIZED`;
        verdictSubtitle.textContent = inferredWithSahi ? 'SAHI SLICED DETECTION' : 'STANDARD YOLO DETECTION';
        verdictDescription.textContent = data.clinical_message || `Localized ${stoneCount} renal calculi with bounding box coordinates.`;
        const topConf = data.top_confidence || (data.detections && data.detections[0] ? data.detections[0].confidence : 0.0);
        confidenceValue.textContent = `${(topConf * 100).toFixed(1)}%`;
        if (confidenceNote) confidenceNote.textContent = 'Top Calculus BBox Confidence';
      } else {
        // Zero detections – valid result, NOT an error
        verdictBanner.className = 'verdict-banner stone-negative';
        verdictIconContainer.innerHTML = `<svg viewBox="0 0 24 24" fill="none" stroke="#34d399" stroke-width="2.2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>`;
        verdictTitle.textContent = 'NO STONES DETECTED';
        verdictSubtitle.textContent = inferredWithSahi ? 'SAHI SLICED DETECTION' : 'YOLOv8 OBJECT LOCALIZATION';
        verdictDescription.textContent = data.clinical_message
          || 'No stone-like detection identified by the selected model at the current confidence threshold.';
        confidenceValue.textContent = '0 Stones';
        if (confidenceNote) confidenceNote.textContent = `Confidence Threshold: ${confidenceThreshold.toFixed(2)}`;
      }

    } else {
      // Classification mode
      const isStone = verdict === 'STONE DETECTED';
      verdictBanner.className = isStone ? 'verdict-banner stone-positive' : 'verdict-banner stone-negative';
      verdictIconContainer.innerHTML = isStone
        ? `<svg viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2.2"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>`
        : `<svg viewBox="0 0 24 24" fill="none" stroke="#34d399" stroke-width="2.2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>`;
      verdictTitle.textContent = verdict;
      verdictSubtitle.textContent = 'YOLOv8 CLASSIFICATION VERDICT';
      verdictDescription.textContent = data.clinical_message || 'Classification triage executed.';
      confidenceValue.textContent = `${((data.confidence || 0) * 100).toFixed(2)}%`;
      if (confidenceNote) confidenceNote.textContent = 'Model Softmax Probability';
    }

    // ---- 2. Probability Bars ----
    if (isUncertain || isDetection) {
      if (probBarsContainer) probBarsContainer.style.display = 'none';
    } else {
      if (probBarsContainer) {
        probBarsContainer.style.display = 'block';
        const probNormal = (((data.class_probabilities && data.class_probabilities.normal) || 0) * 100).toFixed(2);
        const probStone  = (((data.class_probabilities && data.class_probabilities.stone)  || 0) * 100).toFixed(2);
        if (probStoneText) probStoneText.textContent = `${probStone}%`;
        if (probStoneBar)  probStoneBar.style.width  = `${probStone}%`;
        if (probNormalText) probNormalText.textContent = `${probNormal}%`;
        if (probNormalBar)  probNormalBar.style.width  = `${probNormal}%`;
      }
    }

    if (heuristicWarningBox && heuristicWarningText) {
      if (data.warnings && data.warnings.length > 0) {
        heuristicWarningText.textContent = data.warnings.join('; ');
        heuristicWarningBox.style.display = 'flex';
      } else {
        heuristicWarningBox.style.display = 'none';
      }
    }

    // ---- 3. Image Viewport ----
    // Build absolute URLs
    if (data.yolo_annotated_image_url) {
      latestAnalysis.yolo_annotated_image_url = `${API_BASE}${data.yolo_annotated_image_url}`;
    }
    if (data.sahi_annotated_image_url) {
      latestAnalysis.sahi_annotated_image_url = `${API_BASE}${data.sahi_annotated_image_url}`;
    }
    if (data.original_image_url) {
      latestAnalysis.original_image_url = `${API_BASE}${data.original_image_url}`;
    }
    if (data.annotated_image_url) {
      latestAnalysis.annotated_image_url = `${API_BASE}${data.annotated_image_url}`;
    }

    // Show the most recently executed model's annotated image first
    const primaryAnnotatedUrl = resolveAnnotatedUrl(latestAnalysis);
    if (primaryAnnotatedUrl) {
      resultImagePreview.src = primaryAnnotatedUrl;
      activeImageView = 'annotated';
      if (viewportImgTitle) viewportImgTitle.textContent = 'Annotated CT (Bounding Boxes)';
      if (viewportImgToggles) viewportImgToggles.style.display = 'flex';
    } else {
      resultImagePreview.src = currentImageDataUrl;
      if (viewportImgToggles) viewportImgToggles.style.display = 'none';
      if (viewportImgTitle) viewportImgTitle.textContent = 'Input CT Reference Scan';
    }

    // Build 3-way toggle buttons based on what's available
    buildImageToggleButtons(latestAnalysis);

    // ---- 4. Localized Stones Table (from current detection) ----
    if (isDetection && !isUncertain && data.detections && data.detections.length > 0) {
      if (localizedStonesCard) localizedStonesCard.style.display = 'block';
      if (findingsCountBadge) findingsCountBadge.textContent = `${data.detections.length} Stone(s)`;
      if (stonesTableBody) {
        stonesTableBody.innerHTML = data.detections.map(d => {
          const b = d.bbox || [];
          const boxStr = b.length === 4 ? `[${b[0]}, ${b[1]}, ${b[2]}, ${b[3]}]` : JSON.stringify(b);
          return `
            <tr>
              <td><span class="stone-id-badge">Calculus #${d.stone_id}</span></td>
              <td style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;">${boxStr}</td>
              <td style="font-family:'IBM Plex Mono',monospace;">${d.width_px} × ${d.height_px} px</td>
              <td style="font-family:'IBM Plex Mono',monospace;">${d.area_px} px²</td>
              <td><span class="stone-conf-badge">${(d.confidence * 100).toFixed(1)}%</span></td>
            </tr>
          `;
        }).join('');
      }
    } else {
      if (localizedStonesCard) localizedStonesCard.style.display = 'none';
    }

    // ---- 5. Telemetry ----
    if (scanIdDisplay) scanIdDisplay.textContent = `Scan ID: ${data.scan_id}`;
    // Show actual inference time from timing dict; fall back to processing_time_ms
    const timing = data.timing || {};
    const inferenceMs = timing.inference_ms || data.processing_time_ms || 0;
    if (teleLatency) teleLatency.textContent = Number.isFinite(Number(inferenceMs))
      ? `${Number(inferenceMs).toFixed(2)} ms`
      : 'Not reported';
    if (teleStatus) teleStatus.textContent = data.status_label || data.status || 'SUCCESS';
    if (teleModelArch) {
      teleModelArch.textContent = isDetection
        ? (inferredWithSahi ? 'YOLOv8 detection + SAHI' : 'YOLOv8 detection')
        : 'YOLOv8 Classification (clean_best.pt)';
    }
    if (teleTargetClass) {
      teleTargetClass.textContent = isDetection ? '0: kidney_stone (Bounding Box)' : '0: normal, 1: stone';
    }

    // ---- 6. Timing Breakdown ----
    renderTimingBreakdown(timing, data.processing_time_ms);

    // ---- 7. Dual-Model Results Cards ----
    renderAllModelResults(data.all_results, data.scan_id);
  }

  // ==========================================
  // BUILD IMAGE TOGGLE BUTTONS
  // ==========================================
  function buildImageToggleButtons(analysis) {
    if (!viewportImgToggles) return;

    const hasYolo = !!(analysis && analysis.yolo_annotated_image_url);
    const hasSahi = !!(analysis && analysis.sahi_annotated_image_url);
    const hasOrig = !!(analysis && analysis.original_image_url);

    // If only one annotated + original, use legacy two-button layout
    if (!hasYolo && !hasSahi) {
      // No change – let setupImageViewToggles handle it
      if (btnToggleAnnotated) btnToggleAnnotated.classList.add('active');
      if (btnToggleOriginal) btnToggleOriginal.classList.remove('active');
      return;
    }

    // Build dynamic 3-way toggle
    let buttonsHtml = '';
    if (hasYolo) {
      buttonsHtml += `<button type="button" class="btn btn-secondary btn-sm${analysis.inference_mode !== 'sahi_sliced' ? ' active' : ''}" data-img-view="yolo">YOLOv8 Result</button>`;
    }
    if (hasSahi) {
      buttonsHtml += `<button type="button" class="btn btn-secondary btn-sm${analysis.inference_mode === 'sahi_sliced' ? ' active' : ''}" data-img-view="sahi">SAHI Result</button>`;
    }
    if (hasOrig) {
      buttonsHtml += `<button type="button" class="btn btn-secondary btn-sm" data-img-view="original">Original CT</button>`;
    }

    // Hide legacy buttons if we have model-specific ones
    if (btnToggleAnnotated) btnToggleAnnotated.style.display = 'none';
    if (btnToggleOriginal) btnToggleOriginal.style.display = 'none';

    // Replace dynamic zone (insert before first legacy button or at start)
    let dynZone = viewportImgToggles.querySelector('.dynamic-img-toggles');
    if (!dynZone) {
      dynZone = document.createElement('span');
      dynZone.className = 'dynamic-img-toggles';
      viewportImgToggles.prepend(dynZone);
    }
    dynZone.innerHTML = buttonsHtml;
  }

  // ==========================================
  // TIMING BREAKDOWN DISPLAY
  // ==========================================
  function renderTimingBreakdown(timing, totalMs) {
    // Find or create the timing breakdown container below the telemetry grid
    const container = resultsActive ? resultsActive.querySelector('.timing-breakdown') : null;
    if (!container) return; // section not in HTML – skip gracefully
    if (!timing || Object.keys(timing).length === 0) {
      container.style.display = 'none';
      return;
    }
    container.style.display = 'grid';
    const pp   = timing.preprocess_ms   || 0;
    const inf  = timing.inference_ms    || 0;
    const post = timing.postprocess_ms  || 0;
    const tot  = timing.total_processing_ms || totalMs || 0;
    const dev  = timing.device || 'CPU';
    container.innerHTML = `
      <div class="timing-cell"><span class="tele-label">Preprocess</span><strong class="tele-val font-mono">${pp.toFixed(1)} ms</strong></div>
      <div class="timing-cell"><span class="tele-label">Inference</span><strong class="tele-val font-mono">${inf.toFixed(1)} ms</strong></div>
      <div class="timing-cell"><span class="tele-label">Postprocess</span><strong class="tele-val font-mono">${post.toFixed(1)} ms</strong></div>
      <div class="timing-cell"><span class="tele-label">Total</span><strong class="tele-val font-mono">${tot.toFixed(1)} ms</strong></div>
      <div class="timing-cell"><span class="tele-label">Device</span><strong class="tele-val">${escapeHtml(dev)}</strong></div>
    `;
  }

  // ==========================================
  // DUAL-MODEL RESULTS CARDS
  // ==========================================
  function renderAllModelResults(allResults, scanId) {
    // Find or create container for multi-model cards
    let multiContainer = resultsActive ? resultsActive.querySelector('#multiModelResults') : null;
    if (!multiContainer) return; // Not in HTML layout – skip

    if (!allResults || Object.keys(allResults).length === 0) {
      multiContainer.innerHTML = '';
      multiContainer.style.display = 'none';
      return;
    }

    const methodOrder = ['standard_yolo', 'sahi_sliced'];
    const methodLabels = {
      standard_yolo: { name: 'YOLOv8 Standard Detection', badge: 'yolo', badgeText: 'Standard YOLO' },
      sahi_sliced:   { name: 'SAHI Sliced Inference',      badge: 'sahi', badgeText: 'SAHI' }
    };

    let html = '';
    for (const method of methodOrder) {
      const r = allResults[method];
      if (!r) {
        // Not run yet
        const label = methodLabels[method];
        html += `
          <article class="surface-card model-result-card model-result-not-run">
            <div class="model-result-header">
              <span class="compare-badge ${label.badge}">${label.badgeText}</span>
              <span class="model-result-title">${label.name}</span>
              <span class="model-result-status status-not-run">Not performed</span>
            </div>
            <p class="model-result-not-run-msg">This model has not been run on the current scan. Select the model above and click Analyze.</p>
          </article>`;
        continue;
      }

      const label = methodLabels[method] || { name: method, badge: 'yolo', badgeText: method };
      const count = Number(r.stone_count) || 0;
      const topConf = r.top_confidence || 0;
      const infMs   = r.inference_time_ms   || r.processing_time_ms || 0;
      const preMs   = r.preprocess_time_ms  || 0;
      const postMs  = r.postprocess_time_ms || 0;
      const totMs   = r.processing_time_ms  || 0;
      const device  = r.device || 'CPU';
      const annotUrl = r.annotated_image_url ? `${API_BASE}${r.annotated_image_url}` : '';

      const statusClass = count > 0 ? 'status-positive' : 'status-negative';
      const statusText  = count > 0 ? 'Stone-like detection identified' : 'No stone-like detection identified';

      let detectionsRows = '';
      if (Array.isArray(r.detections) && r.detections.length > 0) {
        detectionsRows = r.detections.map(d => {
          const b = d.bbox || [];
          const boxStr = b.length === 4 ? `[${b[0]}, ${b[1]}, ${b[2]}, ${b[3]}]` : '—';
          return `<tr>
            <td><span class="stone-id-badge">Calculus #${d.stone_id || '?'}</span></td>
            <td style="font-family:'IBM Plex Mono',monospace;font-size:0.7rem;">${boxStr}</td>
            <td style="font-family:'IBM Plex Mono',monospace;">${d.width_px || '—'} × ${d.height_px || '—'} px</td>
            <td><span class="stone-conf-badge">${(Number(d.confidence) * 100).toFixed(1)}%</span></td>
          </tr>`;
        }).join('');
      }

      html += `
        <article class="surface-card model-result-card">
          <div class="model-result-header">
            <span class="compare-badge ${label.badge}">${label.badgeText}</span>
            <span class="model-result-title">${label.name}</span>
            <span class="model-result-status ${statusClass}">${statusText}</span>
          </div>
          <div class="telemetry-grid model-tele-grid">
            <div class="telemetry-item"><span class="tele-label">Detections</span><strong class="tele-val">${count}</strong></div>
            <div class="telemetry-item"><span class="tele-label">Top Confidence</span><strong class="tele-val font-mono">${(topConf * 100).toFixed(1)}%</strong></div>
            <div class="telemetry-item"><span class="tele-label">Inference</span><strong class="tele-val font-mono">${infMs.toFixed(1)} ms</strong></div>
            <div class="telemetry-item"><span class="tele-label">Total</span><strong class="tele-val font-mono">${totMs.toFixed(1)} ms</strong></div>
            <div class="telemetry-item"><span class="tele-label">Device</span><strong class="tele-val">${escapeHtml(device)}</strong></div>
          </div>
          ${annotUrl ? `<div class="model-result-image-wrap"><img src="${annotUrl}" alt="${label.name} annotated CT" class="model-result-img" loading="lazy" onerror="this.style.display='none'"></div>` : ''}
          ${detectionsRows ? `
            <div class="table-scroll"><table class="stones-table">
              <thead><tr><th>Stone</th><th>Box [x1,y1,x2,y2]</th><th>Size</th><th>Confidence</th></tr></thead>
              <tbody>${detectionsRows}</tbody>
            </table></div>` : (count === 0 ? `<p class="model-no-detections">No stone-like detection identified by the selected model at the current confidence threshold.</p>` : '')}
        </article>`;
    }

    multiContainer.innerHTML = html;
    multiContainer.style.display = 'block';

    // Lazy-load error handling for model result images
    multiContainer.querySelectorAll('.model-result-img').forEach(img => {
      img.addEventListener('error', () => { img.style.display = 'none'; }, { once: true });
    });
  }

  function showResultsEmptyState() {
    if (resultsEmpty) resultsEmpty.style.display = 'flex';
    if (resultsLoading) resultsLoading.style.display = 'none';
    if (resultsActive) resultsActive.style.display = 'none';
    // Do NOT clear latestAnalysis here – preserve it so second model run can reuse scan_id
    if (localizedStonesCard) localizedStonesCard.style.display = 'none';
  }

  function exportLatestJson() {
    if (!latestAnalysis) return;
    const dataStr = 'data:text/json;charset=utf-8,' + encodeURIComponent(JSON.stringify(latestAnalysis, null, 2));
    const a = document.createElement('a');
    a.href = dataStr;
    a.download = `KidneyGuard_${latestAnalysis.scan_id || 'result'}.json`;
    document.body.appendChild(a);
    a.click();
    a.remove();
  }

  // ==========================================
  // SCAN HISTORY (SQLITE BACKEND)
  // ==========================================
  async function loadAndRenderHistory() {
    try {
      const res = await fetch(`${API_BASE}/api/history?limit=1000`);
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `History API returned ${res.status}`);
      cachedScans = Array.isArray(data.scans) ? data.scans : [];
      if (historyError) historyError.style.display = 'none';
      if (historyCounter) historyCounter.textContent = cachedScans.length;
      const recordCount = document.getElementById('historyRecordCount');
      if (recordCount) recordCount.textContent = `${cachedScans.length} available records`;
      updateDashboardMetrics(cachedScans);
      renderReports(cachedScans);
    } catch (error) {
      cachedScans = [];
      if (historyError) {
        historyError.textContent = `Unable to load scan history: ${error.message}`;
        historyError.style.display = 'block';
      }
      if (historyCounter) historyCounter.textContent = '—';
      updateDashboardMetrics(null);
      renderReports([]);
      console.warn('[KidneyGuard] Could not fetch history from API:', error);
    }

    let filtered = cachedScans;
    if (currentFilter === 'stone') {
      filtered = cachedScans.filter(isStonePositive);
    } else if (currentFilter === 'normal') {
      filtered = cachedScans.filter(isZeroDetection);
    }

    if (!historyTableBody || !historyEmpty) return;

    if (filtered.length === 0) {
      historyTableBody.innerHTML = '';
      historyEmpty.style.display = historyError && historyError.style.display === 'block' ? 'none' : 'flex';
      return;
    }

    historyEmpty.style.display = 'none';
    historyTableBody.innerHTML = filtered.map(item => {
      const isUncertain = isUncertainScan(item);
      const isStone = isStonePositive(item);
      const isZero = isZeroDetection(item);
      let badgeClass = 'badge-result';
      let label = 'Other / unclassified';
      const confidence = Number(item.confidence);
      let confFormatted = Number.isFinite(confidence) && !isUncertain ? `${(confidence * 100).toFixed(1)}%` : 'N/A';

      if (isUncertain) {
        badgeClass = 'badge-result uncertain'; label = 'Uncertain input';
      } else if (isStone) {
        badgeClass = 'badge-result stone'; label = 'Stone-positive';
      } else if (isZero) {
        badgeClass = 'badge-result normal'; label = 'Zero detections';
      }

      return `
        <tr>
          <td>${item.image_filename
            ? `<img class="table-thumb" src="${API_BASE}/api/image/${encodeURIComponent(item.id)}/annotated" alt="Annotated CT scan" loading="lazy">`
            : '<span class="table-thumb table-thumb-empty" aria-label="No preview available">CT</span>'}</td>
          <td>
            <span class="history-id">${escapeHtml(item.id)}</span>
            <span class="history-filename">${escapeHtml(item.filename)}</span>
          </td>
          <td>${escapeHtml(item.timestamp)}</td>
          <td><span class="${badgeClass}">${label}</span></td>
          <td><strong class="font-mono">${confFormatted}</strong></td>
          <td><span class="status-label">${escapeHtml(item.status || 'UNKNOWN')}</span></td>
          <td><div class="history-actions">
            <button class="btn btn-secondary btn-sm" data-history-action="view" data-scan-id="${escapeHtml(item.id)}">View</button>
            <button class="btn btn-primary btn-sm" data-history-action="pdf" data-scan-id="${escapeHtml(item.id)}">PDF</button>
          </div></td>
        </tr>
      `;
    }).join('');

    historyTableBody.querySelectorAll('.table-thumb[src]').forEach(image => {
      image.addEventListener('error', () => {
        const placeholder = document.createElement('span');
        placeholder.className = 'table-thumb table-thumb-empty';
        placeholder.setAttribute('aria-label', 'Preview unavailable');
        placeholder.textContent = 'CT';
        image.replaceWith(placeholder);
      }, { once: true });
    });
  }

  function isUncertainScan(scan) {
    return scan.status === 'UNCERTAIN_RESULT' || (scan.prediction || '').toUpperCase().includes('UNCERTAIN');
  }
  function isStonePositive(scan) {
    const prediction = (scan.prediction || '').toUpperCase();
    return !isUncertainScan(scan) && prediction.includes('STONE') && !prediction.includes('NO');
  }
  function isZeroDetection(scan) {
    const prediction = (scan.prediction || '').toUpperCase().replace(/[_-]+/g, ' ');
    return !isUncertainScan(scan) && !isStonePositive(scan)
      && (prediction.includes('NO STONE') || /\bNORMAL\b/.test(prediction));
  }

  function updateDashboardMetrics(scans) {
    const value = (id, text) => { const el = document.getElementById(id); if (el) el.textContent = text; };
    if (!Array.isArray(scans)) {
      ['totalScansMetric', 'positiveScansMetric', 'negativeScansMetric',
        'dashboardMeanDetectionsMetric', 'averageLatencyMetric', 'averageConfidenceMetric',
        'performanceLatency', 'performanceConfidence', 'performanceDetections'
      ].forEach(id => value(id, '—'));
      renderOutcomeChart(null, document.getElementById('outcomeChart'));
      renderOutcomeChart(null, document.getElementById('performanceChart'));
      return;
    }

    const positive = scans.filter(isStonePositive).length;
    const uncertain = scans.filter(isUncertainScan).length;
    const negative = scans.filter(isZeroDetection).length;
    const latencies = scans.map(scan => Number(scan.processing_time_ms)).filter(Number.isFinite);
    const confidences = scans.filter(scan => scan.status === 'SUCCESS' && !isUncertainScan(scan))
      .map(scan => Number(scan.confidence)).filter(Number.isFinite);
    const meanLatency = latencies.length ? `${(latencies.reduce((s, v) => s + v, 0) / latencies.length).toFixed(1)} ms` : '—';
    const meanConfidence = confidences.length ? `${(confidences.reduce((s, v) => s + v, 0) / confidences.length * 100).toFixed(1)}%` : '—';
    const detectionCounts = scans.reduce((counts, scan) => {
      if (!scan.detections_json) return counts;
      try { const p = JSON.parse(scan.detections_json); if (Array.isArray(p)) counts.push(p.length); } catch { /* skip */ }
      return counts;
    }, []);
    const detections = detectionCounts.reduce((t, c) => t + c, 0);
    const meanDetections = detectionCounts.length ? (detections / detectionCounts.length).toFixed(1) : '—';

    value('totalScansMetric', String(scans.length));
    value('positiveScansMetric', String(positive));
    value('negativeScansMetric', String(negative));
    value('dashboardMeanDetectionsMetric', meanDetections);
    value('averageLatencyMetric', meanLatency);
    value('averageConfidenceMetric', meanConfidence);
    value('performanceLatency', meanLatency);
    value('performanceConfidence', meanConfidence);
    value('performanceDetections', String(detections));
    value('chartPeriodLabel', `${scans.length} available records`);
    renderOutcomeChart(scans, document.getElementById('outcomeChart'));
    renderOutcomeChart(scans, document.getElementById('performanceChart'));
  }

  function renderOutcomeChart(scans, container) {
    if (!container) return;
    container.innerHTML = '';
    if (!Array.isArray(scans) || scans.length === 0) {
      container.innerHTML = '<p class="chart-empty">No backend history available.</p>';
      container.setAttribute('aria-label', 'No backend scan history available');
      return;
    }
    const counts = {
      positive: scans.filter(isStonePositive).length,
      negative: scans.filter(isZeroDetection).length,
      uncertain: scans.filter(isUncertainScan).length,
      other: scans.filter(s => !isStonePositive(s) && !isZeroDetection(s) && !isUncertainScan(s)).length
    };
    const maxCount = Math.max(1, counts.positive, counts.negative, counts.uncertain, counts.other);
    const labels = [
      ['positive', 'Stone-positive'],
      ['negative', 'Zero detections'],
      ['uncertain', 'Uncertain'],
      ['other', 'Other']
    ];
    container.style.height = container.id === 'performanceChart' ? '230px' : '120px';
    container.setAttribute('aria-label', `From ${scans.length} backend records: ${counts.positive} stone-positive, ${counts.negative} zero-detection, ${counts.uncertain} uncertain, ${counts.other} other`);
    container.innerHTML = labels.map(([key, label]) => {
      const count = counts[key];
      const height = count ? Math.max(5, count / maxCount * 100) : 0;
      return `<div class="chart-column" title="${label}: ${count}"><div class="chart-stack" style="height:${height}%"><i class="chart-segment ${key}"></i></div><span class="chart-column-label">${count}</span></div>`;
    }).join('');
  }

  function renderReports(scans) {
    if (!reportsList || !reportsEmpty) return;
    reportsEmpty.style.display = scans.length ? 'none' : 'flex';
    reportsList.innerHTML = scans.map(scan => `
      <div class="report-row">
        <div class="report-meta"><strong>${escapeHtml(scan.filename || scan.id)}</strong><span>${escapeHtml(scan.id)} · ${escapeHtml(scan.timestamp)} · ${escapeHtml(scan.prediction || 'Prediction unavailable')}</span></div>
        <button type="button" class="btn btn-primary btn-sm" data-report-id="${escapeHtml(scan.id)}">Download PDF</button>
      </div>
    `).join('');
    reportsList.querySelectorAll('[data-report-id]').forEach(button => {
      button.addEventListener('click', () => window.downloadPdfReport(button.dataset.reportId));
    });
  }

  function setupHistoryControls() {
    filterButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        filterButtons.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        currentFilter = btn.getAttribute('data-filter');
        loadAndRenderHistory();
      });
    });

    if (historyTableBody) {
      historyTableBody.addEventListener('click', (event) => {
        const button = event.target.closest('[data-history-action]');
        if (!button) return;
        if (button.dataset.historyAction === 'view') window.viewScanDetail(button.dataset.scanId);
        if (button.dataset.historyAction === 'pdf') window.downloadPdfReport(button.dataset.scanId);
      });
    }

    if (btnClearHistory) {
      btnClearHistory.addEventListener('click', async () => {
        if (confirm('Are you sure you want to clear your entire scan history from the database?')) {
          try {
            const res = await fetch(`${API_BASE}/api/history`, { method: 'DELETE' });
            if (!res.ok) {
              const data = await res.json().catch(() => ({}));
              throw new Error(data.detail || `History clear returned ${res.status}`);
            }
            await loadAndRenderHistory();
          } catch (error) {
            if (historyError) {
              historyError.textContent = `Unable to clear scan history: ${error.message}`;
              historyError.style.display = 'block';
            }
          }
        }
      });
    }
  }

  // ==========================================
  // GLOBAL HELPER FUNCTIONS
  // ==========================================
  window.downloadPdfReport = function(scanId) {
    window.open(`${API_BASE}/api/report/${scanId}`, '_blank');
  };

  window.viewScanDetail = function(scanId) {
    const item = cachedScans.find(s => s.id === scanId);
    if (!item) return;

    const isUncertain = isUncertainScan(item);
    const isStone = isStonePositive(item);
    const confidence = Number(item.confidence);
    const confFormatted = isUncertain || !Number.isFinite(confidence) ? 'N/A' : `${(confidence * 100).toFixed(2)}%`;

    let detectionsTableHtml = '';
    let detectionsError = '';
    if (item.detections_json) {
      try {
        const dets = JSON.parse(item.detections_json);
        if (Array.isArray(dets) && dets.length > 0) {
          detectionsTableHtml = `
            <section class="detail-detections"><h3>Localized detections (${dets.length})</h3>
              <div class="table-scroll"><table class="stones-table"><thead><tr><th>Stone</th><th>Box [x1, y1, x2, y2]</th><th>Size</th><th>Confidence</th></tr></thead>
                <tbody>${dets.map((d, index) => {
                  const box = Array.isArray(d.bbox) ? d.bbox.join(', ') : 'Not available';
                  const detConfidence = Number(d.confidence);
                  return `<tr><td>#${escapeHtml(String(d.stone_id || index + 1))}</td><td>[${escapeHtml(box)}]</td><td>${escapeHtml(`${d.width_px || '—'} × ${d.height_px || '—'} px`)}</td><td>${Number.isFinite(detConfidence) ? `${(detConfidence * 100).toFixed(1)}%` : 'N/A'}</td></tr>`;
                }).join('')}</tbody></table></div>
            </section>
          `;
        }
      } catch (error) {
        detectionsError = `<p class="history-error">Stored detection details could not be decoded: ${escapeHtml(error.message)}</p>`;
      }
    }

    modalScanTitle.textContent = `Scan Record: ${item.id}`;
    modalScanBody.innerHTML = `
      <div class="detail-summary">
        <div class="detail-summary-icon">${isUncertain ? '!' : isStone ? '◇' : '✓'}</div>
        <div class="detail-summary-copy">
          <h3>${escapeHtml(item.filename)}</h3>
          <p>${escapeHtml(item.timestamp)}</p>
          <span class="badge-result ${isUncertain ? 'uncertain' : isStone ? 'stone' : 'normal'}">${escapeHtml(item.prediction)}</span>
          <span class="detail-status">${escapeHtml(item.status || 'UNKNOWN')}</span>
        </div>
      </div>
      <div class="telemetry-grid">
        <div class="telemetry-item"><span class="tele-label">Confidence</span><strong class="tele-val">${confFormatted}</strong></div>
        <div class="telemetry-item"><span class="tele-label">Latency</span><strong class="tele-val font-mono">${Number.isFinite(Number(item.processing_time_ms)) ? `${Number(item.processing_time_ms).toFixed(2)} ms` : 'Not reported'}</strong></div>
        <div class="telemetry-item"><span class="tele-label">Notes / Architecture</span><strong class="tele-val">${escapeHtml(item.notes || 'Not reported')}</strong></div>
      </div>
      ${detectionsTableHtml}
      ${detectionsError}
      <div class="detail-actions"><button type="button" class="btn btn-primary btn-sm" id="btnModalDownloadPdf">Download PDF report</button></div>
      <div class="disclaimer-callout"><span aria-hidden="true">!</span><span>Research prototype only. Not intended for medical diagnosis.</span></div>
    `;

    detailModal.style.display = 'flex';
    document.getElementById('btnModalDownloadPdf').addEventListener('click', () => window.downloadPdfReport(item.id));
  };

  // ==========================================
  // MODAL LOGIC
  // ==========================================
  function setupModal() {
    if (btnCloseModal) btnCloseModal.addEventListener('click', closeModal);
    if (detailModal) detailModal.addEventListener('click', (e) => { if (e.target === detailModal) closeModal(); });
  }
  function closeModal() {
    if (detailModal) detailModal.style.display = 'none';
  }

  function escapeHtml(string) {
    if (string === null || string === undefined) return '';
    const div = document.createElement('div');
    div.textContent = String(string);
    return div.innerHTML;
  }

  // Run initialization
  init();
});
