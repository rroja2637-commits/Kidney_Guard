/**
 * Kidney Guard – AI-Based Kidney Stone Classification Web Application
 * Frontend Logic (Vanilla JavaScript)
 * Connected to FastAPI Backend (YOLOv8 Classification)
 * 
 * Medical Research Disclaimer:
 * "Research prototype only. Not intended for medical diagnosis."
 */

document.addEventListener('DOMContentLoaded', () => {
  // ==========================================
  // CONFIGURATION & STATE
  // ==========================================
  // Dynamically resolve API URL: supports direct FastAPI serving (port 8000) or Live Server (port 5500)
  const API_BASE = window.location.origin.includes(':5500')
    ? 'http://127.0.0.1:8000'
    : window.location.origin;

  let currentFile = null;
  let currentImageDataUrl = '';
  let latestAnalysis = null;
  let cachedScans = [];
  let currentFilter = 'all';

  // Allowed Medical Scan File Types (JPG, JPEG, PNG, WEBP)
  const ALLOWED_EXTENSIONS = ['jpg', 'jpeg', 'png', 'webp'];
  const ALLOWED_MIME_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];

  // DOM Elements - Navigation & Shell
  const navItems = document.querySelectorAll('.nav-item');
  const tabPanes = document.querySelectorAll('.tab-pane');
  const breadcrumb = document.getElementById('currentBreadcrumb');
  const historyCounter = document.getElementById('historyCounter');
  const timeBox = document.getElementById('currentTimeBox');

  // DOM Elements - Upload Zone
  const dropZone = document.getElementById('dropZone');
  const fileInput = document.getElementById('fileInput');
  const dropZoneIdle = document.getElementById('dropZoneIdle');
  const previewContainer = document.getElementById('previewContainer');
  const previewImage = document.getElementById('previewImage');
  const previewFileName = document.getElementById('previewFileName');
  const previewFileSize = document.getElementById('previewFileSize');
  const btnClearImage = document.getElementById('btnClearImage');
  const btnAnalyze = document.getElementById('btnAnalyze');
  const analyzeBtnText = document.getElementById('analyzeBtnText');
  const analyzeSpinner = document.getElementById('analyzeSpinner');
  const analyzeIcon = document.getElementById('analyzeIcon');
  const btnLoadStoneSample = document.getElementById('btnLoadStoneSample');
  const btnLoadNormalSample = document.getElementById('btnLoadNormalSample');

  // DOM Elements - Error Notice
  const uploadErrorBox = document.getElementById('uploadErrorBox');
  const uploadErrorMessage = document.getElementById('uploadErrorMessage');
  const btnCloseError = document.getElementById('btnCloseError');

  // DOM Elements - Classification Results
  const resultsEmpty = document.getElementById('resultsEmpty');
  const resultsLoading = document.getElementById('resultsLoading');
  const resultsActive = document.getElementById('resultsActive');
  const loadingStepText = document.getElementById('loadingStepText');
  const scanProgressBar = document.getElementById('scanProgressBar');
  const verdictBanner = document.getElementById('verdictBanner');
  const verdictTitle = document.getElementById('verdictTitle');
  const verdictDescription = document.getElementById('verdictDescription');
  const verdictIconContainer = document.getElementById('verdictIconContainer');
  const confidenceValue = document.getElementById('confidenceValue');
  const confidenceNote = document.getElementById('confidenceNote');
  const resultImagePreview = document.getElementById('resultImagePreview');
  const probStoneText = document.getElementById('probStoneText');
  const probStoneBar = document.getElementById('probStoneBar');
  const probNormalText = document.getElementById('probNormalText');
  const probNormalBar = document.getElementById('probNormalBar');
  const heuristicWarningBox = document.getElementById('heuristicWarningBox');
  const heuristicWarningText = document.getElementById('heuristicWarningText');
  const scanIdDisplay = document.getElementById('scanIdDisplay');
  const teleLatency = document.getElementById('teleLatency');
  const teleStatus = document.getElementById('teleStatus');
  const btnDownloadPdf = document.getElementById('btnDownloadPdf');
  const btnExportJson = document.getElementById('btnExportJson');
  const btnResetScan = document.getElementById('btnResetScan');

  // DOM Elements - History
  const historyTableBody = document.getElementById('historyTableBody');
  const historyEmpty = document.getElementById('historyEmpty');
  const btnClearHistory = document.getElementById('btnClearHistory');
  const filterButtons = document.querySelectorAll('.btn-filter');

  // DOM Elements - Inspection Modal
  const detailModal = document.getElementById('detailModal');
  const btnCloseModal = document.getElementById('btnCloseModal');
  const modalScanTitle = document.getElementById('modalScanTitle');
  const modalScanBody = document.getElementById('modalScanBody');

  // ==========================================
  // INITIALIZATION
  // ==========================================
  function init() {
    updateClock();
    setInterval(updateClock, 1000);
    setupNavigation();
    setupDropZone();
    setupSampleButtons();
    setupAnalyzeFlow();
    setupHistoryControls();
    setupModal();
    checkBackendHealth();
    loadAndRenderHistory();
  }

  function updateClock() {
    const now = new Date();
    const dateStr = now.toISOString().split('T')[0];
    const timeStr = now.toTimeString().split(' ')[0];
    if (timeBox) timeBox.textContent = `${dateStr} ${timeStr}`;
  }

  // ==========================================
  // BACKEND HEALTH STATUS CHECK
  // ==========================================
  async function checkBackendHealth() {
    try {
      const res = await fetch(`${API_BASE}/api/health`);
      if (res.ok) {
        const data = await res.json();
        console.log('[KidneyGuard] Connected to backend API:', data);
      }
    } catch (e) {
      console.warn('[KidneyGuard] Backend health check unreachable:', e);
    }
  }

  // ==========================================
  // TAB NAVIGATION
  // ==========================================
  function setupNavigation() {
    navItems.forEach(btn => {
      btn.addEventListener('click', () => {
        const targetTab = btn.getAttribute('data-tab');
        switchTab(targetTab);
      });
    });

    const btnGoToScan = document.getElementById('btnGoToScan');
    if (btnGoToScan) {
      btnGoToScan.addEventListener('click', () => switchTab('scan'));
    }

    const btnLearnMore = document.getElementById('btnLearnMore');
    if (btnLearnMore) {
      btnLearnMore.addEventListener('click', () => switchTab('about'));
    }
  }

  function switchTab(tabId) {
    navItems.forEach(btn => {
      if (btn.getAttribute('data-tab') === tabId) {
        btn.classList.add('active');
      } else {
        btn.classList.remove('active');
      }
    });

    tabPanes.forEach(pane => {
      if (pane.id === `tab-${tabId}`) {
        pane.classList.add('active');
      } else {
        pane.classList.remove('active');
      }
    });

    const titleMap = {
      dashboard: 'Dashboard',
      scan: 'Scan CT Analysis',
      history: 'Scan History',
      about: 'About Project'
    };
    if (breadcrumb) {
      breadcrumb.textContent = titleMap[tabId] || 'Workspace';
    }

    if (tabId === 'history') {
      loadAndRenderHistory();
    }
  }

  // ==========================================
  // ERROR BANNER HELPERS
  // ==========================================
  function showUploadError(message) {
    if (uploadErrorMessage && uploadErrorBox) {
      uploadErrorMessage.textContent = message;
      uploadErrorBox.style.display = 'flex';
    }
  }

  function hideUploadError() {
    if (uploadErrorBox) {
      uploadErrorBox.style.display = 'none';
    }
  }

  // ==========================================
  // FILE VALIDATION
  // ==========================================
  function validateMedicalScanFile(file) {
    if (!file || !file.name) {
      return {
        valid: false,
        error: 'No file detected. Please upload an abdominal CT scan (JPG, JPEG, PNG, WEBP).'
      };
    }

    const fileName = file.name.trim();
    const lastDotIndex = fileName.lastIndexOf('.');

    if (lastDotIndex === -1 || lastDotIndex === fileName.length - 1) {
      return {
        valid: false,
        error: `Rejected "${fileName}": File has no valid extension (.jpg, .jpeg, .png, .webp).`
      };
    }

    const ext = fileName.substring(lastDotIndex + 1).toLowerCase();

    // Specific messages for common rejected formats
    if (['xlsx', 'xls', 'xlsm', 'xlsb'].includes(ext)) {
      return {
        valid: false,
        error: `Rejected Excel file "${fileName}". Kidney Guard only accepts medical image scans. Spreadsheets cannot be analyzed.`
      };
    }
    if (ext === 'csv') {
      return {
        valid: false,
        error: `Rejected CSV data file "${fileName}". Tabular data cannot be analyzed by the medical vision model.`
      };
    }
    if (ext === 'pdf') {
      return {
        valid: false,
        error: `Rejected PDF document "${fileName}". Please extract or screenshot your CT slice as a JPG or PNG image.`
      };
    }
    if (['docx', 'doc', 'rtf', 'odt'].includes(ext)) {
      return {
        valid: false,
        error: `Rejected Word document "${fileName}". Only medical image scans are supported.`
      };
    }

    if (!ALLOWED_EXTENSIONS.includes(ext)) {
      return {
        valid: false,
        error: `Unsupported file extension ".${ext}". Accepted formats: JPG, JPEG, PNG, WEBP.`
      };
    }

    if (file.type && !ALLOWED_MIME_TYPES.includes(file.type.toLowerCase())) {
      return {
        valid: false,
        error: `Invalid MIME type (${file.type}) for "${fileName}". Only valid image formats are accepted.`
      };
    }

    return { valid: true };
  }

  // ==========================================
  // IMAGE UPLOAD & DRAG/DROP
  // ==========================================
  function setupDropZone() {
    if (btnCloseError) {
      btnCloseError.addEventListener('click', hideUploadError);
    }

    dropZone.addEventListener('click', (e) => {
      if (e.target.closest('#btnClearImage')) return;
      fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) {
        handleFileSelected(e.target.files[0]);
      }
    });

    // Drag & Drop
    ['dragenter', 'dragover'].forEach(eventName => {
      dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.add('drag-active');
      }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
      dropZone.addEventListener(eventName, (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove('drag-active');
      }, false);
    });

    dropZone.addEventListener('drop', (e) => {
      const dt = e.dataTransfer;
      const files = dt.files;
      if (files && files[0]) {
        handleFileSelected(files[0]);
      }
    });

    btnClearImage.addEventListener('click', (e) => {
      e.stopPropagation();
      resetScanInput();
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
    previewFileName.textContent = name;
    previewFileSize.textContent = size;
    previewImage.src = src;
    dropZoneIdle.style.display = 'none';
    previewContainer.style.display = 'flex';
    btnAnalyze.disabled = false;
  }

  function resetScanInput() {
    currentFile = null;
    currentImageDataUrl = '';
    fileInput.value = '';
    previewImage.src = '';
    dropZoneIdle.style.display = 'flex';
    previewContainer.style.display = 'none';
    btnAnalyze.disabled = true;
  }

  function formatBytes(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
  }

  // ==========================================
  // SAMPLE PRESETS GENERATOR
  // ==========================================
  function createSampleCtSvg(hasStone) {
    const stoneMarkup = hasStone ? `
      <g filter="url(#stoneGlow)">
        <ellipse cx="320" cy="205" rx="14" ry="11" fill="#ffffff" stroke="#fecaca" stroke-width="2"/>
        <circle cx="320" cy="205" r="5" fill="#f87171"/>
      </g>
      <circle cx="320" cy="205" r="28" fill="none" stroke="#ef4444" stroke-width="1.5" stroke-dasharray="3,3" opacity="0.8"/>
    ` : '';

    return `
      <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 400" width="500" height="400">
        <defs>
          <radialGradient id="bodyGrad" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="#2a334a"/>
            <stop offset="70%" stop-color="#141c2e"/>
            <stop offset="98%" stop-color="#0a0f1d"/>
            <stop offset="100%" stop-color="#000000"/>
          </radialGradient>
          <filter id="stoneGlow" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="3" result="blur" />
            <feComposite in="SourceGraphic" in2="blur" operator="over" />
          </filter>
        </defs>
        <rect width="500" height="400" fill="#040711"/>
        <path d="M120 70 Q250 50 380 70 Q450 160 440 260 Q420 350 250 360 Q80 350 60 260 Q50 160 120 70 Z" fill="url(#bodyGrad)" stroke="#475569" stroke-width="3" opacity="0.9"/>
        <ellipse cx="250" cy="285" rx="34" ry="26" fill="#cbd5e1" stroke="#f8fafc" stroke-width="2"/>
        <circle cx="250" cy="285" r="10" fill="#0b1329"/>
        <path d="M216 285 L180 310 M284 285 L320 310 M250 311 L250 340" stroke="#cbd5e1" stroke-width="6" stroke-linecap="round"/>
        <path d="M110 120 Q200 110 215 170 Q215 240 160 260 Q90 240 95 160 Z" fill="#334155" opacity="0.85" stroke="#64748b" stroke-width="1.5"/>
        <path d="M380 130 Q410 170 395 210 Q365 220 355 170 Z" fill="#334155" opacity="0.85" stroke="#64748b" stroke-width="1.5"/>
        <path d="M140 180 C155 170, 190 185, 185 225 C180 255, 145 260, 135 235 C130 215, 130 190, 140 180 Z" fill="#3b4861" stroke="#94a3b8" stroke-width="2"/>
        <circle cx="160" cy="215" r="8" fill="#1e293b"/>
        <path d="M360 180 C345 170, 310 185, 315 225 C320 255, 355 260, 365 235 C370 215, 370 190, 360 180 Z" fill="#3b4861" stroke="#94a3b8" stroke-width="2"/>
        <circle cx="340" cy="215" r="8" fill="#1e293b"/>
        ${stoneMarkup}
        <text x="20" y="30" fill="#64748b" font-family="monospace" font-size="11">AXIAL ABDOMEN CT - KUB PROTOCOL</text>
        <text x="20" y="46" fill="#64748b" font-family="monospace" font-size="10">KV: 120 | mA: 240 | SLICE: 2.5mm</text>
        <text x="375" y="30" fill="#a855f7" font-family="monospace" font-size="10" font-weight="bold">SAMPLE PRESET</text>
        <text x="20" y="385" fill="#f59e0b" font-family="monospace" font-size="9">Research prototype only. Not for medical diagnosis.</text>
      </svg>
    `;
  }

  function svgToJpegFile(svgString, filename, callback) {
    const img = new Image();
    const svgBlob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
    const URL = window.URL || window.webkitURL || window;
    const blobURL = URL.createObjectURL(svgBlob);

    img.onload = function() {
      const canvas = document.createElement('canvas');
      canvas.width = 500;
      canvas.height = 400;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0);
      URL.revokeObjectURL(blobURL);
      canvas.toBlob((blob) => {
        const file = new File([blob], filename, { type: 'image/jpeg' });
        const dataUrl = canvas.toDataURL('image/jpeg', 0.9);
        callback(file, dataUrl);
      }, 'image/jpeg', 0.9);
    };
    img.src = blobURL;
  }

  function setupSampleButtons() {
    btnLoadStoneSample.addEventListener('click', () => {
      hideUploadError();
      const svg = createSampleCtSvg(true);
      svgToJpegFile(svg, 'sample_stone_scan.jpg', (file, dataUrl) => {
        currentFile = file;
        currentImageDataUrl = dataUrl;
        displayPreview('sample_stone_scan.jpg', formatBytes(file.size), dataUrl);
        showResultsEmptyState();
      });
    });

    btnLoadNormalSample.addEventListener('click', () => {
      hideUploadError();
      const svg = createSampleCtSvg(false);
      svgToJpegFile(svg, 'sample_normal_scan.jpg', (file, dataUrl) => {
        currentFile = file;
        currentImageDataUrl = dataUrl;
        displayPreview('sample_normal_scan.jpg', formatBytes(file.size), dataUrl);
        showResultsEmptyState();
      });
    });
  }

  // ==========================================
  // ANALYZE SCAN (REAL API INTEGRATION)
  // ==========================================
  function setupAnalyzeFlow() {
    btnAnalyze.addEventListener('click', () => {
      if (!currentFile) return;
      executeAnalysis();
    });

    btnResetScan.addEventListener('click', () => {
      resetScanInput();
      showResultsEmptyState();
      hideUploadError();
    });

    btnExportJson.addEventListener('click', exportLatestJson);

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

    // 1. Enter Loading State
    btnAnalyze.disabled = true;
    analyzeBtnText.textContent = 'Running YOLOv8 Inference...';
    analyzeSpinner.style.display = 'inline-block';
    analyzeIcon.style.display = 'none';

    resultsEmpty.style.display = 'none';
    resultsActive.style.display = 'none';
    resultsLoading.style.display = 'flex';
    scanProgressBar.style.width = '15%';

    if (loadingStepText) {
      loadingStepText.textContent = 'Uploading scan and verifying input integrity...';
    }

    const formData = new FormData();
    formData.append('file', currentFile);

    try {
      scanProgressBar.style.width = '45%';
      if (loadingStepText) {
        loadingStepText.textContent = 'Executing YOLOv8 neural network forward pass...';
      }

      const response = await fetch(`${API_BASE}/api/predict`, {
        method: 'POST',
        body: formData
      });

      scanProgressBar.style.width = '85%';
      if (loadingStepText) {
        loadingStepText.textContent = 'Parsing classification probabilities and logging scan...';
      }

      if (!response.ok) {
        const errJson = await response.json().catch(() => ({}));
        const errMsg = errJson.detail || `Server returned status ${response.status}`;
        throw new Error(errMsg);
      }

      const data = await response.json();
      scanProgressBar.style.width = '100%';

      setTimeout(() => {
        renderPredictionResults(data);
        loadAndRenderHistory();
      }, 250);

    } catch (err) {
      console.error('[KidneyGuard] Analysis failed:', err);
      showUploadError(`Analysis error: ${err.message}`);
      showResultsEmptyState();
    } finally {
      btnAnalyze.disabled = false;
      analyzeBtnText.textContent = 'Analyze CT Image';
      analyzeSpinner.style.display = 'none';
      analyzeIcon.style.display = 'inline-block';
      resultsLoading.style.display = 'none';
    }
  }

  function renderPredictionResults(data) {
    latestAnalysis = data;
    resultsActive.style.display = 'block';

    const verdict = data.verdict || 'UNKNOWN';
    const confPercent = ((data.confidence || 0) * 100).toFixed(2);
    const probNormal = (((data.class_probabilities && data.class_probabilities.normal) || 0) * 100).toFixed(2);
    const probStone = (((data.class_probabilities && data.class_probabilities.stone) || 0) * 100).toFixed(2);

    // Update Verdict Banner Styling
    if (verdict === 'STONE DETECTED') {
      verdictBanner.className = 'verdict-banner stone-positive';
      verdictIconContainer.innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
          <circle cx="12" cy="12" r="10"></circle>
          <line x1="12" y1="8" x2="12" y2="12"></line>
          <line x1="12" y1="16" x2="12.01" y2="16"></line>
        </svg>
      `;
      verdictTitle.textContent = 'STONE DETECTED';
      verdictDescription.textContent = data.clinical_message || 'Hyperdense renal calculus features identified by YOLOv8 model.';
    } else if (verdict === 'NO STONE CLASSIFIED') {
      verdictBanner.className = 'verdict-banner stone-negative';
      verdictIconContainer.innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
          <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
          <polyline points="22 4 12 14.01 9 11.01"></polyline>
        </svg>
      `;
      verdictTitle.textContent = 'NO STONE CLASSIFIED';
      verdictDescription.textContent = data.clinical_message || 'Normal renal parenchyma classified with no significant calculus.';
    } else if (verdict === 'UNCERTAIN RESULT') {
      verdictBanner.className = 'verdict-banner';
      verdictBanner.style.background = 'rgba(245, 158, 11, 0.15)';
      verdictBanner.style.border = '1px solid rgba(245, 158, 11, 0.45)';
      verdictIconContainer.innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="#fbbf24" stroke-width="2.2">
          <circle cx="12" cy="12" r="10"></circle>
          <line x1="12" y1="8" x2="12" y2="12"></line>
          <line x1="12" y1="16" x2="12.01" y2="16"></line>
        </svg>
      `;
      verdictTitle.textContent = 'UNCERTAIN RESULT';
      verdictDescription.textContent = data.clinical_message || 'Borderline confidence or atypical CT appearance. Clinical review required.';
    } else {
      verdictBanner.className = 'verdict-banner';
      verdictBanner.style.background = 'rgba(239, 68, 68, 0.15)';
      verdictBanner.style.border = '1px solid rgba(239, 68, 68, 0.45)';
      verdictIconContainer.innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="#ef4444" stroke-width="2.2">
          <circle cx="12" cy="12" r="10"></circle>
          <line x1="15" y1="9" x2="9" y2="15"></line>
          <line x1="9" y1="9" x2="15" y2="15"></line>
        </svg>
      `;
      verdictTitle.textContent = verdict;
      verdictDescription.textContent = data.clinical_message || 'Uploaded input failed medical CT scan criteria.';
    }

    // Confidence
    confidenceValue.textContent = `${confPercent}%`;
    if (confidenceNote) {
      confidenceNote.textContent = 'Actual YOLO Softmax Probability';
    }

    // Probabilities Distribution
    if (probStoneText) probStoneText.textContent = `${probStone}%`;
    if (probStoneBar) probStoneBar.style.width = `${probStone}%`;
    if (probNormalText) probNormalText.textContent = `${probNormal}%`;
    if (probNormalBar) probNormalBar.style.width = `${probNormal}%`;

    // Warnings
    if (heuristicWarningBox && heuristicWarningText) {
      if (data.warnings && data.warnings.length > 0) {
        heuristicWarningText.textContent = data.warnings.join(' ');
        heuristicWarningBox.style.display = 'block';
      } else {
        heuristicWarningBox.style.display = 'none';
      }
    }

    // Telemetry
    resultImagePreview.src = currentImageDataUrl;
    if (scanIdDisplay) scanIdDisplay.textContent = `Scan ID: ${data.scan_id}`;
    if (teleLatency) teleLatency.textContent = `${data.processing_time_ms} ms`;
    if (teleStatus) teleStatus.textContent = data.status || 'SUCCESS';
  }

  function showResultsEmptyState() {
    resultsEmpty.style.display = 'flex';
    resultsLoading.style.display = 'none';
    resultsActive.style.display = 'none';
    latestAnalysis = null;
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
      const res = await fetch(`${API_BASE}/api/history`);
      if (res.ok) {
        const data = await res.json();
        cachedScans = data.scans || [];
      } else {
        cachedScans = [];
      }
    } catch (e) {
      console.warn('[KidneyGuard] Could not fetch history from API:', e);
    }

    if (historyCounter) {
      historyCounter.textContent = cachedScans.length;
    }

    let filtered = cachedScans;
    if (currentFilter === 'stone') {
      filtered = cachedScans.filter(s => s.prediction && s.prediction.toUpperCase().includes('STONE') && !s.prediction.toUpperCase().includes('NO'));
    } else if (currentFilter === 'normal') {
      filtered = cachedScans.filter(s => s.prediction && s.prediction.toUpperCase().includes('NO STONE'));
    }

    if (filtered.length === 0) {
      historyTableBody.innerHTML = '';
      historyEmpty.style.display = 'flex';
      return;
    }

    historyEmpty.style.display = 'none';
    historyTableBody.innerHTML = filtered.map(item => {
      const isStone = item.prediction && item.prediction.toUpperCase().includes('STONE') && !item.prediction.toUpperCase().includes('NO');
      const badgeClass = isStone ? 'badge-result stone' : 'badge-result normal';
      const icon = isStone ? '⚠️ Stone Detected' : '✅ No Stone';
      const confFormatted = ((item.confidence || 0) * 100).toFixed(1) + '%';

      return `
        <tr>
          <td>
            <div style="width: 44px; height: 44px; border-radius: 6px; background: #020617; border: 1px solid var(--border-glass); display: flex; align-items: center; justify-content: center; overflow: hidden;">
              <svg viewBox="0 0 24 24" fill="none" stroke="${isStone ? '#f87171' : '#34d399'}" stroke-width="2" style="width: 22px; height: 22px;">
                <circle cx="12" cy="12" r="9"/>
                <path d="M12 3v18M3 12h18"/>
              </svg>
            </div>
          </td>
          <td>
            <span class="history-id">${escapeHtml(item.id)}</span>
            <span class="history-filename">${escapeHtml(item.filename)}</span>
          </td>
          <td>${escapeHtml(item.timestamp)}</td>
          <td>
            <span class="${badgeClass}">${icon}</span>
          </td>
          <td><strong style="font-family: 'JetBrains Mono', monospace;">${confFormatted}</strong></td>
          <td><span class="demo-tag" style="background: rgba(99, 102, 241, 0.15); color: #c084fc; border-color: rgba(99, 102, 241, 0.35);">${escapeHtml(item.status || 'SUCCESS')}</span></td>
          <td style="display: flex; gap: 6px; align-items: center;">
            <button class="btn btn-secondary btn-sm" onclick="window.viewScanDetail('${escapeHtml(item.id)}')">
              View
            </button>
            <button class="btn btn-primary btn-sm" style="padding: 6px 10px;" onclick="window.downloadPdfReport('${escapeHtml(item.id)}')">
              PDF
            </button>
          </td>
        </tr>
      `;
    }).join('');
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

    if (btnClearHistory) {
      btnClearHistory.addEventListener('click', async () => {
        if (confirm('Are you sure you want to clear your entire scan history from the database?')) {
          try {
            const res = await fetch(`${API_BASE}/api/history`, { method: 'DELETE' });
            if (res.ok) {
              cachedScans = [];
              loadAndRenderHistory();
            }
          } catch (e) {
            console.error('Failed to clear history:', e);
          }
        }
      });
    }
  }

  // Global helper functions
  window.downloadPdfReport = function(scanId) {
    window.open(`${API_BASE}/api/report/${scanId}`, '_blank');
  };

  window.viewScanDetail = function(scanId) {
    const item = cachedScans.find(s => s.id === scanId);
    if (!item) return;

    const isStone = item.prediction && item.prediction.toUpperCase().includes('STONE') && !item.prediction.toUpperCase().includes('NO');
    const confFormatted = ((item.confidence || 0) * 100).toFixed(2) + '%';
    const probStoneFormatted = ((item.prob_stone || 0) * 100).toFixed(2) + '%';
    const probNormalFormatted = ((item.prob_normal || 0) * 100).toFixed(2) + '%';

    modalScanTitle.textContent = `Scan Record: ${item.id}`;
    modalScanBody.innerHTML = `
      <div style="display: flex; gap: 20px; align-items: center; margin-bottom: 18px;">
        <div style="width: 80px; height: 80px; border-radius: 8px; background: #020617; border: 1px solid rgba(255,255,255,0.1); display: flex; align-items: center; justify-content: center;">
          <svg viewBox="0 0 24 24" fill="none" stroke="${isStone ? '#f87171' : '#34d399'}" stroke-width="2" style="width: 36px; height: 36px;">
            <circle cx="12" cy="12" r="10"/>
            <path d="${isStone ? 'M12 8v4M12 16h.01' : 'M22 11.08V12a10 10 0 1 1-5.93-9.14 M22 4 12 14.01 9 11.01'}"/>
          </svg>
        </div>
        <div>
          <h4 style="color: #fff; margin-bottom: 6px;">${escapeHtml(item.filename)}</h4>
          <p style="font-size: 0.8rem; color: #94a3b8;">Timestamp: ${escapeHtml(item.timestamp)}</p>
          <div style="margin-top: 8px;">
            <span class="badge-result ${isStone ? 'stone' : 'normal'}">
              ${escapeHtml(item.prediction)}
            </span>
            <span class="demo-tag" style="margin-left: 8px;">STATUS: ${escapeHtml(item.status)}</span>
          </div>
        </div>
      </div>
      <div class="telemetry-grid">
        <div class="telemetry-item">
          <span class="tele-label">Confidence</span>
          <span class="tele-val">${confFormatted}</span>
        </div>
        <div class="telemetry-item">
          <span class="tele-label">Latency</span>
          <span class="tele-val font-mono">${item.processing_time_ms.toFixed(1)} ms</span>
        </div>
        <div class="telemetry-item">
          <span class="tele-label">Stone Probability</span>
          <span class="tele-val font-mono" style="color: #f87171;">${probStoneFormatted}</span>
        </div>
        <div class="telemetry-item">
          <span class="tele-label">Normal Probability</span>
          <span class="tele-val font-mono" style="color: #34d399;">${probNormalFormatted}</span>
        </div>
      </div>
      <div style="margin-top: 18px; display: flex; justify-content: flex-end; gap: 10px;">
        <button class="btn btn-primary btn-sm" onclick="window.downloadPdfReport('${escapeHtml(item.id)}')">
          Download Official PDF
        </button>
      </div>
      <div class="disclaimer-callout" style="margin-top: 16px;">
        <span>Research prototype only. Not intended for medical diagnosis.</span>
      </div>
    `;

    detailModal.style.display = 'flex';
  };

  // ==========================================
  // MODAL LOGIC
  // ==========================================
  function setupModal() {
    btnCloseModal.addEventListener('click', closeModal);
    detailModal.addEventListener('click', (e) => {
      if (e.target === detailModal) closeModal();
    });
  }

  function closeModal() {
    detailModal.style.display = 'none';
  }

  function escapeHtml(string) {
    if (!string) return '';
    const div = document.createElement('div');
    div.textContent = string;
    return div.innerHTML;
  }

  // Run initialization
  init();
});
