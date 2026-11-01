const form = document.getElementById('upload-form');
const videoInput = document.getElementById('video-input');
const dropzone = document.getElementById('dropzone');
const runButton = document.getElementById('run-button');
const fileTitle = document.getElementById('file-title');
const fileSubtitle = document.getElementById('file-subtitle');
const fileLimit = document.getElementById('file-limit');
const serverWarning = document.getElementById('server-warning');
const progressSection = document.getElementById('progress-section');
const resultsSection = document.getElementById('results-section');
const errorPanel = document.getElementById('error-panel');
let activeJobId = null;
let activePollTimer = null;
let activeObjectUrl = null;
let syncPlayback = true;
let syncGuard = false;

const rangeInputs = [
  ['max-blend', 'max-blend-value', value => Number(value).toFixed(2)],
  ['blur-sigma', 'blur-sigma-value', value => Number(value).toFixed(2).replace(/0$/, '').replace(/\.$/, '')],
  ['gamma', 'gamma-value', value => Number(value).toFixed(1)],
  ['temporal-smoothing', 'temporal-smoothing-value', value => Number(value).toFixed(2)],
  ['crf', 'crf-value', value => String(value)],
];
for (const [inputId, outputId, format] of rangeInputs) {
  const input = document.getElementById(inputId);
  const output = document.getElementById(outputId);
  input.addEventListener('input', () => { output.textContent = format(input.value); });
  output.textContent = format(input.value);
}

function humanBytes(bytes) {
  if (!Number.isFinite(bytes)) return '—';
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}
function humanDuration(seconds) {
  if (!Number.isFinite(seconds)) return '—';
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
}
function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
}
function setSelectedFile(file) {
  if (!file) return;
  const allowed = /\.(mp4|mov|m4v|mkv|webm|avi)$/i.test(file.name);
  if (!allowed) {
    showNotice('Choose an MP4, MOV, M4V, MKV, WebM, or AVI video.', 'warning');
    videoInput.value = '';
    return;
  }
  fileTitle.textContent = file.name;
  fileSubtitle.textContent = `${humanBytes(file.size)} · ready to process`;
  fileLimit.textContent = 'Click here to choose a different video';
  dropzone.classList.remove('dragover');
  hideNotice();
}
function showNotice(message, type = 'warning') {
  serverWarning.textContent = message;
  serverWarning.className = `notice notice-${type}`;
}
function hideNotice() {
  serverWarning.textContent = '';
  serverWarning.classList.add('hidden');
}

videoInput.addEventListener('change', () => setSelectedFile(videoInput.files?.[0]));
for (const eventName of ['dragenter', 'dragover']) {
  dropzone.addEventListener(eventName, event => {
    event.preventDefault();
    dropzone.classList.add('dragover');
  });
}
for (const eventName of ['dragleave', 'drop']) {
  dropzone.addEventListener(eventName, event => {
    event.preventDefault();
    dropzone.classList.remove('dragover');
  });
}
dropzone.addEventListener('drop', event => {
  const file = event.dataTransfer?.files?.[0];
  if (!file) return;
  try {
    const transfer = new DataTransfer();
    transfer.items.add(file);
    videoInput.files = transfer.files;
  } catch (_) {
    // The label/input flow remains available if DataTransfer assignment is blocked.
  }
  setSelectedFile(file);
});

async function loadConfig() {
  try {
    const response = await fetch('/api/config');
    const config = await response.json();
    fileLimit.textContent = `MP4, MOV, MKV, WEBM or AVI · up to ${config.max_upload_mb} MB`;
    const neuralOption = document.getElementById('neural-option');
    const neuralNote = document.getElementById('neural-note');
    neuralOption.disabled = !config.neural_available;
    neuralOption.textContent = config.neural_available ? 'MobileNetV3 · checkpoint ready' : 'MobileNetV3 · checkpoint required';
    neuralNote.textContent = config.neural_reason;
    if (!config.ffmpeg_available) {
      showNotice(config.ffmpeg_reason || 'FFmpeg is required to process videos.', 'warning');
      runButton.disabled = true;
    }
  } catch (_) {
    showNotice('The backend did not respond. Start the app with the README run command and refresh.', 'warning');
    runButton.disabled = true;
  }
}

function setProgress(job) {
  progressSection.classList.remove('hidden');
  document.getElementById('progress-title').textContent = job.status === 'completed' ? 'Your comparison is ready' : job.stage || 'Processing video';
  document.getElementById('progress-message').textContent = job.message || '';
  document.getElementById('progress-number').textContent = `${Math.round(job.progress || 0)}%`;
  document.getElementById('progress-fill').style.width = `${Math.max(0, Math.min(100, job.progress || 0))}%`;
  document.getElementById('progress-stage').textContent = job.stage || job.status;
  if (job.status === 'failed') {
    errorPanel.textContent = job.error || 'The processing pipeline failed.';
    errorPanel.classList.remove('hidden');
  } else {
    errorPanel.classList.add('hidden');
  }
}

function setVideo(videoId, url) {
  const element = document.getElementById(videoId);
  element.pause();
  element.src = `${url}?v=${Date.now()}`;
  element.load();
}

function renderHeatmaps(frames) {
  const gallery = document.getElementById('heatmap-gallery');
  document.getElementById('sample-count').textContent = `${frames.length} sampled frame${frames.length === 1 ? '' : 's'}`;
  if (!frames.length) {
    gallery.innerHTML = '<p class="metric-footnote">No sample frames were saved for this run.</p>';
    return;
  }
  gallery.innerHTML = frames.map(frame => `
    <article class="heatmap-sample">
      <div class="heatmap-sample-header"><strong>Frame ${Number(frame.frame).toLocaleString()}</strong><span>${escapeHtml(frame.time_label)}</span></div>
      <div class="heatmap-sample-images">
        <figure><img loading="lazy" src="${escapeHtml(frame.original_url)}" alt="Original frame at ${escapeHtml(frame.time_label)}"><figcaption>Original</figcaption></figure>
        <figure><img loading="lazy" src="${escapeHtml(frame.map_url)}" alt="Raw saliency heatmap at ${escapeHtml(frame.time_label)}"><figcaption>Heatmap</figcaption></figure>
        <figure><img loading="lazy" src="${escapeHtml(frame.overlay_url)}" alt="Saliency overlay at ${escapeHtml(frame.time_label)}"><figcaption>Overlay</figcaption></figure>
      </div>
    </article>`).join('');
}

function syncVideoTime(source, target) {
  if (!syncPlayback || syncGuard || !Number.isFinite(source.currentTime) || target.readyState < 1) return;
  if (Math.abs(target.currentTime - source.currentTime) > 0.18) {
    syncGuard = true;
    target.currentTime = source.currentTime;
    window.setTimeout(() => { syncGuard = false; }, 60);
  }
}

const standardVideoElement = document.getElementById('standard-video');
const saliencyVideoElement = document.getElementById('saliency-video');
standardVideoElement.addEventListener('play', () => {
  if (!syncPlayback || syncGuard) return;
  syncGuard = true;
  saliencyVideoElement.currentTime = standardVideoElement.currentTime;
  saliencyVideoElement.play().catch(() => {});
  window.setTimeout(() => { syncGuard = false; }, 60);
});
saliencyVideoElement.addEventListener('play', () => {
  if (!syncPlayback || syncGuard) return;
  syncGuard = true;
  standardVideoElement.currentTime = saliencyVideoElement.currentTime;
  standardVideoElement.play().catch(() => {});
  window.setTimeout(() => { syncGuard = false; }, 60);
});
standardVideoElement.addEventListener('timeupdate', () => syncVideoTime(standardVideoElement, saliencyVideoElement));
saliencyVideoElement.addEventListener('timeupdate', () => syncVideoTime(saliencyVideoElement, standardVideoElement));
standardVideoElement.addEventListener('pause', () => {
  if (syncPlayback && !syncGuard && !standardVideoElement.ended) saliencyVideoElement.pause();
});
saliencyVideoElement.addEventListener('pause', () => {
  if (syncPlayback && !syncGuard && !saliencyVideoElement.ended) standardVideoElement.pause();
});
document.getElementById('sync-toggle').addEventListener('click', event => {
  syncPlayback = !syncPlayback;
  const button = event.currentTarget;
  button.textContent = `Sync playback: ${syncPlayback ? 'On' : 'Off'}`;
  button.setAttribute('aria-pressed', String(syncPlayback));
  button.classList.toggle('is-active', syncPlayback);
  if (!syncPlayback) {
    standardVideoElement.pause();
    saliencyVideoElement.pause();
  }
});

function renderResults(job) {
  const result = job.result;
  if (!result) return;
  const video = result.video;
  const metrics = result.metrics;
  const config = result.settings;
  resultsSection.classList.remove('hidden');
  document.getElementById('result-subtitle').textContent = `${job.filename} · ${video.width} × ${video.height} · ${video.fps} fps · ${humanDuration(video.duration_seconds)}`;
  setVideo('standard-video', video.standard_url);
  setVideo('saliency-video', video.saliency_url);
  setVideo('heatmap-video', video.heatmap_url);
  document.getElementById('download-standard').href = video.standard_url;
  document.getElementById('download-saliency').href = video.saliency_url;
  document.getElementById('download-heatmap').href = video.heatmap_url;
  document.getElementById('download-source').href = video.source_url;
  document.getElementById('standard-size').textContent = `${humanBytes(video.standard_size_bytes)} · same CRF ${config.crf}`;
  document.getElementById('saliency-size').textContent = `${humanBytes(video.saliency_size_bytes)} · same CRF ${config.crf}`;

  const reduction = Number(metrics.size_reduction_percent);
  const reductionLabel = `${reduction > 0 ? '−' : reduction < 0 ? '+' : ''}${Math.abs(reduction).toFixed(2)}%`;
  const sizeMetric = document.getElementById('metric-size-change');
  sizeMetric.textContent = reductionLabel;
  sizeMetric.style.color = reduction > 0 ? '#087e71' : reduction < 0 ? '#b05b2a' : '#182d35';
  document.getElementById('metric-size-caption').textContent = reduction > 0 ? 'Smaller than standard H.264' : reduction < 0 ? 'Larger than standard H.264' : 'Same size as standard H.264';
  document.getElementById('metric-psnr').textContent = `${Number(metrics.saliency_psnr_db).toFixed(2)} dB`;
  document.getElementById('metric-psnr-caption').textContent = `Standard: ${Number(metrics.standard_psnr_db).toFixed(2)} dB`;
  document.getElementById('metric-weighted-psnr').textContent = `${Number(metrics.saliency_weighted_psnr_db).toFixed(2)} dB`;
  document.getElementById('metric-frames').textContent = Number(video.frames_processed).toLocaleString();
  document.getElementById('metric-duration').textContent = `${humanDuration(video.duration_seconds)} · ${Number(metrics.frames_evaluated).toLocaleString()} frames evaluated`;
  document.getElementById('metric-note').textContent = `${metrics.sampling_note} Full-frame PSNR for the standard output is ${Number(metrics.standard_psnr_db).toFixed(2)} dB; its saliency-weighted PSNR is ${Number(metrics.standard_weighted_psnr_db).toFixed(2)} dB.`;
  document.getElementById('metric-method').textContent = result.method_label.toUpperCase();
  document.getElementById('settings-summary').textContent = `Run settings: ${result.method_label}; maximum blend ${Number(config.max_blend).toFixed(2)}; blur radius ${Number(config.blur_sigma).toFixed(2)}; gamma ${Number(config.gamma).toFixed(1)}; temporal smoothing ${Number(config.temporal_smoothing).toFixed(2)}; H.264 CRF ${config.crf}. Processed in ${humanDuration(result.processing_seconds)}.`;
  renderHeatmaps(result.heatmaps || []);
  resultsSection.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

async function pollJob(jobId) {
  try {
    const response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
    const job = await response.json();
    if (!response.ok) throw new Error(job.detail || 'Could not read job status.');
    setProgress(job);
    if (job.status === 'completed') {
      clearTimeout(activePollTimer);
      runButton.disabled = false;
      runButton.querySelector('span').textContent = 'Run comparison';
      renderResults(job);
      return;
    }
    if (job.status === 'failed') {
      clearTimeout(activePollTimer);
      runButton.disabled = false;
      runButton.querySelector('span').textContent = 'Try again';
      progressSection.scrollIntoView({ behavior: 'smooth', block: 'center' });
      return;
    }
    activePollTimer = setTimeout(() => pollJob(jobId), 1000);
  } catch (error) {
    clearTimeout(activePollTimer);
    runButton.disabled = false;
    showNotice(error.message || 'Unable to check processing status.', 'warning');
  }
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  hideNotice();
  const file = videoInput.files?.[0];
  if (!file) {
    showNotice('Choose a video file before starting the comparison.', 'warning');
    return;
  }
  runButton.disabled = true;
  runButton.querySelector('span').textContent = 'Uploading video…';
  resultsSection.classList.add('hidden');
  errorPanel.classList.add('hidden');
  progressSection.classList.remove('hidden');
  document.getElementById('progress-title').textContent = 'Uploading your video';
  document.getElementById('progress-message').textContent = 'Sending the video to the local processing backend.';
  document.getElementById('progress-number').textContent = '0%';
  document.getElementById('progress-fill').style.width = '0%';

  try {
    const body = new FormData(form);
    const response = await fetch('/api/jobs', { method: 'POST', body });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || 'Upload failed.');
    activeJobId = payload.job_id;
    runButton.querySelector('span').textContent = 'Processing…';
    pollJob(activeJobId);
  } catch (error) {
    runButton.disabled = false;
    runButton.querySelector('span').textContent = 'Try again';
    errorPanel.textContent = error.message || 'Could not start the processing job.';
    errorPanel.classList.remove('hidden');
    progressSection.classList.remove('hidden');
    document.getElementById('progress-title').textContent = 'Could not start this run';
  }
});

document.getElementById('new-run-button').addEventListener('click', () => {
  resultsSection.classList.add('hidden');
  progressSection.classList.add('hidden');
  videoInput.value = '';
  fileTitle.textContent = 'Drop a video here';
  fileSubtitle.innerHTML = 'or <span class="text-link">browse files</span>';
  fileLimit.textContent = 'MP4, MOV, MKV, WEBM or AVI';
  form.scrollIntoView({ behavior: 'smooth', block: 'center' });
});

loadConfig();
