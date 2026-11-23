const { app, BrowserWindow, ipcMain, dialog, globalShortcut, screen, shell, nativeImage } = require('electron');
const { spawn } = require('child_process');
const path = require('path');
const http = require('http');
const fs = require('fs');
const os = require('os');

app.commandLine.appendSwitch('enable-gpu-rasterization');
app.commandLine.appendSwitch('enable-zero-copy');

const gotTheLock = app.requestSingleInstanceLock();
if (!gotTheLock) {
  app.quit();
  process.exit(0);
}

const configDir = path.join(os.homedir(), '.luma-player');
const userStatePath = path.join(configDir, 'user-state.json');
const launchLogPath = path.join(configDir, 'launch.log');

function logLaunch(msg) {
  try {
    if (!fs.existsSync(configDir)) fs.mkdirSync(configDir, { recursive: true });
    fs.appendFileSync(launchLogPath, `[${new Date().toISOString()}] ${msg}\n`, 'utf-8');
  } catch {}
}

process.on('uncaughtException', (err) => {
  logLaunch(`UNCAUGHT: ${err?.stack || err}`);
});
process.on('unhandledRejection', (err) => {
  logLaunch(`UNHANDLED: ${err?.stack || err}`);
});
logLaunch(`Starting Luma Player (pid=${process.pid}, packaged=${app.isPackaged})`);

function loadUserState() {
  try {
    if (!fs.existsSync(configDir)) fs.mkdirSync(configDir, { recursive: true });
    if (fs.existsSync(userStatePath)) {
      return JSON.parse(fs.readFileSync(userStatePath, 'utf-8'));
    }
  } catch {}
  return {
    folders: [
      { path: 'H:\\Movies', type: 'movie' },
      { path: 'H:\\TV', type: 'tv' },
    ],
    progress: {},
    toneMapping: null,
    renderDevice: 'auto',
    upscaler: {
      engine: 'libplacebo',
      modelFolder: null,
      selectedModel: null,
      blendStrength: 100,
      rtxTrueHdr: false,
      downscaleIfOversize: true,
    },
  };
}

function saveUserState(state) {
  try {
    if (!fs.existsSync(configDir)) fs.mkdirSync(configDir, { recursive: true });
    fs.writeFileSync(userStatePath, JSON.stringify(state, null, 2), 'utf-8');
  } catch {}
}

let userState = loadUserState();
let mainWindow = null;
let overlayWindow = null;
let serverInstance = null;
let baseUrl = '';

const { scanMediaLibrary, probeSingleFile } = require('../dist-server/mediaScanner.cjs');
const {
  handleCoverExtract,
  killAllActiveStreams,
  getAvailableRenderDevices,
} = require('../dist-server/mediaEngine.cjs');
const {
  loadOnlineMetadataCache,
  fetchMovieMetadata,
  fetchTvShowBundle,
} = require('../dist-server/metadataFetcher.cjs');

// Load compiled native C++ addon (luma_native.node)
function loadNativeAddon() {
  const candidates = [
    path.join(__dirname, '..', 'native', 'build', 'luma_native.node').replace('app.asar', 'app.asar.unpacked'),
    path.join(__dirname, '..', 'native', 'build', 'luma_native.node'),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return require(c);
  }
  throw new Error('luma_native.node not found');
}

function resolveLibmpvDll() {
  const candidates = [];
  if (process.resourcesPath) {
    candidates.push(path.join(process.resourcesPath, 'libmpv', 'libmpv-2.dll'));
  }
  candidates.push(path.join(__dirname, '..', 'vendor', 'libmpv', 'libmpv-2.dll'));
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error('libmpv-2.dll not found');
}

const { installTensorRtRuntime } = require('./trtDownloader.cjs');
const trtUserDir = path.join(configDir, 'tensorrt');
if (fs.existsSync(trtUserDir) && !(process.env.PATH || '').includes(trtUserDir)) {
  process.env.PATH = `${trtUserDir};${process.env.PATH || ''}`;
}

function resolveRuntimeDir(subDir) {
  const candidates = [];
  if (subDir === 'tensorrt') {
    candidates.push(trtUserDir);
  }
  if (process.resourcesPath) {
    candidates.push(path.join(process.resourcesPath, subDir));
  }
  candidates.push(path.join(__dirname, '..', 'vendor', subDir));
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return '';
}

function readTrtManifest() {
  try {
    const p = path.join(trtUserDir, 'manifest.json');
    if (fs.existsSync(p)) return JSON.parse(fs.readFileSync(p, 'utf-8'));
  } catch {}
  return null;
}

// Guardrail #2: Key TensorRT engine cache by GPU + TRT version + NVIDIA driver version
// so driver or TRT updates never load stale serialized engines.
function getVersionKeyedTrtCacheDir() {
  const gpu = (nativeState.upscalerRuntime?.gpuName || 'gpu').replace(/[^a-zA-Z0-9]+/g, '_').replace(/^_+|_+$/g, '');
  const drv = (nativeState.upscalerRuntime?.driverVersion || 'drv').replace(/[^a-zA-Z0-9._-]+/g, '_');
  const manifest = readTrtManifest();
  const trtVer = (manifest?.trtVersion || '10').replace(/[^a-zA-Z0-9._-]+/g, '_');
  const cacheDir = path.join(trtUserDir, 'engine-cache', `${gpu}_trt${trtVer}_drv${drv}`);
  if (!fs.existsSync(cacheDir)) {
    try { fs.mkdirSync(cacheDir, { recursive: true }); } catch {}
  }
  return cacheDir;
}

// Explicit opt-in only: non-recursive, top-level listing of .engine and .onnx files.
// Never called on startup — only when user adds/selects a folder or clicks Refresh.
function listModelsInFolder(folderPath) {
  if (!folderPath || !fs.existsSync(folderPath)) return [];
  try {
    const entries = fs.readdirSync(folderPath, { withFileTypes: true });
    const files = entries
      .filter((d) => d.isFile())
      .map((d) => {
        const ext = path.extname(d.name).toLowerCase();
        if (ext !== '.engine' && ext !== '.onnx') return null;
        const fullPath = path.join(folderPath, d.name);
        let sizeBytes = 0;
        try { sizeBytes = fs.statSync(fullPath).size; } catch {}
        return {
          name: path.basename(d.name, ext),
          fileName: d.name,
          filePath: fullPath,
          format: ext === '.engine' ? 'engine' : 'onnx',
          sizeBytes,
        };
      })
      .filter(Boolean);

    const engineStems = new Set(
      files.filter((f) => f.format === 'engine').map((f) => f.name.toLowerCase()),
    );
    return files
      .map((f) => ({
        ...f,
        hasMatchingEngine: f.format === 'onnx' ? engineStems.has(f.name.toLowerCase()) : true,
      }))
      .sort((a, b) => a.fileName.localeCompare(b.fileName));
  } catch {
    return [];
  }
}

let native = null;
function getNativeAddon() {
  if (!native) {
    native = loadNativeAddon();
    logLaunch('Loaded luma_native.node successfully');
  }
  return native;
}
let nativeInitialized = false;
let emitTimer = null;
let progressSaveTimer = null;
let upscalerTelemetryTimer = null;
let activeCompileProc = null;
let trtexecResolvedPath = '';
let lastLoadedModelPath = null;
let pendingStartSeek = 0;

const defaultUpscalerSettings = {
  engine: 'libplacebo',
  modelFolder: null,
  selectedModel: null,
  refinerModel: null,
  blendStrength: 100,
  creativity: 0,
  dynamicClarity: 0,
  sharpen: 0,
  rtxTrueHdr: false,
  trueHdrChromaTrim: -14,
  hdrOutputMode: 'auto',
  downscaleIfOversize: false,
  autoBypass4k: true,
  maxInputHeight: 0,
  scaleFactor: 2,
};

const nativeState = {
  active: false,
  item: null,
  playlist: [],
  filePath: null,
  paused: false,
  timePos: 0,
  duration: 0,
  volume: 100,
  muted: false,
  speed: 1.0,
  subDelay: 0,
  subScale: 1.0,
  subText: '',
  overlaySubtitles: false,
  tracks: [],
  chapters: [],
  eofReached: false,
  buffering: false,
  telemetry: {
    videoCodec: '',
    audioCodec: '',
    hwdec: 'd3d11va',
    vo: 'gpu-next (libplacebo)',
    pixelFormat: 'p010',
    width: 0,
    height: 0,
    fps: 0,
    droppedFrames: 0,
    colorPrimaries: '',
    colorGamma: '',
    colorMatrix: '',
    sigPeak: 0,
    outWidth: 0,
    outHeight: 0,
    outPrimaries: '',
    outGamma: '',
    outSigPeak: 0,
    channels: 0,
  },
  toneMapping: userState.toneMapping || {
    preset: 'smart-auto',
    algorithm: 'bt.2446a',
    targetPeak: 230,
    computePeak: true,
    peakPercentile: 99.95,
    contrastRecovery: 0.2,
    contrastSmoothness: 3.5,
    gamutMapping: 'perceptual',
    visualizeCurve: false,
    brightness: 0,
    contrast: 0,
    gamma: 0,
    saturation: 0,
  },
  renderDevice: userState.renderDevice || 'auto',
  audioExclusive: Boolean(userState.audioExclusive),
  upscaler: { ...defaultUpscalerSettings, ...(userState.upscaler || {}) },
  upscalerModels: [],
  upscalerRuntime: {
    onnxDirectMlAvailable: false,
    tensorRtAvailable: false,
    trtexecAvailable: false,
    rtxVsrAvailable: false,
    hdrDisplayDetected: false,
    hdrDisplayMaxNits: 0,
    gpuName: '',
    vramTotalMb: 0,
  },
  upscalerTelemetry: {
    engine: (userState.upscaler && userState.upscaler.engine) || 'libplacebo',
    backend: 'libplacebo',
    modelName: '',
    scaleFactor: 1,
    precision: 'FP16',
    inferMs: 0,
    frameBudgetMs: 41.7,
    exceedsBudget: false,
    exceedsMaxShape: false,
    vramUsedMb: 0,
    vramTotalMb: 0,
    status: 'idle',
    statusDetail: '',
  },
};

function broadcastNativeState() {
  if (emitTimer) return;
  emitTimer = setTimeout(() => {
    emitTimer = null;
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.webContents.send('native:state-update', nativeState);
    }
    if (overlayWindow && !overlayWindow.isDestroyed()) {
      overlayWindow.webContents.send('native:state-update', nativeState);
    }
  }, 50);
}

function isSourceNativeHdr() {
  const g = (nativeState.telemetry.colorGamma || '').toLowerCase();
  const p = (nativeState.telemetry.colorPrimaries || '').toLowerCase();
  return Boolean(
    nativeState.item?.video?.isHdr ||
    g === 'pq' ||
    g === 'hlg' ||
    p === 'bt.2020' ||
    (nativeState.telemetry.sigPeak || 0) > 1.2,
  );
}

function shouldOutputHdr() {
  const mode = nativeState.upscaler?.hdrOutputMode || 'auto';
  if (mode === 'hdr-passthrough') return true;
  if (mode === 'sdr-tonemap') return false;
  return Boolean(nativeState.upscalerRuntime?.hdrDisplayDetected);
}

function applyNativeToneMapping(tm) {
  if (!nativeInitialized || !native) return;
  const algoMap = {
    'spline': 'spline',
    'bt.2446a': 'bt.2446a',
    'bt.2390': 'bt.2390',
    'st2094-40': 'st2094-40',
    'st2094-10': 'st2094-10',
    'hable': 'hable',
    'mobius': 'mobius',
    'reinhard': 'reinhard',
  };
  const outputHdr = shouldOutputHdr();
  const activeSdrToHdrToSdr = Boolean(
    nativeState.upscaler?.rtxTrueHdr &&
    nativeState.upscalerRuntime?.rtxVsrAvailable &&
    !isSourceNativeHdr() &&
    !outputHdr,
  );
  const chromaTrim = activeSdrToHdrToSdr ? Number(nativeState.upscaler?.trueHdrChromaTrim ?? -14) : 0;
  const effectiveSat = Math.max(-50, Math.min(50, (Number(tm.saturation) || 0) + chromaTrim));

  native.setProperty('target-colorspace-hint', outputHdr ? 'yes' : 'no');
  native.setProperty('tone-mapping', algoMap[tm.algorithm] || 'bt.2446a');
  native.setProperty('target-peak', String(tm.targetPeak || 230));
  native.setProperty('hdr-compute-peak', tm.computePeak ? 'yes' : 'no');
  native.setProperty('hdr-peak-percentile', String(tm.peakPercentile ?? 99.95));
  native.setProperty('hdr-contrast-recovery', String(tm.contrastRecovery ?? 0.2));
  native.setProperty('hdr-contrast-smoothness', String(tm.contrastSmoothness ?? 3.5));
  native.setProperty('gamut-mapping-mode', tm.gamutMapping || 'perceptual');
  native.setProperty('tone-mapping-visualize', tm.visualizeCurve ? 'yes' : 'no');
  native.setProperty('brightness', String(tm.brightness || 0));
  native.setProperty('contrast', String(tm.contrast || 0));
  native.setProperty('gamma', String(tm.gamma || 0));
  native.setProperty('saturation', String(effectiveSat));
}

function applyNativeAudioExclusive(enabled) {
  if (!nativeInitialized || !native) return;
  native.setProperty('audio-exclusive', enabled ? 'yes' : 'no');
  native.setProperty('audio-spdif', enabled ? 'ac3,eac3,truehd,dts-hd,dts' : '');
}

function writeFastNeuralShader(blendStrengthPct) {
  try {
    const shaderDir = path.join(configDir, 'shaders');
    if (!fs.existsSync(shaderDir)) fs.mkdirSync(shaderDir, { recursive: true });
    const shaderPath = path.join(shaderDir, 'luma_neural_fast.glsl');
    const strength = Math.max(0, Math.min(1, Number(blendStrengthPct ?? 100) / 100));
    // Zero-copy libplacebo GLSL adaptive edge-directed neural-style detail reconstruction (2-5 ms, 60fps safe)
    const glsl = [
      '//!HOOK MAIN',
      '//!BIND HOOKED',
      '//!DESC Luma Fast Neural Detail Reconstruction (Zero-Copy GLSL)',
      'vec4 hook() {',
      '  vec2 p = HOOKED_pos;',
      '  vec2 d = HOOKED_pt;',
      '  vec3 c  = HOOKED_tex(p).rgb;',
      '  vec3 n  = HOOKED_tex(p + vec2(0.0, -d.y)).rgb;',
      '  vec3 s  = HOOKED_tex(p + vec2(0.0,  d.y)).rgb;',
      '  vec3 w  = HOOKED_tex(p + vec2(-d.x, 0.0)).rgb;',
      '  vec3 e  = HOOKED_tex(p + vec2( d.x, 0.0)).rgb;',
      '  vec3 nw = HOOKED_tex(p + vec2(-d.x, -d.y)).rgb;',
      '  vec3 ne = HOOKED_tex(p + vec2( d.x, -d.y)).rgb;',
      '  vec3 sw = HOOKED_tex(p + vec2(-d.x,  d.y)).rgb;',
      '  vec3 se = HOOKED_tex(p + vec2( d.x,  d.y)).rgb;',
      '  vec3 mn = min(min(min(n, s), min(w, e)), c);',
      '  vec3 mx = max(max(max(n, s), max(w, e)), c);',
      '  vec3 mn2 = min(mn, min(min(nw, ne), min(sw, se)));',
      '  vec3 mx2 = max(mx, max(max(nw, ne), max(sw, se)));',
      '  mn = (mn + mn2) * 0.5;',
      '  mx = (mx + mx2) * 0.5;',
      '  vec3 amp = clamp(min(mn, 1.0 - mx) / max(mx, vec3(0.0001)), 0.0, 1.0);',
      '  amp = sqrt(amp);',
      `  float peak = mix(0.0, -0.22, ${strength.toFixed(4)});`,
      '  vec3 wgt = amp * peak;',
      '  vec3 outRgb = clamp((c + (n + s + w + e) * wgt) / (1.0 + 4.0 * wgt), 0.0, 1.0);',
      '  return vec4(outRgb, HOOKED_tex(p).a);',
      '}',
      '',
    ].join('\n');
    fs.writeFileSync(shaderPath, glsl, 'utf-8');
    return shaderPath;
  } catch {
    return null;
  }
}

function resolveMaxInputHeight(u) {
  if (typeof u.maxInputHeight === 'number') return u.maxInputHeight;
  return u.downscaleIfOversize ? 270 : 0;
}

function refreshUpscalerTelemetry() {
  if (!native || typeof native.upscalerGetTelemetry !== 'function') return;
  if (activeCompileProc) return;
  try {
    const srcW = nativeState.telemetry.width || nativeState.item?.video?.width || 0;
    const srcH = nativeState.telemetry.height || nativeState.item?.video?.height || 0;
    const t = native.upscalerGetTelemetry(
      srcW,
      srcH,
      nativeState.telemetry.fps || 23.976,
      resolveMaxInputHeight(nativeState.upscaler),
    );
    if (t) nativeState.upscalerTelemetry = t;
  } catch {}
}

function startUpscalerTelemetryLoop() {
  if (upscalerTelemetryTimer) return;
  upscalerTelemetryTimer = setInterval(() => {
    if (!nativeState.active) return;
    refreshUpscalerTelemetry();
    broadcastNativeState();
  }, 1000);
}

function stopUpscalerTelemetryLoop() {
  if (upscalerTelemetryTimer) {
    clearInterval(upscalerTelemetryTimer);
    upscalerTelemetryTimer = null;
  }
}

function syncSubtitleCompositeMode() {
  if (!nativeInitialized || !native) return;
  const isLocalAi = nativeState.upscaler?.engine === 'local-ai' && Boolean(nativeState.upscaler?.selectedModel);
  const activeSub = (nativeState.tracks || []).find((t) => t.type === 'sub' && t.selected);
  const codec = String(activeSub?.codec || '').toLowerCase();
  const isBitmapSub = codec.includes('pgs') || codec.includes('vobsub') || codec.includes('dvd_subtitle') || codec.includes('dvb_subtitle') || codec.includes('xsub');

  const useOverlaySubs = isLocalAi && !isBitmapSub;
  nativeState.overlaySubtitles = useOverlaySubs;
  native.setProperty('sub-visibility', useOverlaySubs ? 'no' : 'yes');
  // Keep bitmap subtitles in the bottom black-bar margin when Local AI is active so they stay outside the AI video rect
  native.setProperty('sub-use-margins', (isLocalAi && isBitmapSub) ? 'yes' : 'no');
}

function applyNativeUpscaler(forceReloadModel = false) {
  if (!nativeInitialized || !native) return;
  const u = nativeState.upscaler;
  const blendNorm = Math.max(0, Math.min(1, (u.blendStrength ?? 100) / 100));
  const creativityNorm = Math.max(0, Math.min(1, (u.creativity ?? 0) / 100));
  const dynamicNorm = Math.max(0, Math.min(1, (u.dynamicClarity ?? 0) / 100));
  const sharpenNorm = Math.max(0, Math.min(1, (u.sharpen ?? 0) / 100));
  const maxInH = resolveMaxInputHeight(u);

  try {
    native.upscalerSetEngine(u.engine, blendNorm, maxInH, creativityNorm, dynamicNorm, sharpenNorm);
  } catch {}

  const requestedScale = (u.scaleFactor === 4) ? 4 : 2;
  const srcW = nativeState.telemetry.width || nativeState.item?.video?.width || 0;
  const srcH = nativeState.telemetry.height || nativeState.item?.video?.height || 0;
  // Never double-process native HDR videos with RTX TrueHDR (SDR->HDR only!)
  const useTrueHdr = Boolean(u.rtxTrueHdr && nativeState.upscalerRuntime?.rtxVsrAvailable && !isSourceNativeHdr());
  const trueHdrVf = useTrueHdr ? 'd3d11vpp=nvidia-true-hdr=yes' : '';

  if (u.engine === 'rtx-vsr') {
    lastLoadedModelPath = null;
    native.setProperty('glsl-shaders', '');

    // NVIDIA RTX VSR hard driver limit: output cannot exceed 3840x2160 (4K).
    // Exceeding 4K (e.g. 4K source @ 2x = 8K, or 1080p @ 4x = 8K) produces a zeroed YUV buffer (solid green).
    const already4k = (srcW >= 3840 || srcH >= 2160);
    if (already4k) {
      native.setProperty('vf', trueHdrVf);
      nativeState.upscalerTelemetry = {
        ...nativeState.upscalerTelemetry,
        engine: 'rtx-vsr',
        backend: 'RTX VSR (Bypassed on 4K)',
        scaleFactor: 1,
        status: 'ready',
        statusDetail: 'Source is already 4K — RTX VSR bypassed to prevent >4K green-screen driver limit.',
      };
    } else {
      let effScale = requestedScale;
      if (srcW > 0 && srcH > 0) {
        const maxScaleW = Math.floor(3840 / srcW);
        const maxScaleH = Math.floor(2160 / srcH);
        effScale = Math.max(1, Math.min(requestedScale, maxScaleW, maxScaleH));
      }
      if (effScale <= 1) {
        native.setProperty('vf', trueHdrVf);
      } else {
        const vppOpts = [`scale=${effScale}`, 'scaling-mode=nvidia'];
        if (useTrueHdr) vppOpts.push('nvidia-true-hdr=yes');
        native.setProperty('vf', `d3d11vpp=${vppOpts.join(':')}`);
      }
    }
  } else if (u.engine === 'libplacebo-neural') {
    lastLoadedModelPath = null;
    native.setProperty('vf', trueHdrVf);
    const shaderPath = writeFastNeuralShader(u.blendStrength);
    native.setProperty('glsl-shaders', shaderPath || '');
  } else if (u.engine === 'local-ai') {
    // Live D3D11 SwapChain hook runs the ONNX model and blends directly on GPU;
    // RTX TrueHDR can still run upstream in d3d11vpp if enabled!
    native.setProperty('vf', trueHdrVf);
    native.setProperty('glsl-shaders', '');

    // Auto-bypass Local AI on native 4K sources (>= 3840x2160) so 4K DoVi/HDR10 movies stay pure libplacebo!
    const bypass4k = (u.autoBypass4k !== false) && (srcW >= 3840 || srcH >= 2160);
    if (bypass4k) {
      lastLoadedModelPath = null;
      try { native.upscalerUnloadModel(); } catch {}
      nativeState.upscalerTelemetry = {
        ...nativeState.upscalerTelemetry,
        engine: 'local-ai',
        backend: 'Bypassed (Native 4K)',
        scaleFactor: 1,
        inferMs: 0,
        status: 'ready',
        statusDetail: 'Source is already 4K — Local AI auto-bypassed to keep native 4K pure libplacebo.',
      };
    } else if (u.selectedModel && fs.existsSync(u.selectedModel)) {
      if (forceReloadModel || lastLoadedModelPath !== u.selectedModel) {
        try {
          const tel = native.upscalerLoadModel(
            u.selectedModel,
            srcW,
            srcH,
            nativeState.telemetry.fps || 23.976,
            maxInH,
            nativeState.upscalerRuntime?.tensorRtAvailable ? getVersionKeyedTrtCacheDir() : '',
          );
          lastLoadedModelPath = u.selectedModel;
          if (tel) nativeState.upscalerTelemetry = tel;
        } catch (err) {
          lastLoadedModelPath = null;
          nativeState.upscalerTelemetry = {
            ...nativeState.upscalerTelemetry,
            status: 'error',
            statusDetail: err?.message || 'Failed to load model',
          };
        }
      }
      // Stage 2 Modular 1x Creative Refiner sidecar (runs on top of ANY base ONNX model when creativity > 0)
      if (u.refinerModel && fs.existsSync(u.refinerModel) && typeof native.upscalerLoadRefiner === 'function') {
        try {
          native.upscalerLoadRefiner(
            u.refinerModel,
            nativeState.upscalerRuntime?.tensorRtAvailable ? getVersionKeyedTrtCacheDir() : '',
          );
        } catch {}
      } else if (typeof native.upscalerUnloadRefiner === 'function') {
        try { native.upscalerUnloadRefiner(); } catch {}
      }
    } else {
      lastLoadedModelPath = null;
      try { native.upscalerUnloadModel(); } catch {}
      if (typeof native.upscalerUnloadRefiner === 'function') {
        try { native.upscalerUnloadRefiner(); } catch {}
      }
    }
  } else {
    lastLoadedModelPath = null;
    native.setProperty('vf', trueHdrVf);
    native.setProperty('glsl-shaders', '');
    try { native.upscalerUnloadModel(); } catch {}
  }

  applyNativeToneMapping(nativeState.toneMapping);
  syncSubtitleCompositeMode();
  const is4kBypass = (srcW >= 3840 || srcH >= 2160) && (
    u.engine === 'rtx-vsr' || (u.engine === 'local-ai' && u.autoBypass4k !== false)
  );
  if (!is4kBypass) {
    refreshUpscalerTelemetry();
  }
}

function resolveHwdecForDevice(device) {
  if (device === 'cpu') return 'no';
  if (device === 'nvenc') return 'nvdec';
  return 'd3d11va';
}

function ensureNativeInitialized() {
  if (nativeInitialized || !mainWindow || mainWindow.isDestroyed()) return;
  const addon = getNativeAddon();
  const dllPath = resolveLibmpvDll();
  const hwndBuf = mainWindow.getNativeWindowHandle();

  addon.init(dllPath, hwndBuf, (ev) => {
    if (!ev) return;
    if (ev.type === 'file-loaded') {
      nativeState.eofReached = false;
      nativeState.buffering = false;
      nativeState.paused = false;
      if (native) {
        native.setProperty('pause', 'no');
      }
      if (pendingStartSeek > 3) {
        const target = pendingStartSeek;
        pendingStartSeek = 0;
        native.command(['seek', String(target), 'absolute']);
      } else {
        pendingStartSeek = 0;
      }
      applyNativeUpscaler();
      broadcastNativeState();
    } else if (ev.type === 'eof' && ev.value === 'eof') {
      nativeState.eofReached = true;
      const idx = nativeState.playlist.findIndex((p) => p.filePath === nativeState.filePath);
      if (idx >= 0 && idx + 1 < nativeState.playlist.length) {
        const nextEntry = nativeState.playlist[idx + 1];
        startNativePlayback({
          filePath: nextEntry.filePath,
          startTimeSec: 0,
          playlist: nativeState.playlist,
          item: nextEntry.item || null,
        }).catch(() => {});
      }
      broadcastNativeState();
    } else if (ev.type === 'prop') {
      const val = ev.value;
      switch (ev.name) {
        case 'pause': nativeState.paused = val === 'yes' || val === 'true'; break;
        case 'time-pos':
          if (val != null) {
            nativeState.timePos = Number(val) || 0;
            if (nativeState.buffering && nativeState.timePos > 0) nativeState.buffering = false;
          }
          break;
        case 'duration': if (val != null) nativeState.duration = Number(val) || 0; break;
        case 'volume': if (val != null) nativeState.volume = Math.round(Number(val) || 0); break;
        case 'mute': nativeState.muted = val === 'yes' || val === 'true'; break;
        case 'speed': if (val != null) nativeState.speed = Math.round((Number(val) || 1) * 100) / 100; break;
        case 'sub-delay': if (val != null) nativeState.subDelay = Math.round((Number(val) || 0) * 1000) / 1000; break;
        case 'sub-scale': if (val != null) nativeState.subScale = Math.round((Number(val) || 1) * 100) / 100; break;
        case 'sub-text': nativeState.subText = String(val || ''); break;
        case 'paused-for-cache': nativeState.buffering = val === 'yes' || val === 'true'; break;
        case 'video-codec': nativeState.telemetry.videoCodec = String(val || ''); break;
        case 'audio-codec-name': nativeState.telemetry.audioCodec = String(val || ''); break;
        case 'hwdec-current': nativeState.telemetry.hwdec = (!val || val === 'no') ? 'software' : String(val); break;
        case 'current-vo': nativeState.telemetry.vo = String(val || 'gpu-next'); break;
        case 'video-params/w': nativeState.telemetry.width = Number(val || 0); break;
        case 'video-params/h': nativeState.telemetry.height = Number(val || 0); break;
        case 'video-params/pixelformat': nativeState.telemetry.pixelFormat = String(val || ''); break;
        case 'video-params/primaries': nativeState.telemetry.colorPrimaries = String(val || ''); break;
        case 'video-params/gamma': nativeState.telemetry.colorGamma = String(val || ''); break;
        case 'video-params/colormatrix': nativeState.telemetry.colorMatrix = String(val || ''); break;
        case 'video-params/sig-peak': nativeState.telemetry.sigPeak = Math.round((Number(val) || 0) * 100) / 100; break;
        case 'video-out-params/w': nativeState.telemetry.outWidth = Number(val || 0); break;
        case 'video-out-params/h': nativeState.telemetry.outHeight = Number(val || 0); break;
        case 'video-out-params/primaries': nativeState.telemetry.outPrimaries = String(val || ''); break;
        case 'video-out-params/gamma': nativeState.telemetry.outGamma = String(val || ''); break;
        case 'video-out-params/sig-peak': nativeState.telemetry.outSigPeak = Math.round((Number(val) || 0) * 100) / 100; break;
        case 'estimated-vf-fps': nativeState.telemetry.fps = Math.round((Number(val) || 0) * 100) / 100; break;
        case 'frame-drop-count': nativeState.telemetry.droppedFrames = Number(val || 0); break;
        case 'audio-params/channel-count': nativeState.telemetry.channels = Number(val || 0); break;
        case 'aid': {
          const aidNum = val === 'no' || !val ? -1 : Number(val);
          nativeState.tracks = nativeState.tracks.map((t) =>
            t.type === 'audio' ? { ...t, selected: t.id === aidNum } : t,
          );
          break;
        }
        case 'sid': {
          const sidNum = val === 'no' || !val ? -1 : Number(val);
          nativeState.tracks = nativeState.tracks.map((t) =>
            t.type === 'sub' ? { ...t, selected: t.id === sidNum } : t,
          );
          if (sidNum === -1) nativeState.subText = '';
          syncSubtitleCompositeMode();
          break;
        }
        case 'track-list':
          try { if (val) nativeState.tracks = JSON.parse(val); } catch {}
          syncSubtitleCompositeMode();
          break;
        case 'chapter-list':
          try { if (val) nativeState.chapters = JSON.parse(val); } catch {}
          break;
      }

      if (nativeState.active && nativeState.filePath && nativeState.duration > 30 && !progressSaveTimer) {
        progressSaveTimer = setTimeout(() => {
          progressSaveTimer = null;
          if (nativeState.filePath && nativeState.duration > 30) {
            const ratio = nativeState.timePos / nativeState.duration;
            userState.progress[nativeState.filePath] = {
              position: ratio > 0.96 ? 0 : Math.floor(nativeState.timePos),
              duration: Math.floor(nativeState.duration),
              updatedAt: Date.now(),
              completed: ratio > 0.96,
            };
            saveUserState(userState);
          }
        }, 3000);
      }

      broadcastNativeState();
    }
  });

  nativeInitialized = true;

  // Probe ONNX DirectML + optional TensorRT/CUDA runtimes (never scans drives)
  try {
    const rt = native.upscalerProbe(
      resolveRuntimeDir('onnxruntime'),
      resolveRuntimeDir('tensorrt'),
    );
    if (rt) {
      trtexecResolvedPath = rt.trtexecPath || '';
      const manifest = readTrtManifest();
      nativeState.upscalerRuntime = {
        onnxDirectMlAvailable: Boolean(rt.onnxDirectMlAvailable),
        tensorRtAvailable: Boolean(rt.tensorRtAvailable),
        trtexecAvailable: Boolean(rt.trtexecAvailable),
        rtxVsrAvailable: Boolean(rt.rtxVsrAvailable),
        hdrDisplayDetected: Boolean(rt.hdrDisplayDetected),
        hdrDisplayMaxNits: Math.round(Number(rt.hdrDisplayMaxNits || 0)),
        gpuName: String(rt.gpuName || ''),
        driverVersion: String(rt.driverVersion || ''),
        trtVersion: manifest?.trtVersion || '',
        trtDownloadProgress: null,
        vramTotalMb: Number(rt.vramTotalMb || 0),
      };
    }
  } catch (err) {
    logLaunch(`Upscaler runtime probe failed: ${err?.message || err}`);
  }

  native.setProperty('hwdec', resolveHwdecForDevice(userState.renderDevice));
  applyNativeToneMapping(nativeState.toneMapping);
  applyNativeAudioExclusive(nativeState.audioExclusive);
  applyNativeUpscaler();
}

function syncNativeBounds() {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  if (nativeInitialized && nativeState.active && native) {
    native.setBounds(0, 0, 0, 0);
    if (overlayWindow && !overlayWindow.isDestroyed()) {
      const cb = mainWindow.getContentBounds();
      if (cb.width > 0 && cb.height > 0) {
        // Use Electron's setBounds so Chromium/Blink updates its viewport & DPI scale
        // across mixed-DPI monitors (raw Win32 SetWindowPos alone leaves Blink stale).
        overlayWindow.setBounds(cb);
        overlayWindow.setContentSize(cb.width, cb.height);
      }
    }
  }
}

function createOverlayWindow() {
  if (overlayWindow && !overlayWindow.isDestroyed()) return overlayWindow;
  const bounds = mainWindow.getContentBounds();
  overlayWindow = new BrowserWindow({
    x: bounds.x,
    y: bounds.y,
    width: bounds.width,
    height: bounds.height,
    parent: mainWindow,
    transparent: true,
    frame: false,
    hasShadow: false,
    // Must be resizable so Chromium doesn't clamp WM_GETMINMAXINFO to the initial size
    // (which left the HUD stuck at its windowed size in fullscreen). thickFrame:false
    // removes the WS_THICKFRAME edges so the overlay itself can't be resized by the user.
    resizable: true,
    thickFrame: false,
    useContentSize: true,
    enableLargerThanScreen: true,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    movable: false,
    skipTaskbar: true,
    show: false,
    backgroundColor: '#00000000',
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
      additionalArguments: ['--luma-overlay'],
    },
  });
  overlayWindow.loadURL(`${baseUrl}/?overlay=1`);
  overlayWindow.on('closed', () => { overlayWindow = null; });
  return overlayWindow;
}

async function startNativePlayback({ filePath, startTimeSec = 0, playlist = [], item = null }) {
  if (!mainWindow || mainWindow.isDestroyed() || !filePath || !fs.existsSync(filePath)) {
    return { success: false, error: 'File not found' };
  }
  ensureNativeInitialized();

  const resolvedItem = item || (await probeSingleFile(filePath, 'other'));
  nativeState.active = true;
  nativeState.item = resolvedItem;
  nativeState.filePath = filePath;
  nativeState.playlist = Array.isArray(playlist) && playlist.length > 0 ? playlist : [{ filePath, title: resolvedItem.title, item: resolvedItem }];
  nativeState.timePos = startTimeSec;
  nativeState.duration = resolvedItem.durationSec || 0;
  nativeState.paused = false;
  nativeState.buffering = true;
  nativeState.subText = '';
  pendingStartSeek = startTimeSec;

  native.setVisible(true);
  const overlay = createOverlayWindow();
  syncNativeBounds();

  // Apply tone mapping & upscaler before loadfile so libmpv initializes cleanly
  // without stalling mid-demux, and explicitly ensure pause=no.
  applyNativeToneMapping(nativeState.toneMapping);
  applyNativeUpscaler();
  native.setProperty('pause', 'no');
  native.command(['loadfile', filePath, 'replace']);
  startUpscalerTelemetryLoop();

  overlay.show();
  overlay.focus();
  broadcastNativeState();
  return { success: true };
}

function stopNativePlayback() {
  stopUpscalerTelemetryLoop();
  if (nativeState.filePath && nativeState.duration > 30) {
    const ratio = nativeState.timePos / nativeState.duration;
    userState.progress[nativeState.filePath] = {
      position: ratio > 0.96 ? 0 : Math.floor(nativeState.timePos),
      duration: Math.floor(nativeState.duration),
      updatedAt: Date.now(),
      completed: ratio > 0.96,
    };
    saveUserState(userState);
  }
  nativeState.active = false;
  nativeState.buffering = false;
  nativeState.subText = '';
  if (nativeInitialized) {
    native.command(['stop']);
    native.setVisible(false);
  }
  if (overlayWindow && !overlayWindow.isDestroyed()) {
    overlayWindow.hide();
  }
  if (mainWindow && !mainWindow.isDestroyed()) {
    if (mainWindow.isFullScreen()) mainWindow.setFullScreen(false);
    mainWindow.focus();
  }
  broadcastNativeState();
  return { success: true };
}

function startEmbeddedServer(port = 3488) {
  return new Promise((resolve) => {
    const express = require('express');
    const serverApp = express();
    serverApp.use(express.json({ limit: '10mb' }));

    serverApp.get('/api/library', async (req, res) => {
      try {
        const force = req.query.refresh === '1';
        if (force) {
          const coversDir = path.join(configDir, 'covers');
          try { if (fs.existsSync(coversDir)) fs.rmSync(coversDir, { recursive: true, force: true }); } catch {}
        }
        const [items, devices] = await Promise.all([
          scanMediaLibrary(userState.folders, force),
          getAvailableRenderDevices(),
        ]);
        res.json({
          success: true,
          items,
          folders: userState.folders,
          progress: userState.progress,
          toneMapping: userState.toneMapping,
          renderDevice: userState.renderDevice || 'auto',
          devices,
          onlineMetadata: loadOnlineMetadataCache(),
        });
      } catch (err) {
        res.status(500).json({ success: false, error: err.message, items: [] });
      }
    });

    serverApp.post('/api/refresh-item', async (req, res) => {
      try {
        const { filePath, folderType } = req.body || {};
        if (!filePath || !fs.existsSync(filePath)) return res.status(404).json({ success: false, error: 'File not found' });
        const item = await probeSingleFile(filePath, folderType || 'movie');
        res.json({ success: true, item });
      } catch (err) {
        res.status(500).json({ success: false, error: err.message });
      }
    });

    serverApp.post('/api/metadata/fetch-movie', async (req, res) => {
      try {
        const { title, year, force } = req.body || {};
        if (!title) return res.status(400).json({ success: false, error: 'Missing title' });
        const metadata = await fetchMovieMetadata(String(title), year ? Number(year) : undefined, Boolean(force));
        res.json({ success: true, metadata, onlineMetadata: loadOnlineMetadataCache() });
      } catch (err) {
        res.status(500).json({ success: false, error: err.message });
      }
    });

    serverApp.post('/api/metadata/fetch-tv', async (req, res) => {
      try {
        const { showTitle, force } = req.body || {};
        if (!showTitle) return res.status(400).json({ success: false, error: 'Missing showTitle' });
        const metadata = await fetchTvShowBundle(String(showTitle), Boolean(force));
        res.json({ success: true, metadata, onlineMetadata: loadOnlineMetadataCache() });
      } catch (err) {
        res.status(500).json({ success: false, error: err.message });
      }
    });

    serverApp.post('/api/folders/add', async (req, res) => {
      try {
        const { folderPath, type } = req.body || {};
        if (!folderPath || !fs.existsSync(folderPath)) return res.status(400).json({ success: false, error: 'Folder does not exist' });
        const exists = userState.folders.some((f) => f.path.toLowerCase() === folderPath.toLowerCase());
        if (!exists) {
          userState.folders.push({ path: folderPath, type: type === 'tv' ? 'tv' : type === 'movie' ? 'movie' : 'other' });
          saveUserState(userState);
        }
        const items = await scanMediaLibrary(userState.folders, false);
        res.json({ success: true, folders: userState.folders, items });
      } catch (err) {
        res.status(500).json({ success: false, error: err.message });
      }
    });

    serverApp.post('/api/folders/remove', async (req, res) => {
      try {
        const { folderPath } = req.body || {};
        userState.folders = userState.folders.filter((f) => f.path.toLowerCase() !== String(folderPath || '').toLowerCase());
        saveUserState(userState);
        const items = await scanMediaLibrary(userState.folders, false);
        res.json({ success: true, folders: userState.folders, items });
      } catch (err) {
        res.status(500).json({ success: false, error: err.message });
      }
    });

    serverApp.get('/api/progress', (_req, res) => {
      res.json({ success: true, progress: userState.progress });
    });

    serverApp.post('/api/tone-mapping', (req, res) => {
      userState.toneMapping = req.body || null;
      if (req.body) nativeState.toneMapping = { ...nativeState.toneMapping, ...req.body };
      applyNativeToneMapping(nativeState.toneMapping);
      saveUserState(userState);
      broadcastNativeState();
      res.json({ success: true, toneMapping: nativeState.toneMapping });
    });

    serverApp.get('/api/render-devices', async (_req, res) => {
      try {
        const devices = await getAvailableRenderDevices();
        res.json({ success: true, renderDevice: userState.renderDevice || 'auto', devices });
      } catch (err) {
        res.status(500).json({ success: false, error: err.message });
      }
    });

    serverApp.post('/api/render-device', (req, res) => {
      const { device } = req.body || {};
      userState.renderDevice = String(device || 'auto');
      nativeState.renderDevice = userState.renderDevice;
      if (nativeInitialized && native) {
        native.setProperty('hwdec', resolveHwdecForDevice(userState.renderDevice));
      }
      saveUserState(userState);
      broadcastNativeState();
      res.json({ success: true, renderDevice: userState.renderDevice });
    });

    serverApp.post('/api/probe', async (req, res) => {
      try {
        const { filePath } = req.body || {};
        if (!filePath || !fs.existsSync(filePath)) return res.status(404).json({ success: false, error: 'File not found' });
        const item = await probeSingleFile(filePath, 'other');
        res.json({ success: true, item });
      } catch (err) {
        res.status(500).json({ success: false, error: err.message });
      }
    });

    serverApp.get('/api/cover', (req, res) => {
      handleCoverExtract(req, res).catch(() => {
        if (!res.headersSent) res.status(404).send('No cover');
      });
    });

    const distPath = path.join(__dirname, '..', 'dist');
    const MIME = {
      '.html': 'text/html; charset=UTF-8',
      '.js': 'application/javascript; charset=UTF-8',
      '.css': 'text/css; charset=UTF-8',
      '.json': 'application/json; charset=UTF-8',
      '.png': 'image/png',
      '.jpg': 'image/jpeg',
      '.svg': 'image/svg+xml',
      '.ico': 'image/x-icon',
      '.woff2': 'font/woff2',
    };

    serverApp.use((req, res) => {
      let reqPath = req.path === '/' ? '/index.html' : req.path;
      const target = path.join(distPath, reqPath);
      if (fs.existsSync(target) && fs.statSync(target).isFile()) {
        res.setHeader('Content-Type', MIME[path.extname(target).toLowerCase()] || 'application/octet-stream');
        return res.end(fs.readFileSync(target));
      }
      const indexFile = path.join(distPath, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.setHeader('Content-Type', 'text/html; charset=UTF-8');
        return res.end(fs.readFileSync(indexFile));
      }
      res.status(404).send('Not Found');
    });

    const tryListen = (p) => {
      const server = http.createServer(serverApp);
      server.listen(p, '127.0.0.1', () => {
        const addr = server.address();
        const actualPort = addr && typeof addr === 'object' ? addr.port : p;
        serverInstance = server;
        resolve(`http://127.0.0.1:${actualPort}`);
      });
      server.on('error', () => {
        if (p !== 0) tryListen(0);
        else resolve('http://127.0.0.1:3488');
      });
    };
    tryListen(port);
  });
}

async function createMainWindow() {
  const distHtml = path.join(__dirname, '..', 'dist', 'index.html');
  const isDev = process.env.NODE_ENV === 'development' && !fs.existsSync(distHtml);
  baseUrl = isDev ? 'http://localhost:5174' : await startEmbeddedServer(3488);

  const iconPath = path.join(__dirname, '..', 'build', 'icon.ico');
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 860,
    minWidth: 960,
    minHeight: 600,
    frame: false,
    autoHideMenuBar: true,
    backgroundColor: '#0A0A0A',
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    show: false,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.once('ready-to-show', () => {
    mainWindow.show();
    mainWindow.focus();
    createOverlayWindow();

    const videoArg = process.argv.find((arg) => /\.(mkv|mp4|avi|mov|m4v|ts|webm)$/i.test(arg) && fs.existsSync(arg));
    if (videoArg) {
      const saved = userState.progress[videoArg]?.position || 0;
      startNativePlayback({ filePath: videoArg, startTimeSec: saved }).catch(() => {});
    }
  });

  const syncEvents = ['move', 'moved', 'resize', 'resized', 'maximize', 'unmaximize', 'restore', 'enter-full-screen', 'leave-full-screen'];
  for (const ev of syncEvents) {
    mainWindow.on(ev, () => {
      syncNativeBounds();
      // Fullscreen/maximize transitions finish asynchronously; re-sync until settled
      setTimeout(syncNativeBounds, 50);
      setTimeout(syncNativeBounds, 200);
      setTimeout(syncNativeBounds, 500);
    });
  }
  screen.on('display-metrics-changed', () => {
    syncNativeBounds();
    setTimeout(syncNativeBounds, 200);
  });
  screen.on('display-added', () => setTimeout(syncNativeBounds, 200));
  screen.on('display-removed', () => setTimeout(syncNativeBounds, 200));

  mainWindow.on('minimize', () => {
    if (overlayWindow && !overlayWindow.isDestroyed()) overlayWindow.hide();
  });
  mainWindow.on('restore', () => {
    if (nativeState.active && overlayWindow && !overlayWindow.isDestroyed()) {
      syncNativeBounds();
      overlayWindow.show();
    }
  });

  mainWindow.on('enter-full-screen', () => {
    mainWindow?.webContents.send('window:fullscreen-changed', true);
    overlayWindow?.webContents.send('window:fullscreen-changed', true);
  });
  mainWindow.on('leave-full-screen', () => {
    mainWindow?.webContents.send('window:fullscreen-changed', false);
    overlayWindow?.webContents.send('window:fullscreen-changed', false);
  });

  mainWindow.on('closed', () => {
    if (nativeInitialized) {
      native.destroy();
      nativeInitialized = false;
    }
    killAllActiveStreams();
    mainWindow = null;
  });

  mainWindow.loadURL(baseUrl);
}

// IPC Handlers
ipcMain.handle('window:minimize', () => mainWindow?.minimize());
ipcMain.handle('window:toggle-maximize', () => {
  if (!mainWindow) return;
  if (mainWindow.isFullScreen()) mainWindow.setFullScreen(false);
  else if (mainWindow.isMaximized()) mainWindow.unmaximize();
  else mainWindow.maximize();
  setTimeout(syncNativeBounds, 50);
});
ipcMain.handle('window:toggle-fullscreen', () => {
  if (!mainWindow) return false;
  const next = !mainWindow.isFullScreen();
  mainWindow.setFullScreen(next);
  for (const ms of [80, 250, 600]) setTimeout(syncNativeBounds, ms);
  return next;
});
ipcMain.handle('window:get-fullscreen', () => (mainWindow ? mainWindow.isFullScreen() : false));

ipcMain.on('window:drag-start', () => {
  if (!mainWindow || mainWindow.isDestroyed() || mainWindow.isFullScreen()) return;
  if (nativeInitialized && native) {
    // Hand off directly to native Windows DWM caption drag (handles mixed-DPI monitors & Aero Snap natively)
    native.beginWindowDrag();
  }
});
ipcMain.on('window:drag-move', () => {});
ipcMain.on('window:drag-end', () => {
  syncNativeBounds();
});
ipcMain.handle('window:close', () => {
  stopNativePlayback();
  if (nativeInitialized) {
    native.destroy();
    nativeInitialized = false;
  }
  mainWindow?.close();
});

ipcMain.handle('native:play', (_evt, payload) => startNativePlayback(payload || {}));
ipcMain.handle('native:stop', () => stopNativePlayback());
ipcMain.handle('native:command', (_evt, command) => {
  if (nativeInitialized && Array.isArray(command) && command.length > 0) {
    // Defense-in-depth: mpv_command does not accept JSON-IPC 'set_property',
    // so route ['set_property', name, val] directly to mpv_set_property_string.
    if (String(command[0]) === 'set_property' && command.length >= 3) {
      native.setProperty(String(command[1]), String(command[2]));
    } else {
      native.command(command.map((x) => String(x)));
    }
  }
  return { success: true };
});
ipcMain.handle('native:set-property', (_evt, name, value) => {
  if (nativeInitialized && native && name) {
    const valStr = typeof value === 'boolean' ? (value ? 'yes' : 'no') : String(value);
    native.setProperty(String(name), valStr);
  }
  return { success: true };
});
ipcMain.handle('native:upscaler', (_evt, patch) => {
  nativeState.upscaler = { ...nativeState.upscaler, ...(patch || {}) };
  userState.upscaler = nativeState.upscaler;
  saveUserState(userState);
  applyNativeUpscaler();
  // If paused, nudge a 1-frame redraw so live slider changes appear immediately
  if (nativeInitialized && native && nativeState.active && nativeState.paused) {
    const curPos = Number(native.getProperty('sub-pos') || '100');
    const nudged = curPos >= 100 ? 99 : curPos + 1;
    native.setProperty('sub-pos', String(nudged));
    setTimeout(() => {
      if (nativeInitialized && native) native.setProperty('sub-pos', String(curPos));
    }, 40);
  }
  broadcastNativeState();
  return nativeState.upscaler;
});
ipcMain.handle('dialog:select-model-folder', async () => {
  const parent = (nativeState.active && overlayWindow) ? overlayWindow : mainWindow;
  const result = await dialog.showOpenDialog(parent, {
    title: 'Select Local AI Model Folder (.engine / .onnx)',
    defaultPath: nativeState.upscaler.modelFolder || undefined,
    properties: ['openDirectory'],
  });
  if (result.canceled || !result.filePaths[0]) {
    return { folder: nativeState.upscaler.modelFolder, models: nativeState.upscalerModels };
  }
  const folder = result.filePaths[0];
  nativeState.upscaler.modelFolder = folder;
  const models = listModelsInFolder(folder);
  nativeState.upscalerModels = models;
  if (nativeState.upscaler.selectedModel && !models.some((m) => m.filePath === nativeState.upscaler.selectedModel)) {
    nativeState.upscaler.selectedModel = models[0]?.filePath || null;
  } else if (!nativeState.upscaler.selectedModel && models.length > 0) {
    nativeState.upscaler.selectedModel = models[0].filePath;
  }
  userState.upscaler = nativeState.upscaler;
  saveUserState(userState);
  if (nativeState.upscaler.engine === 'local-ai') {
    applyNativeUpscaler();
  }
  broadcastNativeState();
  return { folder, models };
});
ipcMain.handle('native:refresh-models', () => {
  const folder = nativeState.upscaler.modelFolder;
  const models = folder ? listModelsInFolder(folder) : [];
  nativeState.upscalerModels = models;
  if (nativeState.upscaler.selectedModel && !models.some((m) => m.filePath === nativeState.upscaler.selectedModel)) {
    nativeState.upscaler.selectedModel = models[0]?.filePath || null;
    userState.upscaler = nativeState.upscaler;
    saveUserState(userState);
  }
  broadcastNativeState();
  return { folder, models };
});
ipcMain.handle('native:open-model-folder', async () => {
  if (nativeState.upscaler.modelFolder && fs.existsSync(nativeState.upscaler.modelFolder)) {
    await shell.openPath(nativeState.upscaler.modelFolder);
  }
});
let trtInstalling = false;
ipcMain.handle('native:install-trt', async () => {
  if (trtInstalling) return { success: false, error: 'TensorRT download already in progress' };
  trtInstalling = true;
  try {
    const res = await installTensorRtRuntime(trtUserDir, (prog) => {
      nativeState.upscalerRuntime = {
        ...nativeState.upscalerRuntime,
        trtDownloadProgress: prog,
      };
      broadcastNativeState();
    });
    if (res.success && nativeInitialized && native) {
      if (!(process.env.PATH || '').includes(trtUserDir)) {
        process.env.PATH = `${trtUserDir};${process.env.PATH || ''}`;
      }
      // Hot-probe ~/.luma-player/tensorrt/ immediately — no app restart needed!
      const rt = native.upscalerProbe(resolveRuntimeDir('onnxruntime'), trtUserDir);
      const manifest = readTrtManifest();
      nativeState.upscalerRuntime = {
        ...nativeState.upscalerRuntime,
        onnxDirectMlAvailable: Boolean(rt?.onnxDirectMlAvailable),
        tensorRtAvailable: Boolean(rt?.tensorRtAvailable),
        trtVersion: manifest?.trtVersion || '',
        trtDownloadProgress: null,
      };
      if (nativeState.upscaler.engine === 'local-ai' && nativeState.upscaler.selectedModel) {
        applyNativeUpscaler(true);
      }
      broadcastNativeState();
    }
    return { success: true };
  } catch (err) {
    nativeState.upscalerRuntime = {
      ...nativeState.upscalerRuntime,
      trtDownloadProgress: null,
    };
    broadcastNativeState();
    return { success: false, error: err?.message || 'TensorRT download failed' };
  } finally {
    trtInstalling = false;
  }
});
ipcMain.handle('native:clear-trt-cache', () => {
  try {
    const cacheRoot = path.join(trtUserDir, 'engine-cache');
    if (fs.existsSync(cacheRoot)) fs.rmSync(cacheRoot, { recursive: true, force: true });
    return { success: true };
  } catch {
    return { success: false };
  }
});
ipcMain.handle('native:screenshot', async () => {
  if (!nativeInitialized || !native || !nativeState.active) {
    return { success: false, error: 'No active playback' };
  }
  try {
    const shotsDir = path.join(app.getPath('pictures'), 'Luma Screenshots');
    if (!fs.existsSync(shotsDir)) fs.mkdirSync(shotsDir, { recursive: true });

    const rawTitle = nativeState.item?.title || path.basename(nativeState.filePath || 'frame', path.extname(nativeState.filePath || ''));
    const safeTitle = String(rawTitle).replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 40) || 'Luma';
    const u = nativeState.upscaler || {};
    const tag = u.engine === 'local-ai'
      ? `local-ai_${nativeState.upscalerTelemetry?.modelName || 'model'}`
      : u.engine === 'rtx-vsr'
        ? `rtx-vsr_${u.scaleFactor || 2}x${u.rtxTrueHdr ? '_truehdr' : ''}`
        : `${u.engine || 'libplacebo'}${u.rtxTrueHdr ? '_truehdr' : ''}`;
    const safeTag = tag.replace(/[^a-zA-Z0-9_-]+/g, '_').slice(0, 40);
    const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
    const fileName = `${safeTitle}_${safeTag}_${ts}.png`;
    const filePath = path.join(shotsDir, fileName);

    // For non-Local-AI modes (RTX VSR, libplacebo, libplacebo Neural), use libmpv's
    // `screenshot-to-file <path> video` to export the exact post-upscale VIDEO resolution
    // (e.g., 3840x1600 for RTX VSR 2x) with zero black bars and before display scaling!
    if (u.engine !== 'local-ai') {
      native.setProperty('screenshot-format', 'png');
      native.command(['screenshot-to-file', filePath, 'video']);
      for (let i = 0; i < 40; i++) {
        await new Promise((r) => setTimeout(r, 50));
        if (fs.existsSync(filePath) && fs.statSync(filePath).size > 1000) {
          const outW = nativeState.telemetry.outWidth || nativeState.telemetry.width || 0;
          const outH = nativeState.telemetry.outHeight || nativeState.telemetry.height || 0;
          return { success: true, filePath, fileName, width: outW, height: outH };
        }
      }
    }

    // For Local AI mode (or fallback), capture a FRESH pre-subtitle final post-Clarity frame
    // at full upscaled video resolution (outW x outH, zero black bars, zero subtitles!).
    const prevSubVis = native.getProperty('sub-visibility');
    let frame = null;
    try {
      // Hide ALL libmpv subtitles (including Blu-ray PGS bitmaps) for the screenshot frame
      native.setProperty('sub-visibility', 'no');
      await new Promise((r) => setTimeout(r, 45));

      native.armScreenshot(true);
      if (nativeState.paused) {
        const curPos = Number(native.getProperty('sub-pos') || '100');
        const nudged = curPos >= 100 ? 99 : curPos + 1;
        native.setProperty('sub-pos', String(nudged));
        setTimeout(() => {
          if (nativeInitialized && native) native.setProperty('sub-pos', String(curPos));
        }, 40);
      }

      for (let i = 0; i < 300; i++) {
        await new Promise((r) => setTimeout(r, 50));
        frame = native.pollScreenshot();
        if (frame && frame.bgra && frame.width && frame.height) break;
      }
    } finally {
      if (nativeInitialized && native) {
        if (prevSubVis === 'yes' || prevSubVis === 'no') {
          native.setProperty('sub-visibility', prevSubVis);
        } else {
          syncSubtitleCompositeMode();
        }
      }
    }
    if (!frame || !frame.bgra || !frame.width || !frame.height) {
      return { success: false, error: 'Frame capture timed out' };
    }

    const pngBuf = nativeImage
      .createFromBitmap(frame.bgra, { width: frame.width, height: frame.height })
      .toPNG();
    fs.writeFileSync(filePath, pngBuf);
    return { success: true, filePath, fileName, width: frame.width, height: frame.height };
  } catch (err) {
    return { success: false, error: err?.message || 'Screenshot failed' };
  }
});
ipcMain.handle('native:compile-onnx', async (_evt, onnxPath) => {
  if (!onnxPath || !fs.existsSync(onnxPath)) {
    return { success: false, error: 'ONNX file not found' };
  }
  if (!trtexecResolvedPath) {
    return {
      success: false,
      error: 'trtexec.exe not found. You can run this .onnx directly on GPU with Luma\'s bundled DirectML engine, or place trtexec.exe in resources/tensorrt/.',
    };
  }
  if (activeCompileProc) {
    return { success: false, error: 'A TensorRT engine compilation is already running.' };
  }

  const dir = path.dirname(onnxPath);
  const stem = path.basename(onnxPath, path.extname(onnxPath));
  const enginePath = path.join(dir, `${stem}.engine`);

  nativeState.upscalerTelemetry = {
    ...nativeState.upscalerTelemetry,
    status: 'compiling',
    statusDetail: `Compiling ${stem}.engine (FP16, maxShapes 1x3x540x960)...`,
  };
  broadcastNativeState();

  return new Promise((resolve) => {
    const args = [
      `--onnx=${onnxPath}`,
      `--saveEngine=${enginePath}`,
      '--fp16',
      '--minShapes=input:1x3x64x64',
      '--optShapes=input:1x3x512x512',
      '--maxShapes=input:1x3x540x960',
    ];
    let stderrTail = '';
    const proc = spawn(trtexecResolvedPath, args, { windowsHide: true });
    activeCompileProc = proc;

    proc.stderr.on('data', (chunk) => {
      stderrTail = (stderrTail + chunk.toString()).slice(-600);
    });
    proc.on('error', (err) => {
      activeCompileProc = null;
      nativeState.upscalerTelemetry = {
        ...nativeState.upscalerTelemetry,
        status: 'error',
        statusDetail: err.message,
      };
      broadcastNativeState();
      resolve({ success: false, error: err.message });
    });
    proc.on('close', (code) => {
      activeCompileProc = null;
      if (code === 0 && fs.existsSync(enginePath)) {
        if (nativeState.upscaler.modelFolder) {
          nativeState.upscalerModels = listModelsInFolder(nativeState.upscaler.modelFolder);
        }
        nativeState.upscaler.selectedModel = enginePath;
        userState.upscaler = nativeState.upscaler;
        saveUserState(userState);
        applyNativeUpscaler();
        broadcastNativeState();
        resolve({ success: true, enginePath });
      } else {
        nativeState.upscalerTelemetry = {
          ...nativeState.upscalerTelemetry,
          status: 'error',
          statusDetail: stderrTail.trim() || `trtexec exited with code ${code}`,
        };
        broadcastNativeState();
        resolve({ success: false, error: stderrTail.trim() || `trtexec exited with code ${code}` });
      }
    });
  });
});
ipcMain.handle('native:tone-mapping', (_evt, settings) => {
  nativeState.toneMapping = { ...nativeState.toneMapping, ...(settings || {}) };
  userState.toneMapping = nativeState.toneMapping;
  saveUserState(userState);
  applyNativeToneMapping(nativeState.toneMapping);
  broadcastNativeState();
  return nativeState.toneMapping;
});
ipcMain.handle('native:render-device', (_evt, device) => {
  userState.renderDevice = String(device || 'auto');
  nativeState.renderDevice = userState.renderDevice;
  saveUserState(userState);
  if (nativeInitialized && native) {
    native.setProperty('hwdec', resolveHwdecForDevice(userState.renderDevice));
  }
  broadcastNativeState();
  return userState.renderDevice;
});
ipcMain.handle('native:audio-exclusive', (_evt, enabled) => {
  const next = Boolean(enabled);
  userState.audioExclusive = next;
  nativeState.audioExclusive = next;
  saveUserState(userState);
  applyNativeAudioExclusive(next);
  broadcastNativeState();
  return next;
});
ipcMain.handle('native:state', () => nativeState);

ipcMain.handle('dialog:open-video', async () => {
  const parent = (nativeState.active && overlayWindow) ? overlayWindow : mainWindow;
  const result = await dialog.showOpenDialog(parent, {
    title: 'Open Video File',
    defaultPath: fs.existsSync('H:\\Movies') ? 'H:\\Movies' : undefined,
    filters: [
      { name: 'Video Files', extensions: ['mkv', 'mp4', 'avi', 'mov', 'm4v', 'ts', 'm2ts', 'webm'] },
      { name: 'All Files', extensions: ['*'] },
    ],
    properties: ['openFile'],
  });
  return result.canceled ? null : result.filePaths[0];
});

ipcMain.handle('dialog:open-subtitle', async () => {
  const parent = (nativeState.active && overlayWindow) ? overlayWindow : mainWindow;
  const result = await dialog.showOpenDialog(parent, {
    title: 'Load External Subtitle',
    filters: [
      { name: 'Subtitles', extensions: ['srt', 'ass', 'ssa', 'vtt', 'sup', 'sub'] },
      { name: 'All Files', extensions: ['*'] },
    ],
    properties: ['openFile'],
  });
  if (!result.canceled && result.filePaths[0] && nativeInitialized) {
    native.command(['sub-add', result.filePaths[0], 'select']);
    return result.filePaths[0];
  }
  return null;
});

ipcMain.handle('dialog:open-folder', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    title: 'Add Media Folder',
    defaultPath: fs.existsSync('H:\\') ? 'H:\\' : undefined,
    properties: ['openDirectory'],
  });
  return result.canceled ? null : result.filePaths[0];
});

app.on('second-instance', (_event, argv) => {
  if (mainWindow) {
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.focus();
    const videoArg = argv.find((arg) => /\.(mkv|mp4|avi|mov|m4v|ts|webm)$/i.test(arg) && fs.existsSync(arg));
    if (videoArg) {
      const saved = userState.progress[videoArg]?.position || 0;
      startNativePlayback({ filePath: videoArg, startTimeSec: saved }).catch(() => {});
    }
  }
});

app.whenReady().then(() => {
  createMainWindow();
  globalShortcut.register('F11', () => {
    if (mainWindow) {
      mainWindow.setFullScreen(!mainWindow.isFullScreen());
      for (const ms of [80, 250, 600]) setTimeout(syncNativeBounds, ms);
    }
  });
});

app.on('will-quit', () => {
  globalShortcut.unregisterAll();
  if (nativeInitialized) {
    native.destroy();
    nativeInitialized = false;
  }
  killAllActiveStreams();
  if (serverInstance) {
    try { serverInstance.close(); } catch {}
  }
});

app.on('window-all-closed', () => {
  if (nativeInitialized) {
    native.destroy();
    nativeInitialized = false;
  }
  killAllActiveStreams();
  app.quit();
});
