const { app, BrowserWindow, ipcMain, dialog, globalShortcut, screen } = require('electron');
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
let pendingStartSeek = 0;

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
  native.setProperty('saturation', String(tm.saturation || 0));
}

function applyNativeAudioExclusive(enabled) {
  if (!nativeInitialized || !native) return;
  native.setProperty('audio-exclusive', enabled ? 'yes' : 'no');
  native.setProperty('audio-spdif', enabled ? 'ac3,eac3,truehd,dts-hd,dts' : '');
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
      if (pendingStartSeek > 3) {
        const target = pendingStartSeek;
        pendingStartSeek = 0;
        native.command(['seek', String(target), 'absolute']);
      }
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
        case 'time-pos': if (val != null) nativeState.timePos = Number(val) || 0; break;
        case 'duration': if (val != null) nativeState.duration = Number(val) || 0; break;
        case 'volume': if (val != null) nativeState.volume = Math.round(Number(val) || 0); break;
        case 'mute': nativeState.muted = val === 'yes' || val === 'true'; break;
        case 'speed': if (val != null) nativeState.speed = Math.round((Number(val) || 1) * 100) / 100; break;
        case 'sub-delay': if (val != null) nativeState.subDelay = Math.round((Number(val) || 0) * 1000) / 1000; break;
        case 'sub-scale': if (val != null) nativeState.subScale = Math.round((Number(val) || 1) * 100) / 100; break;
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
          break;
        }
        case 'track-list':
          try { if (val) nativeState.tracks = JSON.parse(val); } catch {}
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
  native.setProperty('hwdec', resolveHwdecForDevice(userState.renderDevice));
  applyNativeToneMapping(nativeState.toneMapping);
  applyNativeAudioExclusive(nativeState.audioExclusive);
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
  pendingStartSeek = startTimeSec;

  native.setVisible(true);
  const overlay = createOverlayWindow();
  syncNativeBounds();

  native.command(['loadfile', filePath, 'replace']);
  native.setProperty('pause', 'no');
  applyNativeToneMapping(nativeState.toneMapping);

  overlay.show();
  overlay.focus();
  broadcastNativeState();
  return { success: true };
}

function stopNativePlayback() {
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
  if (nativeInitialized && Array.isArray(command)) {
    native.command(command.map((x) => String(x)));
  }
  return { success: true };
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
