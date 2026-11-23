import React, { useCallback, useEffect, useState } from 'react';
import {
  LibraryFolder,
  MediaItem,
  NativePlayerState,
  OnlineMetadataCache,
  PlaylistEntry,
  RenderDeviceId,
  RenderDeviceInfo,
  TONE_MAPPING_PRESETS,
  ToneMappingSettings,
  WatchProgressEntry,
} from './types/media';
import { LibraryView } from './components/LibraryView';
import { MediaDetailView } from './components/MediaDetailView';
import { NativePlayerOverlay } from './components/NativePlayerOverlay';

const INITIAL_NATIVE_STATE: NativePlayerState = {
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
  toneMapping: TONE_MAPPING_PRESETS[0].settings,
  upscaler: {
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
    maxInputHeight: 0,
    scaleFactor: 2,
  },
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
    engine: 'libplacebo',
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
  },
};

export const App: React.FC = () => {
  const isOverlay =
    Boolean(window.lumaAPI?.isOverlay) ||
    new URLSearchParams(window.location.search).get('overlay') === '1';

  const [items, setItems] = useState<MediaItem[]>([]);
  const [folders, setFolders] = useState<LibraryFolder[]>([]);
  const [progress, setProgress] = useState<Record<string, WatchProgressEntry>>({});
  const [loading, setLoading] = useState(true);
  const [toneMapping, setToneMapping] = useState<ToneMappingSettings>(TONE_MAPPING_PRESETS[0].settings);
  const [renderDevice, setRenderDevice] = useState<RenderDeviceId>('auto');
  const [renderDevices, setRenderDevices] = useState<RenderDeviceInfo[]>([]);
  const [onlineMetadata, setOnlineMetadata] = useState<OnlineMetadataCache>({ movies: {}, tvShows: {} });
  const [coverVersion, setCoverVersion] = useState(() => Date.now());

  const [detailItem, setDetailItem] = useState<MediaItem | null>(null);
  const [detailPlaylist, setDetailPlaylist] = useState<PlaylistEntry[]>([]);
  const [nativeState, setNativeState] = useState<NativePlayerState>(INITIAL_NATIVE_STATE);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [lastUpscalerEngine, setLastUpscalerEngine] = useState<'local-ai' | 'rtx-vsr' | 'libplacebo-neural'>('local-ai');

  useEffect(() => {
    document.body.style.background = isOverlay ? 'transparent' : '#0A0A0A';
  }, [isOverlay]);

  const fetchLibrary = useCallback(async (force = false) => {
    setLoading(true);
    try {
      const res = await fetch(`/api/library${force ? '?refresh=1' : ''}`);
      const data = await res.json();
      if (data.success) {
        setItems(data.items || []);
        setFolders(data.folders || []);
        setProgress(data.progress || {});
        if (data.toneMapping) setToneMapping((prev) => ({ ...prev, ...data.toneMapping }));
        if (data.renderDevice) setRenderDevice(data.renderDevice);
        if (Array.isArray(data.devices)) setRenderDevices(data.devices);
        if (data.onlineMetadata) setOnlineMetadata(data.onlineMetadata);
        if (force) setCoverVersion(Date.now());
      }
    } catch {
      // ignore startup error
    } finally {
      setLoading(false);
    }
  }, []);

  const probeAndPlayPath = useCallback(async (filePath: string) => {
    try {
      const res = await fetch('/api/probe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filePath }),
      });
      const data = await res.json();
      if (data.success && data.item) {
        await window.lumaAPI?.nativePlay({
          filePath: data.item.filePath,
          startTimeSec: 0,
          playlist: [{ filePath: data.item.filePath, title: data.item.title, item: data.item }],
          item: data.item,
        });
      }
    } catch {}
  }, []);

  useEffect(() => {
    if (!isOverlay) {
      fetchLibrary(false);
    } else {
      fetch('/api/render-devices')
        .then((r) => r.json())
        .then((d) => {
          if (d.success) {
            if (d.renderDevice) setRenderDevice(d.renderDevice);
            if (Array.isArray(d.devices)) setRenderDevices(d.devices);
          }
        })
        .catch(() => {});
    }
    const api = window.lumaAPI;
    if (!api) return;

    api.nativeGetState().then((s) => s && setNativeState(s)).catch(() => {});
    api.getFullscreen().then((f) => setIsFullscreen(Boolean(f))).catch(() => {});

    const unsubState = api.onNativeState((next) => {
      if (next.toneMapping) setToneMapping(next.toneMapping);
      if (next.renderDevice) setRenderDevice(next.renderDevice);
      if (next.upscaler?.engine && next.upscaler.engine !== 'libplacebo') {
        setLastUpscalerEngine(next.upscaler.engine);
      }
      setNativeState((prev) => {
        if (prev.active && !next.active && !isOverlay) {
          fetch('/api/progress')
            .then((r) => r.json())
            .then((d) => d.success && d.progress && setProgress(d.progress))
            .catch(() => {});
        }
        return next;
      });
    });
    const unsubFs = api.onFullscreenChange((f) => setIsFullscreen(Boolean(f)));
    const unsubOpen = api.onOpenFile((filePath) => probeAndPlayPath(filePath));
    return () => {
      unsubState();
      unsubFs();
      unsubOpen();
    };
  }, [isOverlay, fetchLibrary, probeAndPlayPath]);

  const handleSelectItemFromLibrary = (item: MediaItem, _startSec: number, list: PlaylistEntry[]) => {
    setDetailItem(item);
    setDetailPlaylist(list);
  };

  const handleStartPlayback = async (item: MediaItem, startSec: number, list: PlaylistEntry[]) => {
    await window.lumaAPI?.nativePlay({
      filePath: item.filePath,
      startTimeSec: startSec,
      playlist: list,
      item,
    });
  };

  const handleOpenFile = async () => {
    const filePath = await window.lumaAPI?.openVideoDialog();
    if (filePath) await probeAndPlayPath(filePath);
  };

  const handleAddFolder = async (type: 'movie' | 'tv' | 'other') => {
    const folderPath = await window.lumaAPI?.openFolderDialog();
    if (!folderPath) return;
    setLoading(true);
    try {
      const res = await fetch('/api/folders/add', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ folderPath, type }),
      });
      const data = await res.json();
      if (data.success) {
        setFolders(data.folders || []);
        setItems(data.items || []);
      }
    } finally {
      setLoading(false);
    }
  };

  const handleRemoveFolder = async (folderPath: string) => {
    setLoading(true);
    try {
      const res = await fetch('/api/folders/remove', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ folderPath }),
      });
      const data = await res.json();
      if (data.success) {
        setFolders(data.folders || []);
        setItems(data.items || []);
      }
    } finally {
      setLoading(false);
    }
  };

  const handleUpdateToneMapping = (patch: Partial<ToneMappingSettings>) => {
    setToneMapping((prev) => {
      const next = { ...prev, ...patch };
      window.lumaAPI?.nativeSetToneMapping(next);
      return next;
    });
  };

  const handleChangeRenderDevice = (device: RenderDeviceId) => {
    setRenderDevice(device);
    window.lumaAPI?.nativeSetRenderDevice(device);
  };

  const handleToggleUpscalerFromLibrary = () => {
    const cur = nativeState.upscaler?.engine || 'libplacebo';
    if (cur !== 'libplacebo') {
      setLastUpscalerEngine(cur);
      window.lumaAPI?.nativeSetUpscaler({ engine: 'libplacebo' });
    } else {
      window.lumaAPI?.nativeSetUpscaler({ engine: lastUpscalerEngine });
    }
  };

  const handleRefreshSingleItem = async (item: MediaItem) => {
    try {
      const res = await fetch('/api/refresh-item', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filePath: item.filePath, folderType: item.folderType }),
      });
      const data = await res.json();
      if (data.success && data.item) {
        setDetailItem(data.item);
        setItems((prev) => prev.map((x) => (x.filePath === data.item.filePath ? data.item : x)));
        setCoverVersion(Date.now());
      }
    } catch {}
  };

  const handleFetchMovieMetadata = useCallback(async (title: string, year?: number, force = false) => {
    try {
      const res = await fetch('/api/metadata/fetch-movie', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ title, year, force }),
      });
      const data = await res.json();
      if (data.success && data.onlineMetadata) setOnlineMetadata(data.onlineMetadata);
    } catch {}
  }, []);

  const handleFetchTvMetadata = useCallback(async (showTitle: string, force = false) => {
    try {
      const res = await fetch('/api/metadata/fetch-tv', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ showTitle, force }),
      });
      const data = await res.json();
      if (data.success && data.onlineMetadata) setOnlineMetadata(data.onlineMetadata);
    } catch {}
  }, []);

  if (isOverlay) {
    return (
      <NativePlayerOverlay
        state={nativeState}
        renderDevice={renderDevice}
        renderDevices={renderDevices}
        isFullscreen={isFullscreen}
        onChangeRenderDevice={handleChangeRenderDevice}
      />
    );
  }

  if (nativeState.active) {
    return <div className="w-full h-full bg-black" />;
  }

  if (detailItem) {
    return (
      <MediaDetailView
        item={detailItem}
        playlist={detailPlaylist}
        progress={progress[detailItem.filePath]}
        onlineMetadata={onlineMetadata}
        coverVersion={coverVersion}
        onBack={() => setDetailItem(null)}
        onPlay={handleStartPlayback}
        onRefreshItem={handleRefreshSingleItem}
        onFetchMovieMetadata={handleFetchMovieMetadata}
        onFetchTvMetadata={handleFetchTvMetadata}
      />
    );
  }

  return (
    <LibraryView
      items={items}
      folders={folders}
      progress={progress}
      loading={loading}
      toneMapping={toneMapping}
      upscaler={nativeState.upscaler}
      renderDevice={renderDevice}
      renderDevices={renderDevices}
      onlineMetadata={onlineMetadata}
      coverVersion={coverVersion}
      onRefresh={() => fetchLibrary(true)}
      onPlay={handleSelectItemFromLibrary}
      onOpenFile={handleOpenFile}
      onAddFolder={handleAddFolder}
      onRemoveFolder={handleRemoveFolder}
      onUpdateToneMapping={handleUpdateToneMapping}
      onToggleUpscaler={handleToggleUpscalerFromLibrary}
      onChangeRenderDevice={handleChangeRenderDevice}
      onFetchTvMetadata={handleFetchTvMetadata}
    />
  );
};

export default App;
