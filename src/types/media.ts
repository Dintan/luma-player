export interface VideoTrackMeta {
  codec: string;
  profile: string;
  width: number;
  height: number;
  pixFmt: string;
  bitDepth: number;
  fps: number;
  colorTransfer: string;
  colorPrimaries: string;
  colorSpace: string;
  isHdr: boolean;
  hdrFormat: 'SDR' | 'HDR10' | 'HDR10+' | 'Dolby Vision' | 'DoVi + HDR10' | 'DoVi + HDR10+' | 'HLG';
  maxCll?: number;
  maxFall?: number;
  masteringMaxLum?: number;
}

export interface AudioTrackMeta {
  index: number;
  codec: string;
  profile: string;
  channels: number;
  channelLayout: string;
  language: string;
  title: string;
}

export interface SubtitleTrackMeta {
  index: number;
  codec: string;
  language: string;
  title: string;
}

export interface ChapterMeta {
  title: string;
  startTime: number;
}

export interface MediaItem {
  id: string;
  filePath: string;
  fileName: string;
  folderType: 'movie' | 'tv' | 'other';
  title: string;
  year?: number;
  showTitle?: string;
  season?: number;
  episode?: number;
  episodeTitle?: string;
  edition?: string;
  summary?: string;
  genre?: string;
  director?: string;
  writer?: string;
  actors?: string;
  rating?: string;
  contentRating?: string;
  hasCover?: boolean;
  chapters?: ChapterMeta[];
  sizeBytes: number;
  mtimeMs: number;
  durationSec: number;
  bitrateKbps: number;
  video: VideoTrackMeta;
  audioTracks: AudioTrackMeta[];
  subtitleTracks: SubtitleTrackMeta[];
}

export interface LibraryFolder {
  path: string;
  type: 'movie' | 'tv' | 'other';
}

export interface WatchProgressEntry {
  position: number;
  duration: number;
  updatedAt: number;
  completed?: boolean;
}

export type RenderDeviceId = 'auto' | 'nvenc' | 'qsv' | 'amf' | 'cpu';

export interface RenderDeviceInfo {
  id: RenderDeviceId;
  name: string;
  vendor: 'auto' | 'nvidia' | 'intel' | 'amd' | 'cpu';
  available: boolean;
  gpuName?: string;
  powerPreference: 'default' | 'high-performance' | 'low-power';
}

export interface ToneMappingSettings {
  preset: 'smart-auto' | 'cinema-bright' | 'reference-bt2446a' | 'vivid-oled' | 'dim-room' | 'custom';
  algorithm: 'spline' | 'bt.2446a' | 'bt.2390' | 'st2094-40' | 'st2094-10' | 'hable' | 'mobius' | 'reinhard';
  targetPeak: number;
  computePeak: boolean;
  peakPercentile?: number;
  contrastRecovery: number;
  contrastSmoothness?: number;
  gamutMapping:
    | 'perceptual'
    | 'softclip'
    | 'darken'
    | 'highlight'
    | 'relative'
    | 'absolute'
    | 'desaturate'
    | 'saturation'
    | 'clip';
  visualizeCurve?: boolean;
  brightness: number;
  contrast: number;
  gamma: number;
  saturation: number;
}

export interface ToneMappingPresetDef {
  id: ToneMappingSettings['preset'];
  name: string;
  description: string;
  settings: ToneMappingSettings;
}

export const TONE_MAPPING_PRESETS: ToneMappingPresetDef[] = [
  {
    id: 'reference-bt2446a',
    name: 'Reference BT.2446a',
    description: 'ITU BT.2446 Method A with accurate natural skin tones and zero orange blow-out.',
    settings: {
      preset: 'reference-bt2446a',
      algorithm: 'bt.2446a',
      targetPeak: 230,
      computePeak: true,
      contrastRecovery: 0.15,
      gamutMapping: 'perceptual',
      brightness: 0,
      contrast: 0,
      gamma: 0,
      saturation: 0,
    },
  },
  {
    id: 'cinema-bright',
    name: 'Cinema Bright',
    description: 'Balanced Spline curve at 240 nits with smooth highlight roll-off.',
    settings: {
      preset: 'cinema-bright',
      algorithm: 'spline',
      targetPeak: 240,
      computePeak: true,
      contrastRecovery: 0.2,
      gamutMapping: 'perceptual',
      brightness: 0,
      contrast: 0,
      gamma: 0,
      saturation: 0,
    },
  },
  {
    id: 'vivid-oled',
    name: 'ST 2094-40 Dynamic',
    description: 'SMPTE ST 2094-40 dynamic curve with punchy highlight separation.',
    settings: {
      preset: 'vivid-oled',
      algorithm: 'st2094-40',
      targetPeak: 260,
      computePeak: true,
      contrastRecovery: 0.25,
      gamutMapping: 'perceptual',
      brightness: 0,
      contrast: 2,
      gamma: 0,
      saturation: 0,
    },
  },
  {
    id: 'dim-room',
    name: 'Dark Room BT.2390',
    description: 'BT.2390 Hermite spline tuned for late-night dim-room viewing.',
    settings: {
      preset: 'dim-room',
      algorithm: 'bt.2390',
      targetPeak: 180,
      computePeak: true,
      contrastRecovery: 0.12,
      gamutMapping: 'softclip',
      brightness: 0,
      contrast: 0,
      gamma: 0,
      saturation: 0,
    },
  },
];

export interface OnlineMovieMetadata {
  summary?: string;
  genre?: string;
  director?: string;
  writer?: string;
  actors?: string;
  rating?: string;
  contentRating?: string;
  source: string;
  fetchedAt: number;
}

export interface OnlineSeasonMetadata {
  seasonNumber: number;
  name?: string;
  summary?: string;
  premiereDate?: string;
  endDate?: string;
  episodeCount?: number;
  imageUrl?: string;
}

export interface OnlineEpisodeMetadata {
  season: number;
  episode: number;
  title?: string;
  summary?: string;
  airdate?: string;
  rating?: string;
  runtime?: number;
  imageUrl?: string;
}

export interface OnlineTvShowMetadata {
  showTitle: string;
  summary?: string;
  genres?: string[];
  rating?: string;
  network?: string;
  status?: string;
  premiered?: string;
  cast?: string[];
  imageUrl?: string;
  seasons: Record<number, OnlineSeasonMetadata>;
  episodes: Record<string, OnlineEpisodeMetadata>;
  source: string;
  fetchedAt: number;
}

export interface OnlineMetadataCache {
  movies: Record<string, OnlineMovieMetadata>;
  tvShows: Record<string, OnlineTvShowMetadata>;
}

export interface PlaylistEntry {
  filePath: string;
  title: string;
  subtitle?: string;
  item?: MediaItem;
}

export interface NativeTrack {
  id: number;
  type: 'video' | 'audio' | 'sub';
  title?: string;
  lang?: string;
  codec?: string;
  selected?: boolean;
  default?: boolean;
  external?: boolean;
  'demux-channel-count'?: number;
}

export interface NativeChapter {
  title: string;
  time: number;
}

export type UpscalerEngineId = 'libplacebo' | 'libplacebo-neural' | 'rtx-vsr' | 'local-ai';

export type UpscalerStatus =
  | 'idle'
  | 'ready'
  | 'compiling'
  | 'exceeds-budget'
  | 'exceeds-max-shape'
  | 'missing-runtime'
  | 'error';

export interface LocalModelEntry {
  name: string;
  fileName: string;
  filePath: string;
  format: 'engine' | 'onnx';
  sizeBytes: number;
  hasMatchingEngine?: boolean;
}

export interface UpscalerRuntimeInfo {
  onnxDirectMlAvailable: boolean;
  tensorRtAvailable: boolean;
  trtexecAvailable: boolean;
  rtxVsrAvailable: boolean;
  hdrDisplayDetected?: boolean;
  hdrDisplayMaxNits?: number;
  gpuName: string;
  driverVersion?: string;
  trtVersion?: string;
  trtDownloadProgress?: {
    stage: string;
    percent: number;
    detail: string;
  } | null;
  vramTotalMb: number;
}

export interface UpscalerSettings {
  engine: UpscalerEngineId;
  modelFolder: string | null;
  selectedModel: string | null;
  refinerModel?: string | null; // Optional Stage 2 1x Creative Refiner sidecar (.onnx)
  blendStrength: number; // 0-100 (%)
  creativity?: number; // 0-100 (%) Clarity-inspired neural detail synthesis
  dynamicClarity?: number; // 0-100 (%) luminance local micro-contrast
  sharpen?: number; // 0-100 (%) halo-clamped CAS edge polish
  rtxTrueHdr: boolean;
  trueHdrChromaTrim?: number; // -30 to 0 (neutralizes RTX TrueHDR saturation boost in SDR->HDR->SDR mode)
  hdrOutputMode?: 'auto' | 'sdr-tonemap' | 'hdr-passthrough';
  downscaleIfOversize: boolean;
  autoBypass4k?: boolean; // skip AI upscaling on native 4K (>=3840x2160) sources
  maxInputHeight?: number; // 0 (native tiled) | 180 | 270 | 360 | 540
  scaleFactor?: 2 | 4; // selectable 2x or 4x for RTX VSR & Local AI
}

export interface UpscalerTelemetry {
  engine: UpscalerEngineId;
  backend: string;
  modelName: string;
  scaleFactor: number;
  precision: string;
  inferMs: number;
  frameBudgetMs: number;
  exceedsBudget: boolean;
  exceedsMaxShape: boolean;
  framesProcessed?: number;
  activeInputW?: number;
  activeInputH?: number;
  vramUsedMb: number;
  vramTotalMb: number;
  status: UpscalerStatus;
  statusDetail?: string;
}

export interface NativePlayerState {
  active: boolean;
  item: MediaItem | null;
  playlist: PlaylistEntry[];
  filePath: string | null;
  paused: boolean;
  timePos: number;
  duration: number;
  volume: number;
  muted: boolean;
  speed: number;
  subDelay: number;
  subScale: number;
  subText?: string;
  overlaySubtitles?: boolean;
  tracks: NativeTrack[];
  chapters: NativeChapter[];
  eofReached: boolean;
  buffering: boolean;
  telemetry: {
    videoCodec: string;
    audioCodec: string;
    hwdec: string;
    vo: string;
    pixelFormat: string;
    width: number;
    height: number;
    fps: number;
    droppedFrames: number;
    colorPrimaries: string;
    colorGamma: string;
    colorMatrix: string;
    sigPeak: number;
    outWidth?: number;
    outHeight?: number;
    outPrimaries?: string;
    outGamma?: string;
    outSigPeak?: number;
    channels: number;
  };
  toneMapping: ToneMappingSettings;
  renderDevice?: RenderDeviceId;
  audioExclusive?: boolean;
  upscaler: UpscalerSettings;
  upscalerModels: LocalModelEntry[];
  upscalerRuntime: UpscalerRuntimeInfo;
  upscalerTelemetry: UpscalerTelemetry;
}

declare global {
  interface Window {
    lumaAPI?: {
      isOverlay?: boolean;
      minimize: () => Promise<void>;
      toggleMaximize: () => Promise<void>;
      toggleFullscreen: () => Promise<boolean>;
      getFullscreen: () => Promise<boolean>;
      dragStart: () => void;
      dragMove: () => void;
      dragEnd: () => void;
      close: () => Promise<void>;
      openVideoDialog: () => Promise<string | null>;
      openSubtitleDialog: () => Promise<string | null>;
      openFolderDialog: () => Promise<string | null>;
      selectModelFolderDialog: () => Promise<{ folder: string | null; models: LocalModelEntry[] }>;
      refreshModelFolder: () => Promise<{ folder: string | null; models: LocalModelEntry[] }>;
      openModelFolderInExplorer: () => Promise<void>;
      compileOnnxToEngine: (onnxPath: string) => Promise<{ success: boolean; enginePath?: string; error?: string }>;
      installTensorRtRuntime: () => Promise<{ success: boolean; error?: string }>;
      clearTensorRtCache: () => Promise<{ success: boolean }>;
      nativePlay: (payload: { filePath: string; startTimeSec?: number; playlist?: PlaylistEntry[]; item?: MediaItem | null }) => Promise<{ success: boolean; error?: string }>;
      nativeStop: () => Promise<{ success: boolean }>;
      nativeCommand: (command: Array<string | number>) => Promise<{ success: boolean }>;
      nativeSetProperty: (name: string, value: string | number | boolean) => Promise<{ success: boolean }>;
      nativeSetToneMapping: (settings: Partial<ToneMappingSettings>) => Promise<ToneMappingSettings>;
      nativeSetRenderDevice: (device: RenderDeviceId) => Promise<string>;
      nativeSetAudioExclusive: (enabled: boolean) => Promise<boolean>;
      nativeSetUpscaler: (settings: Partial<UpscalerSettings>) => Promise<UpscalerSettings>;
      nativeScreenshot: () => Promise<{ success: boolean; filePath?: string; fileName?: string; width?: number; height?: number; error?: string }>;
      nativeGetState: () => Promise<NativePlayerState>;
      onFullscreenChange: (cb: (isFull: boolean) => void) => () => void;
      onOpenFile: (cb: (filePath: string) => void) => () => void;
      onNativeState: (cb: (state: NativePlayerState) => void) => () => void;
    };
  }
}
