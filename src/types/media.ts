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
    channels: number;
  };
  toneMapping: ToneMappingSettings;
  renderDevice?: RenderDeviceId;
  audioExclusive?: boolean;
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
      nativePlay: (payload: { filePath: string; startTimeSec?: number; playlist?: PlaylistEntry[]; item?: MediaItem | null }) => Promise<{ success: boolean; error?: string }>;
      nativeStop: () => Promise<{ success: boolean }>;
      nativeCommand: (command: Array<string | number>) => Promise<{ success: boolean }>;
      nativeSetToneMapping: (settings: Partial<ToneMappingSettings>) => Promise<ToneMappingSettings>;
      nativeSetRenderDevice: (device: RenderDeviceId) => Promise<string>;
      nativeSetAudioExclusive: (enabled: boolean) => Promise<boolean>;
      nativeGetState: () => Promise<NativePlayerState>;
      onFullscreenChange: (cb: (isFull: boolean) => void) => () => void;
      onOpenFile: (cb: (filePath: string) => void) => () => void;
      onNativeState: (cb: (state: NativePlayerState) => void) => () => void;
    };
  }
}
