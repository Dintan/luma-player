import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  Play,
  Pause,
  SkipBack,
  SkipForward,
  Volume2,
  VolumeX,
  Maximize2,
  Minimize2,
  Sliders,
  Subtitles,
  AudioLines,
  ListVideo,
  Info,
  FolderOpen,
  RotateCcw,
  Minus,
  Square,
  X,
  Check,
  Loader2,
  Cpu,
  Sparkles,
} from 'lucide-react';
import {
  MediaItem,
  PlaylistEntry,
  RenderDeviceId,
  RenderDeviceInfo,
  TONE_MAPPING_PRESETS,
  ToneMappingSettings,
} from '../types/media';
import { FrameTelemetry, LumaWebGLRenderer } from '../engine/LumaWebGLRenderer';
import { getSmartToneMappingForMedia } from '../engine/hdrToneMapper';
import { parseWebVtt, SubtitleCue } from '../engine/subtitleParser';
import { formatAudioBadge, formatSubCodec, formatTimecode, formatVideoCodec, getItemDisplayTitle } from '../utils/format';

interface PlayerViewProps {
  item: MediaItem;
  startTimeSec: number;
  playlist: PlaylistEntry[];
  renderDevice: RenderDeviceId;
  renderDevices: RenderDeviceInfo[];
  isFullscreen: boolean;
  onUpdateToneMapping: (patch: Partial<ToneMappingSettings>) => void;
  onChangeRenderDevice: (device: RenderDeviceId) => void;
  onSelectPlaylistItem: (entry: PlaylistEntry) => void;
  onExit: (finalPos: number, duration: number) => void;
}

type ActivePanel = 'none' | 'tone' | 'audio' | 'sub' | 'playlist' | 'speed' | 'device';

const ALGORITHMS: Array<{ id: ToneMappingSettings['algorithm']; label: string }> = [
  { id: 'bt.2446a', label: 'BT.2446a (Natural Film)' },
  { id: 'spline', label: 'Spline (Cinema Bright)' },
  { id: 'bt.2390', label: 'BT.2390 (Dark Room)' },
  { id: 'st2094-40', label: 'ACES Filmic (Vivid)' },
  { id: 'mobius', label: 'Mobius (Smooth)' },
  { id: 'reinhard', label: 'Extended Reinhard' },
];

const GAMUT_MODES: ToneMappingSettings['gamutMapping'][] = ['perceptual', 'desaturate', 'saturation', 'clip'];
const SPEEDS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0];
const BITMAP_SUB_CODECS = new Set(['hdmv_pgs_subtitle', 'dvd_subtitle', 'pgs', 'dvb_subtitle']);

function findDefaultBitmapSubIndex(item: MediaItem): number {
  const subs = item.subtitleTracks || [];
  // Prefer English non-forced bitmap (PGS / VobSub) subtitle track
  const engBitmap = subs.findIndex((s) => {
    const isBmp = BITMAP_SUB_CODECS.has(s.codec.toLowerCase());
    const isEng = /^(eng|en)$/i.test(s.language || '');
    const isForced = /force/i.test(s.title || '');
    return isBmp && isEng && !isForced;
  });
  if (engBitmap >= 0) return engBitmap;
  // Otherwise any English bitmap track, or first bitmap track
  const anyEngBmp = subs.findIndex((s) => BITMAP_SUB_CODECS.has(s.codec.toLowerCase()) && /^(eng|en)$/i.test(s.language || ''));
  if (anyEngBmp >= 0) return anyEngBmp;
  return subs.findIndex((s) => BITMAP_SUB_CODECS.has(s.codec.toLowerCase()));
}

export const PlayerView: React.FC<PlayerViewProps> = ({
  item,
  startTimeSec,
  playlist,
  renderDevice,
  renderDevices,
  isFullscreen,
  onUpdateToneMapping,
  onChangeRenderDevice,
  onSelectPlaylistItem,
  onExit,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const rendererRef = useRef<LumaWebGLRenderer | null>(null);
  const subAbortRef = useRef<AbortController | null>(null);

  const smartMatch = useMemo(() => getSmartToneMappingForMedia(item), [item]);
  const [localTone, setLocalTone] = useState<ToneMappingSettings>(smartMatch.settings);
  const toneRef = useRef<ToneMappingSettings>(localTone);
  toneRef.current = localTone;

  // Stream & subtitle state
  const [streamOffsetSec, setStreamOffsetSec] = useState(Math.max(0, startTimeSec));
  const [streamMode, setStreamMode] = useState<'direct' | 'compat'>('direct');
  const [audioIndex, setAudioIndex] = useState(0);
  const [burnSubIndex, setBurnSubIndex] = useState(() => findDefaultBitmapSubIndex(item));
  const [activeSubTrack, setActiveSubTrack] = useState<number | 'external' | 'off'>('off');
  const [subCues, setSubCues] = useState<SubtitleCue[]>([]);
  const [subDelaySec, setSubDelaySec] = useState(0);
  const [subFontSize, setSubFontSize] = useState(28);

  const [paused, setPaused] = useState(false);
  const [buffering, setBuffering] = useState(true);
  const [localTime, setLocalTime] = useState(0);
  const [volume, setVolume] = useState(100);
  const [muted, setMuted] = useState(false);
  const [speed, setSpeed] = useState(1.0);

  const [hudVisible, setHudVisible] = useState(true);
  const [panel, setPanel] = useState<ActivePanel>('none');
  const [showStats, setShowStats] = useState(false);
  const [osdToast, setOsdToast] = useState<string | null>(null);
  const [hoverTime, setHoverTime] = useState<{ x: number; time: number } | null>(null);
  const [telemetry, setTelemetry] = useState<FrameTelemetry>({
    fps: 0,
    scenePeakNits: 650,
    sceneAvgNits: 55,
    renderer: 'WebGL2 Custom HDR GLSL',
  });

  const hideTimerRef = useRef<number | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const currentTimeSec = Math.min(item.durationSec || Infinity, streamOffsetSec + localTime);
  const durationSec = item.durationSec > 0 ? item.durationSec : videoRef.current?.duration || 0;

  const showToast = useCallback((msg: string) => {
    setOsdToast(msg);
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setOsdToast(null), 1600);
  }, []);

  // Apply smart content-aware HDR profile & default bitmap subtitle whenever file changes
  useEffect(() => {
    const matched = getSmartToneMappingForMedia(item);
    setLocalTone(matched.settings);
    const defaultBmp = findDefaultBitmapSubIndex(item);
    setStreamOffsetSec(Math.max(0, startTimeSec));
    setStreamMode('direct');
    setLocalTime(0);
    setAudioIndex(0);
    setBurnSubIndex(defaultBmp);
    setActiveSubTrack('off');
    setSubCues([]);
    setSubDelaySec(0);
    setBuffering(true);
    if (defaultBmp >= 0) {
      showToast(`Auto Bitmap Subs ON · ${matched.label}`);
    } else if (item.video.isHdr) {
      showToast(matched.label);
    }
  }, [item, startTimeSec, showToast]);

  const applyTonePatch = useCallback(
    (patch: Partial<ToneMappingSettings>, msg?: string) => {
      setLocalTone((prev) => {
        const next = { ...prev, ...patch };
        onUpdateToneMapping(next);
        return next;
      });
      if (msg) showToast(msg);
    },
    [onUpdateToneMapping, showToast],
  );

  const wakeHud = useCallback(() => {
    setHudVisible(true);
    if (hideTimerRef.current) window.clearTimeout(hideTimerRef.current);
    if (!paused && panel === 'none') {
      hideTimerRef.current = window.setTimeout(() => setHudVisible(false), 2600);
    }
  }, [paused, panel]);

  useEffect(() => {
    if (paused || panel !== 'none') {
      setHudVisible(true);
      if (hideTimerRef.current) window.clearTimeout(hideTimerRef.current);
    } else {
      wakeHud();
    }
  }, [paused, panel, wakeHud]);

  const activeDeviceInfo = useMemo(
    () => renderDevices.find((d) => d.id === renderDevice) || renderDevices[0],
    [renderDevices, renderDevice],
  );

  // Build local codec/demuxer stream URL
  const streamUrl = useMemo(() => {
    const params = new URLSearchParams({
      path: item.filePath,
      start: streamOffsetSec.toFixed(2),
      audio: String(audioIndex),
      mode: streamMode,
      device: renderDevice,
    });
    if (burnSubIndex >= 0) params.set('burnSub', String(burnSubIndex));
    return `/api/stream?${params.toString()}`;
  }, [item.filePath, streamOffsetSec, audioIndex, streamMode, renderDevice, burnSubIndex]);

  // Always run our GPU PQ HDR-to-SDR shader on HDR files (both direct copy and bitmap subtitle streams keep raw PQ values!)
  const shaderShouldRunPq = item.video.isHdr;

  // Initialize our Custom WebGL2 HDR-to-SDR Renderer synced to decoded video frames
  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;
    const powerPref = activeDeviceInfo?.powerPreference || 'high-performance';
    const renderer = new LumaWebGLRenderer(canvas, powerPref);
    rendererRef.current = renderer;

    let disposed = false;
    let rafId = 0;
    let vfcId = 0;
    let statsTimer = 0;

    const vWithRvfc = video as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: (now: number) => void) => number;
      cancelVideoFrameCallback?: (id: number) => void;
    };

    const onFrame = (now: number) => {
      if (disposed) return;
      if (rendererRef.current && videoRef.current) {
        rendererRef.current.renderVideoFrame(videoRef.current, toneRef.current, shaderShouldRunPq);
        if (now - statsTimer > 500) {
          statsTimer = now;
          setTelemetry({ ...rendererRef.current.telemetry });
        }
      }
      if (vWithRvfc.requestVideoFrameCallback) {
        vfcId = vWithRvfc.requestVideoFrameCallback(onFrame);
      } else {
        rafId = requestAnimationFrame(onFrame);
      }
    };

    if (vWithRvfc.requestVideoFrameCallback) {
      vfcId = vWithRvfc.requestVideoFrameCallback(onFrame);
    } else {
      rafId = requestAnimationFrame(onFrame);
    }

    return () => {
      disposed = true;
      if (vfcId && vWithRvfc.cancelVideoFrameCallback) vWithRvfc.cancelVideoFrameCallback(vfcId);
      if (rafId) cancelAnimationFrame(rafId);
      renderer.dispose();
      rendererRef.current = null;
    };
  }, [shaderShouldRunPq, streamUrl, activeDeviceInfo?.powerPreference]);

  // Immediately re-render current GPU frame when user adjusts tone-mapping sliders (even while paused!)
  useEffect(() => {
    rendererRef.current?.redrawCurrentFrame(localTone, shaderShouldRunPq);
  }, [localTone, shaderShouldRunPq]);

  // Sync volume & playback rate
  useEffect(() => {
    const v = videoRef.current;
    if (!v) return;
    v.volume = Math.min(1, Math.max(0, volume / 100));
    v.muted = muted;
    v.playbackRate = speed;
  }, [volume, muted, speed]);

  // Periodically save watch progress
  useEffect(() => {
    const id = window.setInterval(() => {
      if (durationSec > 30 && currentTimeSec > 5) {
        const ratio = currentTimeSec / durationSec;
        fetch('/api/progress', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            filePath: item.filePath,
            position: ratio > 0.96 ? 0 : Math.floor(currentTimeSec),
            duration: Math.floor(durationSec),
            completed: ratio > 0.96,
          }),
        }).catch(() => {});
      }
    }, 5000);
    return () => window.clearInterval(id);
  }, [item.filePath, currentTimeSec, durationSec]);

  // Progressive WebVTT streaming loader (shows cues in <200ms even deep into a 3-hour MKV!)
  const streamTextSubtitle = useCallback(
    async (subIdx: number, startAtSec: number) => {
      if (subAbortRef.current) subAbortRef.current.abort();
      const ctrl = new AbortController();
      subAbortRef.current = ctrl;

      setActiveSubTrack(subIdx);
      setSubCues([]);
      showToast('Loading subtitles...');

      try {
        const url = `/api/subtitles?path=${encodeURIComponent(item.filePath)}&index=${subIdx}&start=${Math.floor(startAtSec)}`;
        const res = await fetch(url, { signal: ctrl.signal });
        if (!res.body) {
          const full = await res.text();
          setSubCues(parseWebVtt(full));
          return;
        }
        const reader = res.body.getReader();
        const decoder = new TextDecoder('utf-8');
        let acc = '';
        let lastParse = 0;

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          acc += decoder.decode(value, { stream: true });
          const now = performance.now();
          if (now - lastParse > 250) {
            lastParse = now;
            setSubCues(parseWebVtt(acc));
          }
        }
        setSubCues(parseWebVtt(acc));
        showToast('Subtitles ready');
      } catch (err: any) {
        if (err?.name !== 'AbortError') setSubCues([]);
      }
    },
    [item.filePath, showToast],
  );

  useEffect(() => {
    return () => {
      if (subAbortRef.current) subAbortRef.current.abort();
    };
  }, []);

  const togglePlay = useCallback(() => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) {
      v.play().catch(() => {});
      showToast('Play');
    } else {
      v.pause();
      showToast('Paused');
    }
  }, [showToast]);

  const seekTo = useCallback(
    (targetSec: number) => {
      const clamped = Math.max(0, Math.min(durationSec || targetSec, targetSec));
      setBuffering(true);
      setLocalTime(0);
      setStreamOffsetSec(clamped);
      // If text subtitles are active, re-stream from the new timestamp so cues appear immediately
      if (typeof activeSubTrack === 'number') {
        streamTextSubtitle(activeSubTrack, clamped);
      }
    },
    [durationSec, activeSubTrack, streamTextSubtitle],
  );

  const seekRelative = useCallback(
    (delta: number) => {
      const target = currentTimeSec + delta;
      showToast(delta > 0 ? `+${delta}s` : `${delta}s`);
      seekTo(target);
    },
    [currentTimeSec, seekTo, showToast],
  );

  const loadExternalSubtitle = useCallback(async () => {
    const extPath = await window.lumaAPI?.openSubtitleDialog();
    if (!extPath) return;
    if (burnSubIndex >= 0) {
      setStreamOffsetSec(currentTimeSec);
      setLocalTime(0);
      setBurnSubIndex(-1);
    }
    setActiveSubTrack('external');
    try {
      const res = await fetch(`/api/subtitles?external=${encodeURIComponent(extPath)}`);
      const text = await res.text();
      setSubCues(parseWebVtt(text));
      showToast('External subtitles loaded');
    } catch {
      setSubCues([]);
    }
  }, [burnSubIndex, currentTimeSec, showToast]);

  // Active subtitle cue for current playback time
  const currentSubtitleText = useMemo(() => {
    if (activeSubTrack === 'off' || subCues.length === 0) return '';
    const t = currentTimeSec - subDelaySec;
    for (let i = 0; i < subCues.length; i++) {
      const c = subCues[i];
      if (t >= c.start && t <= c.end) return c.text;
    }
    return '';
  }, [activeSubTrack, subCues, currentTimeSec, subDelaySec]);

  const currentIdx = useMemo(
    () => playlist.findIndex((p) => p.filePath === item.filePath),
    [playlist, item.filePath],
  );

  const handleExit = useCallback(() => {
    if (subAbortRef.current) subAbortRef.current.abort();
    fetch('/api/stream/stop', { method: 'POST' }).catch(() => {});
    if (isFullscreen) window.lumaAPI?.toggleFullscreen();
    onExit(currentTimeSec, durationSec);
  }, [currentTimeSec, durationSec, isFullscreen, onExit]);

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      wakeHud();
      switch (e.key) {
        case ' ':
          e.preventDefault();
          togglePlay();
          break;
        case 'ArrowRight':
          e.preventDefault();
          seekRelative(e.shiftKey ? 30 : 10);
          break;
        case 'ArrowLeft':
          e.preventDefault();
          seekRelative(e.shiftKey ? -30 : -10);
          break;
        case 'ArrowUp':
          e.preventDefault();
          setVolume((v) => {
            const next = Math.min(100, v + 5);
            showToast(`Volume ${next}%`);
            return next;
          });
          break;
        case 'ArrowDown':
          e.preventDefault();
          setVolume((v) => {
            const next = Math.max(0, v - 5);
            showToast(`Volume ${next}%`);
            return next;
          });
          break;
        case 'f':
        case 'F':
        case 'Enter':
          e.preventDefault();
          window.lumaAPI?.toggleFullscreen();
          break;
        case 'm':
        case 'M':
          e.preventDefault();
          setMuted((m) => {
            showToast(m ? 'Unmuted' : 'Muted');
            return !m;
          });
          break;
        case 'Tab':
          e.preventDefault();
          setShowStats((s) => !s);
          break;
        case 'h':
        case 'H':
          e.preventDefault();
          setPanel((p) => (p === 'tone' ? 'none' : 'tone'));
          break;
        case 'Escape':
          e.preventDefault();
          if (panel !== 'none') setPanel('none');
          else if (isFullscreen) window.lumaAPI?.toggleFullscreen();
          else handleExit();
          break;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleExit, isFullscreen, panel, seekRelative, showToast, togglePlay, wakeHud]);

  const progressPct = durationSec > 0 ? Math.min(100, (currentTimeSec / durationSec) * 100) : 0;

  return (
    <div
      className={`w-full h-full relative bg-black overflow-hidden flex flex-col justify-between ${
        hudVisible ? 'cursor-default' : 'cursor-none'
      }`}
      onMouseMove={wakeHud}
    >
      {/* Hardware-accelerated decode element (must NOT be display:none or Chromium throttles video frames behind audio!) */}
      <video
        ref={videoRef}
        src={streamUrl}
        autoPlay
        playsInline
        crossOrigin="anonymous"
        className="fixed top-0 left-0 w-2 h-2 opacity-[0.001] pointer-events-none"
        onPlay={() => setPaused(false)}
        onPause={() => setPaused(true)}
        onWaiting={() => setBuffering(true)}
        onPlaying={() => setBuffering(false)}
        onCanPlay={() => setBuffering(false)}
        onTimeUpdate={(e) => setLocalTime(e.currentTarget.currentTime)}
        onError={() => {
          if (streamMode === 'direct') {
            setStreamMode('compat');
            showToast('Switching to GPU compatibility stream...');
          }
        }}
        onEnded={() => {
          if (currentIdx >= 0 && currentIdx + 1 < playlist.length) {
            onSelectPlaylistItem(playlist[currentIdx + 1]);
          }
        }}
      />

      {/* Custom WebGL2 GLSL HDR-to-SDR Canvas */}
      <div
        className="absolute inset-0 flex items-center justify-center z-0 bg-black"
        onClick={() => {
          if (panel !== 'none') setPanel('none');
          else togglePlay();
        }}
        onDoubleClick={() => window.lumaAPI?.toggleFullscreen()}
        onWheel={(e) => {
          // Only adjust volume when scrolling directly on the open video canvas with no panels open
          if (panel !== 'none' || showStats) return;
          wakeHud();
          const delta = e.deltaY < 0 ? 5 : -5;
          setVolume((v) => {
            const next = Math.max(0, Math.min(100, v + delta));
            showToast(`Volume ${next}%`);
            return next;
          });
        }}
      >
        <canvas ref={canvasRef} className="block max-w-full max-h-full" />
      </div>

      {/* Custom Cinema Text Subtitle Overlay */}
      {currentSubtitleText && (
        <div
          className="pointer-events-none absolute left-1/2 -translate-x-1/2 z-10 max-w-[82%] text-center whitespace-pre-line font-semibold leading-snug text-white transition-all duration-150"
          style={{
            bottom: hudVisible ? '104px' : '44px',
            fontSize: `${subFontSize}px`,
            textShadow: '0 2px 6px rgba(0,0,0,0.95), 0 0 2px rgba(0,0,0,1), 1px 1px 0 rgba(0,0,0,0.9)',
          }}
        >
          {currentSubtitleText}
        </div>
      )}

      {/* Buffering Indicator */}
      {buffering && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center z-20">
          <div className="w-11 h-11 rounded-[2px] bg-[#0A0A0A] border border-[#262523] flex items-center justify-center">
            <Loader2 className="w-5 h-5 text-[#E5482E] animate-spin" />
          </div>
        </div>
      )}

      {/* Center OSD Toast */}
      {osdToast && (
        <div className="pointer-events-none absolute top-16 left-1/2 -translate-x-1/2 z-30 px-3.5 py-1 rounded-[2px] bg-[#0A0A0A] border border-[#262523] text-xs text-[#EFECE6] tabular">
          {osdToast}
        </div>
      )}

      {/* Reference Monitor GPU & HDR Telemetry HUD (Tab) */}
      {showStats && (
        <div className="absolute top-16 left-5 z-30 w-84 rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-4 text-[11px] text-[#EFECE6] space-y-2 tabular shadow-2xl">
          <div className="flex items-center justify-between border-b border-[#262523] pb-1.5">
            <span className="font-medium text-xs text-[#EFECE6]">Signal &amp; HDR Telemetry</span>
            <button onClick={() => setShowStats(false)} className="text-[#8C8880] hover:text-[#EFECE6]">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="grid grid-cols-[112px_1fr] gap-y-1">
            <span className="text-[#8C8880]">Render Device</span>
            <span className="truncate text-[#EFECE6]">{activeDeviceInfo?.name || renderDevice}</span>
            <span className="text-[#8C8880]">GPU Pipeline</span>
            <span className="truncate">{telemetry.renderer}</span>
            <span className="text-[#8C8880]">Stream Mode</span>
            <span>{streamMode === 'direct' && burnSubIndex < 0 ? 'Direct Copy (0% CPU)' : burnSubIndex >= 0 ? 'Bitmap Sub GPU Composite' : 'Hardware Compat'}</span>
            <span className="text-[#8C8880]">Source Codec</span>
            <span>{formatVideoCodec(item.video.codec, item.video.bitDepth)} {item.video.width}×{item.video.height}</span>
            <span className="text-[#8C8880]">Render FPS</span>
            <span>{telemetry.fps} fps (Canvas GLSL)</span>
            <span className="text-[#8C8880]">Input Range</span>
            <span>{item.video.hdrFormat} ({item.video.colorTransfer})</span>
            <span className="text-[#8C8880]">Scene Peak</span>
            <span className="text-[#E5482E]">{telemetry.scenePeakNits} nits (Avg {telemetry.sceneAvgNits} nits)</span>
            <span className="text-[#8C8880]">Tone Curve</span>
            <span>{localTone.algorithm} {localTone.targetPeak} nits</span>
            <span className="text-[#8C8880]">Audio Track</span>
            <span>{formatAudioBadge(item.audioTracks[audioIndex]) || 'Default'}</span>
          </div>
        </div>
      )}

      {/* TOP BAR */}
      <header
        className={`relative z-20 flex items-center justify-between px-4 py-3 bg-gradient-to-b from-black/90 via-black/50 to-transparent transition-opacity duration-200 app-drag ${
          hudVisible ? 'opacity-100' : 'opacity-0 pointer-events-none'
        }`}
      >
        <div className="flex items-center gap-3 min-w-0 app-no-drag">
          <button
            onClick={handleExit}
            className="h-8 px-3 rounded-[2px] bg-[#0A0A0A] hover:bg-[#1C1B19] border border-[#262523] text-xs font-medium text-[#EFECE6] flex items-center gap-1.5 transition-colors shrink-0"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Library
          </button>
          <div className="min-w-0">
            <div className="font-sans text-sm font-medium text-[#EFECE6] truncate drop-shadow">
              {getItemDisplayTitle(item)}
            </div>
            <div className="flex items-center gap-2.5 text-[11px] text-[#8C8880] tabular">
              <span>{item.video.width}×{item.video.height}</span>
              <span>{formatVideoCodec(item.video.codec, item.video.bitDepth)}</span>
              {item.video.isHdr && (
                <span className="px-1.5 bg-[#E5482E]/20 text-[#EFECE6] border border-[#E5482E]/40">
                  {localTone.preset === 'smart-auto' ? smartMatch.label : `${item.video.hdrFormat} ${localTone.algorithm} ${localTone.targetPeak}n`}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0 app-no-drag">
          <button
            onClick={() => setPanel((p) => (p === 'device' ? 'none' : 'device'))}
            className={`h-8 px-2.5 rounded-[2px] border text-xs font-medium flex items-center gap-1.5 transition-colors ${
              panel === 'device'
                ? 'bg-[#EFECE6] text-[#0A0A0A] border-[#EFECE6]'
                : 'bg-[#0A0A0A] hover:bg-[#1C1B19] text-[#EFECE6] border-[#262523]'
            }`}
            title="Select Video Render Device (GPU / iGPU / CPU)"
          >
            <Cpu className="w-3.5 h-3.5" />
            <span className="hidden md:inline max-w-[110px] truncate">{activeDeviceInfo?.vendor.toUpperCase() || 'GPU'}</span>
          </button>
          <button
            onClick={() => setPanel((p) => (p === 'tone' ? 'none' : 'tone'))}
            className={`h-8 px-3 rounded-[2px] border text-xs font-medium flex items-center gap-1.5 transition-colors ${
              panel === 'tone'
                ? 'bg-[#E5482E] text-[#EFECE6] border-[#E5482E]'
                : 'bg-[#0A0A0A] hover:bg-[#1C1B19] text-[#EFECE6] border-[#262523]'
            }`}
            title="Live WebGL2 HDR Tone Mapping (H)"
          >
            <Sliders className="w-3.5 h-3.5" />
            Tone Map
          </button>
          <button
            onClick={() => setShowStats((s) => !s)}
            className={`h-8 w-8 rounded-[2px] border flex items-center justify-center transition-colors ${
              showStats
                ? 'bg-[#EFECE6] text-[#0A0A0A] border-[#EFECE6]'
                : 'bg-[#0A0A0A] hover:bg-[#1C1B19] text-[#EFECE6] border-[#262523]'
            }`}
            title="GPU & HDR Telemetry (Tab)"
          >
            <Info className="w-4 h-4" />
          </button>
          {playlist.length > 1 && (
            <button
              onClick={() => setPanel((p) => (p === 'playlist' ? 'none' : 'playlist'))}
              className={`h-8 w-8 rounded-[2px] border flex items-center justify-center transition-colors ${
                panel === 'playlist'
                  ? 'bg-[#EFECE6] text-[#0A0A0A] border-[#EFECE6]'
                  : 'bg-[#0A0A0A] hover:bg-[#1C1B19] text-[#EFECE6] border-[#262523]'
              }`}
              title="Playlist"
            >
              <ListVideo className="w-4 h-4" />
            </button>
          )}

          {!isFullscreen && (
            <>
              <div className="w-px h-4 bg-[#262523] mx-1" />
              <button onClick={() => window.lumaAPI?.minimize()} className="h-8 w-8 rounded-[2px] bg-[#0A0A0A] hover:bg-[#1C1B19] flex items-center justify-center text-[#8C8880] hover:text-[#EFECE6]">
                <Minus className="w-4 h-4" />
              </button>
              <button onClick={() => window.lumaAPI?.toggleMaximize()} className="h-8 w-8 rounded-[2px] bg-[#0A0A0A] hover:bg-[#1C1B19] flex items-center justify-center text-[#8C8880] hover:text-[#EFECE6]">
                <Square className="w-3.5 h-3.5" />
              </button>
              <button onClick={() => window.lumaAPI?.close()} className="h-8 w-8 rounded-[2px] bg-[#0A0A0A] hover:bg-[#E5482E] flex items-center justify-center text-[#8C8880] hover:text-[#EFECE6]">
                <X className="w-4 h-4" />
              </button>
            </>
          )}
        </div>
      </header>

      {/* RENDER DEVICE DRAWER */}
      {panel === 'device' && (
        <aside className="absolute top-16 right-5 z-30 w-80 rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-4 shadow-2xl space-y-3">
          <div className="flex items-center justify-between pb-2.5 border-b border-[#262523]">
            <div>
              <div className="font-sans font-medium text-sm text-[#EFECE6]">Video Render Device</div>
              <div className="text-[11px] text-[#8C8880]">Choose discrete GPU, iGPU, or CPU</div>
            </div>
            <button onClick={() => setPanel('none')} className="p-1 text-[#8C8880] hover:text-[#EFECE6]">
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="space-y-1.5">
            {renderDevices.map((d) => {
              const active = renderDevice === d.id;
              return (
                <button
                  key={d.id}
                  disabled={!d.available}
                  onClick={() => {
                    setStreamOffsetSec(currentTimeSec);
                    setLocalTime(0);
                    onChangeRenderDevice(d.id);
                    showToast(`Render Device: ${d.name}`);
                    setPanel('none');
                  }}
                  className={`w-full flex items-center justify-between px-3 py-2.5 rounded-[2px] text-left text-xs border transition-colors disabled:opacity-40 ${
                    active
                      ? 'bg-[#1C1B19] text-[#EFECE6] border-[#E5482E]'
                      : 'bg-[#141413] text-[#D8D4CC] border-[#262523] hover:border-[#4D4943]'
                  }`}
                >
                  <div className="min-w-0 pr-2">
                    <div className="font-medium truncate">{d.name}</div>
                    <div className="text-[10px] text-[#8C8880] capitalize">{d.vendor} ({d.powerPreference})</div>
                  </div>
                  {active && <Check className="w-4 h-4 text-[#E5482E] shrink-0" />}
                </button>
              );
            })}
          </div>
        </aside>
      )}

      {/* LIVE HDR TONE MAPPING DRAWER */}
      {panel === 'tone' && (
        <aside className="absolute top-16 right-5 bottom-28 z-30 w-80 rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-4 overflow-y-auto shadow-2xl space-y-4">
          <div className="flex items-center justify-between pb-2.5 border-b border-[#262523]">
            <div>
              <div className="font-sans font-medium text-sm text-[#EFECE6]">Live WebGL2 HDR Tuner</div>
              <div className="text-[11px] text-[#8C8880]">Real-time GLSL shader calibration</div>
            </div>
            <button onClick={() => setPanel('none')} className="p-1 text-[#8C8880] hover:text-[#EFECE6]">
              <X className="w-4 h-4" />
            </button>
          </div>

          <button
            onClick={() => applyTonePatch(smartMatch.settings, `Smart Auto: ${smartMatch.label}`)}
            className={`w-full px-3 py-2 rounded-[2px] text-left text-xs font-medium border flex items-center justify-between transition-colors ${
              localTone.preset === 'smart-auto'
                ? 'bg-[#1C1B19] text-[#EFECE6] border-[#E5482E]'
                : 'bg-[#141413] text-[#D8D4CC] border-[#262523] hover:border-[#4D4943]'
            }`}
          >
            <span className="flex items-center gap-2">
              <Sparkles className="w-3.5 h-3.5 text-[#E5482E]" />
              Smart Auto ({smartMatch.label})
            </span>
            {localTone.preset === 'smart-auto' && <Check className="w-3.5 h-3.5 text-[#E5482E]" />}
          </button>

          <div className="grid grid-cols-2 gap-1.5">
            {TONE_MAPPING_PRESETS.map((p) => {
              const active = localTone.preset === p.id;
              return (
                <button
                  key={p.id}
                  onClick={() => applyTonePatch(p.settings, `Preset: ${p.name}`)}
                  className={`px-2.5 py-2 rounded-[2px] text-left text-xs font-medium border transition-colors ${
                    active
                      ? 'bg-[#1C1B19] text-[#EFECE6] border-[#E5482E]'
                      : 'bg-[#141413] text-[#D8D4CC] border-[#262523] hover:border-[#4D4943]'
                  }`}
                >
                  {p.name}
                </button>
              );
            })}
          </div>

          <div className="space-y-1.5">
            <label className="text-[11px] text-[#8C8880]">Tone-mapping curve</label>
            <select
              value={localTone.algorithm}
              onChange={(e) =>
                applyTonePatch(
                  { preset: 'custom', algorithm: e.target.value as ToneMappingSettings['algorithm'] },
                  `Curve: ${e.target.value}`,
                )
              }
              className="w-full h-8 px-2.5 rounded-[2px] bg-[#141413] border border-[#262523] text-xs text-[#EFECE6] focus:outline-none focus:border-[#E5482E]"
            >
              {ALGORITHMS.map((a) => (
                <option key={a.id} value={a.id} className="bg-[#141413]">
                  {a.label}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1">
            <div className="flex justify-between text-[11px] tabular">
              <span className="text-[#8C8880]">Display target peak</span>
              <span className="text-[#EFECE6]">{localTone.targetPeak} nits</span>
            </div>
            <input
              type="range"
              min={100}
              max={450}
              step={5}
              value={localTone.targetPeak}
              onChange={(e) => applyTonePatch({ preset: 'custom', targetPeak: Number(e.target.value) })}
              className="w-full luma-slider"
            />
          </div>

          <label className="flex items-center justify-between py-2 px-2.5 rounded-[2px] bg-[#141413] border border-[#262523] cursor-pointer">
            <div>
              <div className="text-xs font-medium text-[#EFECE6]">Dynamic peak detection</div>
              <div className="text-[10px] text-[#8C8880]">Real-time 98th-percentile PQ nits</div>
            </div>
            <input
              type="checkbox"
              checked={localTone.computePeak}
              onChange={(e) => applyTonePatch({ preset: 'custom', computePeak: e.target.checked })}
              className="accent-[#E5482E] w-4 h-4"
            />
          </label>

          <div className="space-y-1">
            <div className="flex justify-between text-[11px] tabular">
              <span className="text-[#8C8880]">Contrast recovery</span>
              <span className="text-[#EFECE6]">{localTone.contrastRecovery.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={localTone.contrastRecovery}
              onChange={(e) => applyTonePatch({ preset: 'custom', contrastRecovery: Number(e.target.value) })}
              className="w-full luma-slider"
            />
          </div>

          <div className="space-y-1.5">
            <label className="text-[11px] text-[#8C8880]">Gamut mapping</label>
            <div className="grid grid-cols-2 gap-1.5">
              {GAMUT_MODES.map((g) => (
                <button
                  key={g}
                  onClick={() => applyTonePatch({ preset: 'custom', gamutMapping: g })}
                  className={`py-1.5 rounded-[2px] text-[11px] capitalize border ${
                    localTone.gamutMapping === g
                      ? 'bg-[#1C1B19] text-[#EFECE6] border-[#E5482E]'
                      : 'bg-[#141413] text-[#8C8880] border-[#262523] hover:text-[#EFECE6]'
                  }`}
                >
                  {g}
                </button>
              ))}
            </div>
          </div>

          <div className="pt-3 border-t border-[#262523] space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium text-[#EFECE6]">Picture balance</span>
              <button
                onClick={() => applyTonePatch({ brightness: 0, contrast: 0, gamma: 0, saturation: 0 }, 'Picture Reset')}
                className="text-[11px] text-[#E5482E] hover:underline flex items-center gap-1"
              >
                <RotateCcw className="w-3 h-3" />
                Reset
              </button>
            </div>
            {(
              [
                ['brightness', 'Brightness'],
                ['contrast', 'Contrast'],
                ['gamma', 'Gamma'],
                ['saturation', 'Saturation'],
              ] as const
            ).map(([key, label]) => (
              <div key={key} className="space-y-0.5">
                <div className="flex justify-between text-[11px] tabular">
                  <span className="text-[#8C8880]">{label}</span>
                  <span className="text-[#EFECE6]">{localTone[key]}</span>
                </div>
                <input
                  type="range"
                  min={-25}
                  max={25}
                  step={1}
                  value={localTone[key]}
                  onChange={(e) => applyTonePatch({ preset: 'custom', [key]: Number(e.target.value) })}
                  className="w-full luma-slider"
                />
              </div>
            ))}
          </div>
        </aside>
      )}

      {panel === 'playlist' && (
        <aside className="absolute top-16 right-5 bottom-28 z-30 w-80 rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-4 flex flex-col shadow-2xl">
          <div className="flex items-center justify-between pb-3 border-b border-[#262523]">
            <span className="font-sans font-medium text-sm text-[#EFECE6]">Up Next ({playlist.length})</span>
            <button onClick={() => setPanel('none')} className="p-1 text-[#8C8880] hover:text-[#EFECE6]">
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="flex-1 overflow-y-auto mt-2 divide-y divide-[#1D1C1A]">
            {playlist.map((entry) => {
              const active = entry.filePath === item.filePath;
              return (
                <button
                  key={entry.filePath}
                  onClick={() => onSelectPlaylistItem(entry)}
                  className={`w-full px-2.5 py-2.5 text-left transition-colors ${
                    active
                      ? 'bg-[#1C1B19] text-[#EFECE6] border-l-2 border-[#E5482E]'
                      : 'hover:bg-[#141413] text-[#D8D4CC]'
                  }`}
                >
                  <div className="text-xs font-medium truncate">{entry.title}</div>
                  {entry.subtitle && <div className="text-[10px] text-[#8C8880] mt-0.5 tabular">{entry.subtitle}</div>}
                </button>
              );
            })}
          </div>
        </aside>
      )}

      {/* BOTTOM CINEMA DOCK */}
      <footer
        className={`relative z-20 px-5 pt-10 pb-4 bg-gradient-to-t from-black/95 via-black/70 to-transparent transition-opacity duration-200 ${
          hudVisible ? 'opacity-100' : 'opacity-0 pointer-events-none'
        }`}
      >
        {panel === 'audio' && (
          <div className="absolute bottom-24 right-24 w-72 rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-3 shadow-2xl space-y-1">
            <div className="text-xs font-medium text-[#EFECE6] px-2 pb-1.5 border-b border-[#262523]">Audio tracks</div>
            <div className="max-h-56 overflow-y-auto space-y-0.5 pt-1">
              {item.audioTracks.map((t, idx) => (
                <button
                  key={t.index}
                  onClick={() => {
                    setStreamOffsetSec(currentTimeSec);
                    setLocalTime(0);
                    setAudioIndex(idx);
                    showToast(`Audio: ${t.title || t.language.toUpperCase()}`);
                    setPanel('none');
                  }}
                  className={`w-full flex items-center justify-between px-2.5 py-2 rounded-[2px] text-xs text-left ${
                    audioIndex === idx ? 'bg-[#1C1B19] text-[#EFECE6]' : 'hover:bg-[#141413] text-[#D8D4CC]'
                  }`}
                >
                  <div className="min-w-0 pr-2">
                    <div className="truncate font-medium">
                      {t.title || `${t.language.toUpperCase()} Track ${t.index}`}
                    </div>
                    <div className="text-[10px] text-[#8C8880] tabular">{formatAudioBadge(t)}</div>
                  </div>
                  {audioIndex === idx && <Check className="w-3.5 h-3.5 shrink-0 text-[#E5482E]" />}
                </button>
              ))}
            </div>
          </div>
        )}

        {panel === 'sub' && (
          <div className="absolute bottom-24 right-16 w-80 rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-3 shadow-2xl space-y-2">
            <div className="flex items-center justify-between px-2 pb-1.5 border-b border-[#262523]">
              <span className="text-xs font-medium text-[#EFECE6]">Subtitles</span>
              <button onClick={loadExternalSubtitle} className="text-[11px] text-[#E5482E] hover:underline flex items-center gap-1">
                <FolderOpen className="w-3 h-3" />
                Load file
              </button>
            </div>
            <div className="max-h-52 overflow-y-auto space-y-0.5">
              <button
                onClick={() => {
                  if (subAbortRef.current) subAbortRef.current.abort();
                  setActiveSubTrack('off');
                  setSubCues([]);
                  if (burnSubIndex >= 0) {
                    setStreamOffsetSec(currentTimeSec);
                    setLocalTime(0);
                    setBurnSubIndex(-1);
                  }
                  showToast('Subtitles Off');
                  setPanel('none');
                }}
                className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[2px] text-xs ${
                  activeSubTrack === 'off' && burnSubIndex < 0 ? 'bg-[#1C1B19] text-[#EFECE6]' : 'hover:bg-[#141413] text-[#D8D4CC]'
                }`}
              >
                <span>Off</span>
                {activeSubTrack === 'off' && burnSubIndex < 0 && <Check className="w-3.5 h-3.5 text-[#E5482E]" />}
              </button>
              {item.subtitleTracks.map((t, idx) => {
                const isBitmap = BITMAP_SUB_CODECS.has(t.codec.toLowerCase());
                const selected = isBitmap ? burnSubIndex === idx : activeSubTrack === idx;
                return (
                  <button
                    key={t.index}
                    onClick={() => {
                      if (isBitmap) {
                        if (subAbortRef.current) subAbortRef.current.abort();
                        setActiveSubTrack('off');
                        setSubCues([]);
                        setStreamOffsetSec(currentTimeSec);
                        setLocalTime(0);
                        setBurnSubIndex(idx);
                        showToast(`Bitmap Sub: ${t.title || t.language.toUpperCase()}`);
                      } else {
                        if (burnSubIndex >= 0) {
                          setStreamOffsetSec(currentTimeSec);
                          setLocalTime(0);
                          setBurnSubIndex(-1);
                        }
                        streamTextSubtitle(idx, currentTimeSec);
                      }
                      setPanel('none');
                    }}
                    className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[2px] text-xs text-left ${
                      selected ? 'bg-[#1C1B19] text-[#EFECE6]' : 'hover:bg-[#141413] text-[#D8D4CC]'
                    }`}
                  >
                    <div className="min-w-0 pr-2">
                      <div className="truncate font-medium">
                        {t.title || `${t.language.toUpperCase()} #${t.index}`}
                      </div>
                      <div className="text-[10px] text-[#8C8880]">
                        {formatSubCodec(t.codec)} {isBitmap ? '(Aspect-locked bitmap)' : '(Instant text)'}
                      </div>
                    </div>
                    {selected && <Check className="w-3.5 h-3.5 shrink-0 text-[#E5482E]" />}
                  </button>
                );
              })}
            </div>
            <div className="pt-2 border-t border-[#262523] space-y-1.5 text-[11px] px-1">
              <div className="flex items-center justify-between">
                <span className="text-[#8C8880]">Sync delay</span>
                <div className="flex items-center gap-1.5 tabular">
                  <button onClick={() => setSubDelaySec((d) => Math.round((d - 0.1) * 10) / 10)} className="px-2 py-0.5 rounded-[2px] bg-[#141413] border border-[#262523] hover:border-[#4D4943]">-100ms</button>
                  <span className="w-12 text-center text-[#EFECE6]">{Math.round(subDelaySec * 1000)}ms</span>
                  <button onClick={() => setSubDelaySec((d) => Math.round((d + 0.1) * 10) / 10)} className="px-2 py-0.5 rounded-[2px] bg-[#141413] border border-[#262523] hover:border-[#4D4943]">+100ms</button>
                </div>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#8C8880]">Font size</span>
                <div className="flex items-center gap-1.5 tabular">
                  <button onClick={() => setSubFontSize((s) => Math.max(18, s - 2))} className="px-2 py-0.5 rounded-[2px] bg-[#141413] border border-[#262523] hover:border-[#4D4943]">A-</button>
                  <span className="w-12 text-center text-[#EFECE6]">{subFontSize}px</span>
                  <button onClick={() => setSubFontSize((s) => Math.min(48, s + 2))} className="px-2 py-0.5 rounded-[2px] bg-[#141413] border border-[#262523] hover:border-[#4D4943]">A+</button>
                </div>
              </div>
            </div>
          </div>
        )}

        {panel === 'speed' && (
          <div className="absolute bottom-24 right-32 w-36 rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-2 shadow-2xl space-y-0.5">
            {SPEEDS.map((sp) => (
              <button
                key={sp}
                onClick={() => {
                  setSpeed(sp);
                  showToast(`Speed ${sp}x`);
                  setPanel('none');
                }}
                className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[2px] text-xs tabular ${
                  Math.abs(speed - sp) < 0.01 ? 'bg-[#1C1B19] text-[#EFECE6]' : 'hover:bg-[#141413] text-[#D8D4CC]'
                }`}
              >
                <span>{sp.toFixed(2).replace(/\.00$/, '.0')}x</span>
                {Math.abs(speed - sp) < 0.01 && <Check className="w-3.5 h-3.5 text-[#E5482E]" />}
              </button>
            ))}
          </div>
        )}

        {/* Precision Scrub Timeline */}
        <div
          className="relative h-5 flex items-center cursor-pointer group"
          onClick={(e) => {
            if (!durationSec) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            seekTo(ratio * durationSec);
          }}
          onMouseMove={(e) => {
            if (!durationSec) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            setHoverTime({ x: e.clientX - rect.left, time: ratio * durationSec });
          }}
          onMouseLeave={() => setHoverTime(null)}
        >
          {hoverTime && (
            <div
              className="pointer-events-none absolute -top-7 -translate-x-1/2 px-2 py-0.5 rounded-[2px] bg-[#0F0F0E] border border-[#262523] text-[11px] text-[#EFECE6] tabular"
              style={{ left: `${hoverTime.x}px` }}
            >
              {formatTimecode(hoverTime.time)}
            </div>
          )}
          <div className="w-full h-1 group-hover:h-1.5 bg-white/20 overflow-hidden transition-all relative">
            <div className="h-full bg-[#E5482E]" style={{ width: `${progressPct}%` }} />
          </div>
        </div>

        {/* Transport & Controls Row */}
        <div className="flex items-center justify-between gap-4 mt-2.5">
          <div className="flex items-center gap-2">
            <button
              onClick={togglePlay}
              className="w-9 h-9 rounded-[2px] bg-[#E5482E] hover:bg-[#ef563d] text-[#EFECE6] flex items-center justify-center transition-colors"
              title="Play / Pause (Space)"
            >
              {paused ? <Play className="w-4 h-4 fill-current ml-0.5" /> : <Pause className="w-4 h-4 fill-current" />}
            </button>

            {playlist.length > 1 && (
              <>
                <button
                  disabled={currentIdx <= 0}
                  onClick={() => onSelectPlaylistItem(playlist[currentIdx - 1])}
                  className="p-2 rounded-[2px] hover:bg-[#1C1B19] text-[#EFECE6] disabled:opacity-30"
                >
                  <SkipBack className="w-4 h-4" />
                </button>
                <button
                  disabled={currentIdx < 0 || currentIdx >= playlist.length - 1}
                  onClick={() => onSelectPlaylistItem(playlist[currentIdx + 1])}
                  className="p-2 rounded-[2px] hover:bg-[#1C1B19] text-[#EFECE6] disabled:opacity-30"
                >
                  <SkipForward className="w-4 h-4" />
                </button>
              </>
            )}

            <div className="flex items-center gap-2 ml-1">
              <button onClick={() => setMuted((m) => !m)} className="p-1.5 rounded-[2px] hover:bg-[#1C1B19] text-[#EFECE6]">
                {muted || volume === 0 ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
              </button>
              <input
                type="range"
                min={0}
                max={100}
                value={muted ? 0 : volume}
                onChange={(e) => {
                  setMuted(false);
                  setVolume(Number(e.target.value));
                }}
                className="w-20 luma-slider"
              />
            </div>

            <div className="ml-2 text-xs text-[#EFECE6] tabular">
              {formatTimecode(currentTimeSec)} <span className="text-[#66635D]">/</span> {formatTimecode(durationSec)}
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button onClick={() => setPanel((p) => (p === 'speed' ? 'none' : 'speed'))} className="h-8 px-2.5 rounded-[2px] hover:bg-[#1C1B19] text-xs text-[#EFECE6] tabular">
              {speed}x
            </button>
            <button
              onClick={() => setPanel((p) => (p === 'audio' ? 'none' : 'audio'))}
              className={`h-8 px-2.5 rounded-[2px] flex items-center gap-1.5 text-xs ${
                panel === 'audio' ? 'bg-[#1C1B19] text-[#E5482E]' : 'hover:bg-[#1C1B19] text-[#EFECE6]'
              }`}
            >
              <AudioLines className="w-4 h-4" />
              <span className="hidden sm:inline">Audio</span>
            </button>
            <button
              onClick={() => setPanel((p) => (p === 'sub' ? 'none' : 'sub'))}
              className={`h-8 px-2.5 rounded-[2px] flex items-center gap-1.5 text-xs ${
                panel === 'sub' ? 'bg-[#1C1B19] text-[#E5482E]' : 'hover:bg-[#1C1B19] text-[#EFECE6]'
              }`}
            >
              <Subtitles className="w-4 h-4" />
              <span className="hidden sm:inline">Subs</span>
            </button>
            <button onClick={() => window.lumaAPI?.toggleFullscreen()} className="h-8 w-8 rounded-[2px] hover:bg-[#1C1B19] flex items-center justify-center text-[#EFECE6]">
              {isFullscreen ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
};
