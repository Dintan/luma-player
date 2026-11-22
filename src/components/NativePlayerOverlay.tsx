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
  NativePlayerState,
  PlaylistEntry,
  RenderDeviceId,
  RenderDeviceInfo,
  TONE_MAPPING_PRESETS,
  ToneMappingSettings,
} from '../types/media';
import { getSmartToneMappingForMedia } from '../engine/hdrToneMapper';
import { formatSubCodec, formatTimecode, formatVideoCodec, getItemDisplayTitle } from '../utils/format';

interface NativePlayerOverlayProps {
  state: NativePlayerState;
  renderDevice: RenderDeviceId;
  renderDevices: RenderDeviceInfo[];
  isFullscreen: boolean;
  onChangeRenderDevice: (device: RenderDeviceId) => void;
}

type ActivePanel = 'none' | 'tone' | 'audio' | 'sub' | 'playlist' | 'speed' | 'device';

const ALGORITHMS: Array<{ id: ToneMappingSettings['algorithm']; label: string }> = [
  { id: 'bt.2446a', label: 'ITU-R BT.2446a (Broadcast Y′CbCr)' },
  { id: 'bt.2390', label: 'ITU-R BT.2390 (ICtCp Hermite EETF)' },
  { id: 'st2094-40', label: 'SMPTE ST 2094-40 (HDR10+ Dynamic Bezier)' },
  { id: 'st2094-10', label: 'SMPTE ST 2094-10 (Dolby Dynamic Bezier)' },
  { id: 'spline', label: 'Spline (Monotonic Cubic PQ)' },
  { id: 'hable', label: 'Hable Filmic (Two-Shoulder Algebraic)' },
  { id: 'reinhard', label: 'Reinhard (SIGGRAPH 2002 Zone System)' },
  { id: 'mobius', label: 'Möbius (Rational Linear-Knee)' },
];

const GAMUT_MODES: Array<{ id: ToneMappingSettings['gamutMapping']; label: string; desc: string }> = [
  { id: 'perceptual', label: 'Perceptual', desc: 'IPT / JzAzBz hue-preserving' },
  { id: 'softclip', label: 'Softclip', desc: 'Smooth chromaticity knee' },
  { id: 'darken', label: 'Darken', desc: 'Preserve deep BT.2020 chroma' },
  { id: 'highlight', label: 'Highlight', desc: 'Desaturate speculars to D65' },
  { id: 'relative', label: 'Relative', desc: 'Constant-hue colorimetric' },
  { id: 'absolute', label: 'Absolute', desc: 'Hard colorimetric bound' },
];
const SPEEDS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0];

export const NativePlayerOverlay: React.FC<NativePlayerOverlayProps> = ({
  state,
  renderDevice,
  renderDevices,
  isFullscreen,
  onChangeRenderDevice,
}) => {
  const [hudVisible, setHudVisible] = useState(true);
  const [panel, setPanel] = useState<ActivePanel>('none');
  const [showStats, setShowStats] = useState(false);
  const [osdToast, setOsdToast] = useState<string | null>(null);
  const [hoverTime, setHoverTime] = useState<{ x: number; time: number } | null>(null);
  const hideTimerRef = useRef<number | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const showToast = useCallback((msg: string) => {
    setOsdToast(msg);
    if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
    toastTimerRef.current = window.setTimeout(() => setOsdToast(null), 1500);
  }, []);

  const wakeHud = useCallback(() => {
    setHudVisible(true);
    if (hideTimerRef.current) window.clearTimeout(hideTimerRef.current);
    if (!state.paused && panel === 'none') {
      hideTimerRef.current = window.setTimeout(() => setHudVisible(false), 2600);
    }
  }, [state.paused, panel]);

  useEffect(() => {
    if (state.paused || panel !== 'none') {
      setHudVisible(true);
      if (hideTimerRef.current) window.clearTimeout(hideTimerRef.current);
    } else {
      wakeHud();
    }
  }, [state.paused, panel, wakeHud]);

  const cmd = useCallback((args: Array<string | number>) => {
    window.lumaAPI?.nativeCommand(args);
  }, []);

  const applyTonePatch = useCallback(
    (patch: Partial<ToneMappingSettings>, msg?: string) => {
      window.lumaAPI?.nativeSetToneMapping(patch);
      if (msg) showToast(msg);
    },
    [showToast],
  );

  const smartMatch = useMemo(
    () => (state.item ? getSmartToneMappingForMedia(state.item) : null),
    [state.item],
  );

  const audioTracks = useMemo(() => state.tracks.filter((t) => t.type === 'audio'), [state.tracks]);
  const subTracks = useMemo(() => state.tracks.filter((t) => t.type === 'sub'), [state.tracks]);
  const currentIdx = useMemo(
    () => state.playlist.findIndex((p) => p.filePath === state.filePath),
    [state.playlist, state.filePath],
  );

  const activeDeviceInfo = useMemo(
    () => renderDevices.find((d) => d.id === renderDevice) || renderDevices[0],
    [renderDevices, renderDevice],
  );

  const playEntry = useCallback(
    (entry: PlaylistEntry) => {
      window.lumaAPI?.nativePlay({
        filePath: entry.filePath,
        startTimeSec: 0,
        playlist: state.playlist,
        item: entry.item || null,
      });
    },
    [state.playlist],
  );

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
      wakeHud();
      switch (e.key) {
        case ' ':
          e.preventDefault();
          cmd(['cycle', 'pause']);
          showToast(state.paused ? 'Play' : 'Paused');
          break;
        case 'ArrowRight':
          e.preventDefault();
          cmd(['seek', e.shiftKey ? 30 : 5, 'relative']);
          showToast(e.shiftKey ? '+30s' : '+5s');
          break;
        case 'ArrowLeft':
          e.preventDefault();
          cmd(['seek', e.shiftKey ? -30 : -5, 'relative']);
          showToast(e.shiftKey ? '-30s' : '-5s');
          break;
        case 'ArrowUp':
          e.preventDefault();
          cmd(['add', 'volume', 5]);
          showToast(`Volume ${Math.min(150, state.volume + 5)}%`);
          break;
        case 'ArrowDown':
          e.preventDefault();
          cmd(['add', 'volume', -5]);
          showToast(`Volume ${Math.max(0, state.volume - 5)}%`);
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
          cmd(['cycle', 'mute']);
          showToast(state.muted ? 'Unmuted' : 'Muted');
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
        case 's':
        case 'S':
          e.preventDefault();
          cmd(['cycle', 'sub']);
          showToast('Cycled Subtitles');
          break;
        case 'a':
        case 'A':
          e.preventDefault();
          cmd(['cycle', 'audio']);
          showToast('Cycled Audio');
          break;
        case '.':
          e.preventDefault();
          cmd(['frame-step']);
          showToast('Frame +1');
          break;
        case ',':
          e.preventDefault();
          cmd(['frame-back-step']);
          showToast('Frame -1');
          break;
        case 'Escape':
          e.preventDefault();
          if (panel !== 'none') setPanel('none');
          else if (isFullscreen) window.lumaAPI?.toggleFullscreen();
          else window.lumaAPI?.nativeStop();
          break;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [cmd, isFullscreen, panel, showToast, state.muted, state.paused, state.volume, wakeHud]);

  const progressPct = state.duration > 0 ? Math.min(100, (state.timePos / state.duration) * 100) : 0;
  const displayTitle = state.item
    ? getItemDisplayTitle(state.item)
    : state.filePath
      ? state.filePath.split(/[\\/]/).pop() || 'Luma'
      : 'Luma';

  const isHdrSignal =
    state.item?.video.isHdr ||
    state.telemetry.colorGamma === 'pq' ||
    state.telemetry.colorGamma === 'hlg' ||
    state.telemetry.colorPrimaries === 'bt.2020' ||
    state.telemetry.sigPeak > 1.2;

  return (
    <div
      className={`fixed inset-0 w-screen h-screen overflow-hidden flex flex-col justify-between ${
        hudVisible ? 'cursor-default' : 'cursor-none'
      }`}
      onMouseMove={wakeHud}
    >
      {/* Transparent Native Video Click / Wheel Canvas */}
      <div
        className="absolute inset-0 z-0"
        onClick={() => {
          if (panel !== 'none') setPanel('none');
          else {
            cmd(['cycle', 'pause']);
            showToast(state.paused ? 'Play' : 'Paused');
          }
        }}
        onDoubleClick={() => window.lumaAPI?.toggleFullscreen()}
        onWheel={(e) => {
          if (panel !== 'none' || showStats) return;
          wakeHud();
          const delta = e.deltaY < 0 ? 5 : -5;
          cmd(['add', 'volume', delta]);
          showToast(`Volume ${Math.max(0, Math.min(150, state.volume + delta))}%`);
        }}
      />

      {state.buffering && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center z-20">
          <div className="w-11 h-11 rounded-[2px] bg-[#0A0A0A] border border-[#262523] flex items-center justify-center">
            <Loader2 className="w-5 h-5 text-[#E5482E] animate-spin" />
          </div>
        </div>
      )}

      {osdToast && (
        <div className="pointer-events-none absolute top-16 left-1/2 -translate-x-1/2 z-30 px-3.5 py-1 rounded-[2px] bg-[#0A0A0A] border border-[#262523] text-xs text-[#EFECE6] tabular">
          {osdToast}
        </div>
      )}

      {/* Native D3D11 + libplacebo Telemetry HUD (Tab) */}
      {showStats && (
        <div className="absolute top-16 left-5 z-30 w-[21rem] max-w-[calc(100vw-2.5rem)] max-h-[calc(100vh-10rem)] overflow-y-auto rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-4 text-[11px] text-[#EFECE6] space-y-2 tabular shadow-2xl">
          <div className="flex items-center justify-between border-b border-[#262523] pb-1.5">
            <span className="font-medium text-xs text-[#EFECE6]">Native D3D11 &amp; libplacebo Telemetry</span>
            <button onClick={() => setShowStats(false)} className="text-[#8C8880] hover:text-[#EFECE6]">
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
          <div className="grid grid-cols-[112px_1fr] gap-y-1">
            <span className="text-[#8C8880]">Pipeline</span>
            <span>{state.telemetry.vo} · 16-bit float</span>
            <span className="text-[#8C8880]">HW Decoder</span>
            <span>{state.telemetry.hwdec || 'd3d11va'} · {state.telemetry.pixelFormat || 'p010'}</span>
            <span className="text-[#8C8880]">Source Codec</span>
            <span>{state.telemetry.videoCodec} · {state.telemetry.width}×{state.telemetry.height}</span>
            <span className="text-[#8C8880]">Render FPS</span>
            <span>{state.telemetry.fps} fps (Dropped {state.telemetry.droppedFrames})</span>
            <span className="text-[#8C8880]">Color Input</span>
            <span>{state.telemetry.colorPrimaries || 'bt.709'} / {state.telemetry.colorGamma || 'sdr'}</span>
            <span className="text-[#8C8880]">Signal Peak</span>
            <span className="text-[#E5482E]">
              {state.telemetry.sigPeak ? `${Math.round(state.telemetry.sigPeak * 203)} nits` : 'SDR'}
            </span>
            <span className="text-[#8C8880]">Tone Map</span>
            <span>{state.toneMapping.algorithm} · {state.toneMapping.targetPeak} nits</span>
            <span className="text-[#8C8880]">Audio Output</span>
            <span>
              {state.audioExclusive ? 'WASAPI Exclusive (Bitstream)' : 'WASAPI Shared'} · {state.telemetry.audioCodec || '—'} ({state.telemetry.channels}ch)
            </span>
          </div>
        </div>
      )}

      {/* TOP BAR (native Win32 DWM drag in windowed mode) */}
      <header
        onMouseDown={(e) => {
          if (e.button !== 0 || isFullscreen) return;
          if ((e.target as HTMLElement).closest('button, input, select, a')) return;
          window.lumaAPI?.dragStart();
        }}
        onDoubleClick={(e) => {
          if ((e.target as HTMLElement).closest('button, input, select, a')) return;
          window.lumaAPI?.toggleMaximize();
        }}
        className={`relative z-20 flex items-center justify-between px-4 pt-3 pb-7 bg-gradient-to-b from-black/95 via-black/80 to-transparent transition-opacity duration-200 ${
          hudVisible ? 'opacity-100' : 'opacity-0 pointer-events-none'
        }`}
      >
        <div className="flex items-center gap-3 min-w-0">
          <button
            onClick={() => window.lumaAPI?.nativeStop()}
            className="h-8 px-3 rounded-[2px] bg-[#0A0A0A] hover:bg-[#1C1B19] border border-[#262523] text-xs font-medium text-[#EFECE6] flex items-center gap-1.5 transition-colors shrink-0"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Library
          </button>
          <div className="min-w-0 drop-shadow-[0_1px_3px_rgba(0,0,0,0.95)]">
            <div className="font-sans text-sm font-medium text-[#EFECE6] truncate">{displayTitle}</div>
            <div className="flex items-center gap-2.5 text-[11px] text-[#D8D4CC] tabular">
              {state.telemetry.width > 0 && <span>{state.telemetry.width}×{state.telemetry.height}</span>}
              {state.item && <span>{formatVideoCodec(state.item.video.codec, state.item.video.bitDepth)}</span>}
              {isHdrSignal && (
                <span className="px-1.5 bg-[#2A1410] text-[#EFECE6] border border-[#E5482E]/70">
                  {state.item?.video.hdrFormat || 'HDR'} · {state.toneMapping.algorithm} {state.toneMapping.targetPeak}n
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            onClick={() => setPanel((p) => (p === 'device' ? 'none' : 'device'))}
            className={`h-8 px-2.5 rounded-[2px] border text-xs font-medium flex items-center gap-1.5 transition-colors ${
              panel === 'device'
                ? 'bg-[#EFECE6] text-[#0A0A0A] border-[#EFECE6]'
                : 'bg-[#0A0A0A] hover:bg-[#1C1B19] text-[#EFECE6] border-[#262523]'
            }`}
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
            title="Live libplacebo HDR Tone Mapping (H)"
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
            title="Signal Telemetry (Tab)"
          >
            <Info className="w-4 h-4" />
          </button>
          {state.playlist.length > 1 && (
            <button
              onClick={() => setPanel((p) => (p === 'playlist' ? 'none' : 'playlist'))}
              className={`h-8 w-8 rounded-[2px] border flex items-center justify-center transition-colors ${
                panel === 'playlist'
                  ? 'bg-[#EFECE6] text-[#0A0A0A] border-[#EFECE6]'
                  : 'bg-[#0A0A0A] hover:bg-[#1C1B19] text-[#EFECE6] border-[#262523]'
              }`}
              title="Up Next"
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
        <aside className="absolute top-16 right-5 z-30 w-80 max-w-[calc(100vw-2.5rem)] max-h-[calc(100vh-10rem)] overflow-y-auto rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-4 shadow-2xl space-y-3">
          <div className="flex items-center justify-between pb-2.5 border-b border-[#262523]">
            <div>
              <div className="font-sans font-medium text-sm text-[#EFECE6]">Hardware Decoder</div>
              <div className="text-[11px] text-[#8C8880]">D3D11VA P010 GPU or CPU</div>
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
                    onChangeRenderDevice(d.id);
                    window.lumaAPI?.nativeSetRenderDevice(d.id);
                    showToast(`Decoder: ${d.name}`);
                    setPanel('none');
                  }}
                  className={`w-full flex items-center justify-between px-3 py-2.5 rounded-[2px] text-left text-xs border transition-colors disabled:opacity-40 ${
                    active ? 'bg-[#1C1B19] text-[#EFECE6] border-[#E5482E]' : 'bg-[#141413] text-[#D8D4CC] border-[#262523] hover:border-[#4D4943]'
                  }`}
                >
                  <div className="min-w-0 pr-2">
                    <div className="font-medium truncate">{d.name}</div>
                    <div className="text-[10px] text-[#8C8880] capitalize">{d.vendor}</div>
                  </div>
                  {active && <Check className="w-4 h-4 text-[#E5482E] shrink-0" />}
                </button>
              );
            })}
          </div>
        </aside>
      )}

      {/* LIVE LIBPLACEBO HDR TONE MAPPING DRAWER */}
      {panel === 'tone' && (
        <aside className="absolute top-16 right-5 bottom-28 z-30 w-80 max-w-[calc(100vw-2.5rem)] rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-4 overflow-y-auto shadow-2xl space-y-4">
          <div className="flex items-center justify-between pb-2.5 border-b border-[#262523]">
            <div>
              <div className="font-sans font-medium text-sm text-[#EFECE6]">Live libplacebo HDR Tuner</div>
              <div className="text-[11px] text-[#8C8880]">16-bit float linear light pipeline</div>
            </div>
            <button onClick={() => setPanel('none')} className="p-1 text-[#8C8880] hover:text-[#EFECE6]">
              <X className="w-4 h-4" />
            </button>
          </div>

          {smartMatch && (
            <button
              onClick={() => applyTonePatch(smartMatch.settings, `Smart Auto: ${smartMatch.label}`)}
              className={`w-full px-3 py-2 rounded-[2px] text-left text-xs font-medium border flex items-center justify-between transition-colors ${
                state.toneMapping.preset === 'smart-auto'
                  ? 'bg-[#1C1B19] text-[#EFECE6] border-[#E5482E]'
                  : 'bg-[#141413] text-[#D8D4CC] border-[#262523] hover:border-[#4D4943]'
              }`}
            >
              <span className="flex items-center gap-2">
                <Sparkles className="w-3.5 h-3.5 text-[#E5482E]" />
                Smart Auto ({smartMatch.label})
              </span>
              {state.toneMapping.preset === 'smart-auto' && <Check className="w-3.5 h-3.5 text-[#E5482E]" />}
            </button>
          )}

          <div className="grid grid-cols-2 gap-1.5">
            {TONE_MAPPING_PRESETS.map((p) => {
              const active = state.toneMapping.preset === p.id;
              return (
                <button
                  key={p.id}
                  onClick={() => applyTonePatch(p.settings, `Preset: ${p.name}`)}
                  className={`px-2.5 py-2 rounded-[2px] text-left text-xs font-medium border transition-colors ${
                    active ? 'bg-[#1C1B19] text-[#EFECE6] border-[#E5482E]' : 'bg-[#141413] text-[#D8D4CC] border-[#262523] hover:border-[#4D4943]'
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
              value={state.toneMapping.algorithm}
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
              <span className="text-[#EFECE6]">{state.toneMapping.targetPeak} nits</span>
            </div>
            <input
              type="range"
              min={100}
              max={450}
              step={5}
              value={state.toneMapping.targetPeak}
              onChange={(e) => applyTonePatch({ preset: 'custom', targetPeak: Number(e.target.value) })}
              className="w-full luma-slider"
            />
          </div>

          <label className="flex items-center justify-between py-2 px-2.5 rounded-[2px] bg-[#141413] border border-[#262523] cursor-pointer">
            <div>
              <div className="text-xs font-medium text-[#EFECE6]">Dynamic peak detection</div>
              <div className="text-[10px] text-[#8C8880]">Per-frame libplacebo scene analysis</div>
            </div>
            <input
              type="checkbox"
              checked={state.toneMapping.computePeak}
              onChange={(e) => applyTonePatch({ preset: 'custom', computePeak: e.target.checked })}
              className="accent-[#E5482E] w-4 h-4"
            />
          </label>

          <label className="flex items-center justify-between py-2 px-2.5 rounded-[2px] bg-[#141413] border border-[#262523] cursor-pointer">
            <div>
              <div className="text-xs font-medium text-[#EFECE6]">Live PQ curve &amp; histogram graph</div>
              <div className="text-[10px] text-[#8C8880]">On-screen libplacebo EETF visualizer</div>
            </div>
            <input
              type="checkbox"
              checked={Boolean(state.toneMapping.visualizeCurve)}
              onChange={(e) =>
                applyTonePatch(
                  { visualizeCurve: e.target.checked },
                  e.target.checked ? 'PQ Curve Graph On' : 'PQ Curve Graph Off',
                )
              }
              className="accent-[#E5482E] w-4 h-4"
            />
          </label>

          <div className="space-y-1">
            <div className="flex justify-between text-[11px] tabular">
              <span className="text-[#8C8880]">Peak histogram percentile</span>
              <span className="text-[#EFECE6]">{(state.toneMapping.peakPercentile ?? 99.95).toFixed(2)}%</span>
            </div>
            <input
              type="range"
              min={98.5}
              max={100}
              step={0.05}
              value={state.toneMapping.peakPercentile ?? 99.95}
              onChange={(e) => applyTonePatch({ preset: 'custom', peakPercentile: Number(e.target.value) })}
              className="w-full luma-slider"
            />
          </div>

          <div className="space-y-1">
            <div className="flex justify-between text-[11px] tabular">
              <span className="text-[#8C8880]">Local contrast recovery</span>
              <span className="text-[#EFECE6]">{state.toneMapping.contrastRecovery.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={state.toneMapping.contrastRecovery}
              onChange={(e) => applyTonePatch({ preset: 'custom', contrastRecovery: Number(e.target.value) })}
              className="w-full luma-slider"
            />
          </div>

          <div className="space-y-1">
            <div className="flex justify-between text-[11px] tabular">
              <span className="text-[#8C8880]">Contrast spatial smoothness</span>
              <span className="text-[#EFECE6]">{(state.toneMapping.contrastSmoothness ?? 3.5).toFixed(1)}</span>
            </div>
            <input
              type="range"
              min={1.0}
              max={10.0}
              step={0.5}
              value={state.toneMapping.contrastSmoothness ?? 3.5}
              onChange={(e) => applyTonePatch({ preset: 'custom', contrastSmoothness: Number(e.target.value) })}
              className="w-full luma-slider"
            />
          </div>

          <div className="space-y-1.5">
            <label className="text-[11px] text-[#8C8880]">CIE / IPT / JzAzBz gamut mapping</label>
            <div className="grid grid-cols-2 gap-1.5">
              {GAMUT_MODES.map((g) => (
                <button
                  key={g.id}
                  onClick={() => applyTonePatch({ preset: 'custom', gamutMapping: g.id }, `Gamut: ${g.label}`)}
                  className={`px-2 py-1.5 rounded-[2px] text-left border transition-colors ${
                    state.toneMapping.gamutMapping === g.id
                      ? 'bg-[#1C1B19] text-[#EFECE6] border-[#E5482E]'
                      : 'bg-[#141413] text-[#8C8880] border-[#262523] hover:text-[#EFECE6]'
                  }`}
                >
                  <div className="text-[11px] font-medium">{g.label}</div>
                  <div className="text-[9px] text-[#8C8880] truncate">{g.desc}</div>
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
                  <span className="text-[#EFECE6]">{state.toneMapping[key]}</span>
                </div>
                <input
                  type="range"
                  min={-25}
                  max={25}
                  step={1}
                  value={state.toneMapping[key]}
                  onChange={(e) => applyTonePatch({ preset: 'custom', [key]: Number(e.target.value) })}
                  className="w-full luma-slider"
                />
              </div>
            ))}
          </div>
        </aside>
      )}

      {panel === 'playlist' && (
        <aside className="absolute top-16 right-5 bottom-28 z-30 w-80 max-w-[calc(100vw-2.5rem)] rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-4 flex flex-col shadow-2xl">
          <div className="flex items-center justify-between pb-3 border-b border-[#262523]">
            <span className="font-sans font-medium text-sm text-[#EFECE6]">Up Next ({state.playlist.length})</span>
            <button onClick={() => setPanel('none')} className="p-1 text-[#8C8880] hover:text-[#EFECE6]">
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="flex-1 overflow-y-auto mt-2 divide-y divide-[#1D1C1A]">
            {state.playlist.map((entry) => {
              const active = entry.filePath === state.filePath;
              return (
                <button
                  key={entry.filePath}
                  onClick={() => playEntry(entry)}
                  className={`w-full px-2.5 py-2.5 text-left transition-colors ${
                    active ? 'bg-[#1C1B19] text-[#EFECE6] border-l-2 border-[#E5482E]' : 'hover:bg-[#141413] text-[#D8D4CC]'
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
        className={`relative z-20 px-5 pt-14 pb-4 bg-gradient-to-t from-black/95 via-black/80 to-transparent transition-opacity duration-200 ${
          hudVisible ? 'opacity-100' : 'opacity-0 pointer-events-none'
        }`}
      >
        {panel === 'audio' && (
          <div className="absolute bottom-24 right-4 sm:right-24 w-80 max-w-[calc(100vw-2rem)] rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-3 shadow-2xl space-y-2">
            <div className="text-xs font-medium text-[#EFECE6] px-1 pb-1.5 border-b border-[#262523]">
              Audio Tracks &amp; Output
            </div>
            <label className="flex items-center justify-between py-2 px-2.5 rounded-[2px] bg-[#141413] border border-[#262523] cursor-pointer">
              <div className="pr-2">
                <div className="text-xs font-medium text-[#EFECE6]">HDMI Bitstream (WASAPI Exclusive)</div>
                <div className="text-[10px] text-[#8C8880]">Passthrough TrueHD Atmos, DTS-HD MA, E-AC-3 to AVR</div>
              </div>
              <input
                type="checkbox"
                checked={Boolean(state.audioExclusive)}
                onChange={(e) => {
                  const next = e.target.checked;
                  window.lumaAPI?.nativeSetAudioExclusive(next);
                  showToast(next ? 'HDMI Bitstream (WASAPI Exclusive) On' : 'WASAPI Shared PCM');
                }}
                className="accent-[#E5482E] w-4 h-4 shrink-0"
              />
            </label>
            <div className="max-h-56 overflow-y-auto space-y-0.5 pt-0.5">
              {audioTracks.map((t) => (
                <button
                  key={t.id}
                  onClick={() => {
                    cmd(['set_property', 'aid', t.id]);
                    showToast(`Audio: ${t.title || t.lang || `Track ${t.id}`}`);
                    setPanel('none');
                  }}
                  className={`w-full flex items-center justify-between px-2.5 py-2 rounded-[2px] text-xs text-left ${
                    t.selected ? 'bg-[#1C1B19] text-[#EFECE6]' : 'hover:bg-[#141413] text-[#D8D4CC]'
                  }`}
                >
                  <div className="min-w-0 pr-2">
                    <div className="truncate font-medium">{t.title || `${(t.lang || 'und').toUpperCase()} Track ${t.id}`}</div>
                    <div className="text-[10px] text-[#8C8880] tabular">
                      {(t.codec || '').toUpperCase()} {t['demux-channel-count'] ? `· ${t['demux-channel-count']}ch` : ''}
                    </div>
                  </div>
                  {t.selected && <Check className="w-3.5 h-3.5 shrink-0 text-[#E5482E]" />}
                </button>
              ))}
            </div>
          </div>
        )}

        {panel === 'sub' && (
          <div className="absolute bottom-24 right-4 sm:right-16 w-80 max-w-[calc(100vw-2rem)] max-h-[calc(100vh-9rem)] overflow-y-auto rounded-[2px] bg-[#0A0A0A] border border-[#262523] p-3 shadow-2xl space-y-2">
            <div className="flex items-center justify-between px-2 pb-1.5 border-b border-[#262523]">
              <span className="text-xs font-medium text-[#EFECE6]">Subtitles (Native GPU)</span>
              <button
                onClick={async () => {
                  const file = await window.lumaAPI?.openSubtitleDialog();
                  if (file) showToast('Loaded external subtitle');
                }}
                className="text-[11px] text-[#E5482E] hover:underline flex items-center gap-1"
              >
                <FolderOpen className="w-3 h-3" />
                Load file
              </button>
            </div>
            <div className="max-h-52 overflow-y-auto space-y-0.5">
              <button
                onClick={() => {
                  cmd(['set_property', 'sid', 'no']);
                  showToast('Subtitles Off');
                  setPanel('none');
                }}
                className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[2px] text-xs ${
                  !subTracks.some((s) => s.selected) ? 'bg-[#1C1B19] text-[#EFECE6]' : 'hover:bg-[#141413] text-[#D8D4CC]'
                }`}
              >
                <span>Off</span>
                {!subTracks.some((s) => s.selected) && <Check className="w-3.5 h-3.5 text-[#E5482E]" />}
              </button>
              {subTracks.map((t) => (
                <button
                  key={t.id}
                  onClick={() => {
                    cmd(['set_property', 'sid', t.id]);
                    showToast(`Sub: ${t.title || t.lang || `Track ${t.id}`}`);
                    setPanel('none');
                  }}
                  className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[2px] text-xs text-left ${
                    t.selected ? 'bg-[#1C1B19] text-[#EFECE6]' : 'hover:bg-[#141413] text-[#D8D4CC]'
                  }`}
                >
                  <div className="min-w-0 pr-2">
                    <div className="truncate font-medium">{t.title || `${(t.lang || 'und').toUpperCase()} #${t.id}`}</div>
                    <div className="text-[10px] text-[#8C8880]">
                      {formatSubCodec(t.codec || '')} {t.external ? '(External)' : '(Instant GPU)'}
                    </div>
                  </div>
                  {t.selected && <Check className="w-3.5 h-3.5 shrink-0 text-[#E5482E]" />}
                </button>
              ))}
            </div>
            <div className="pt-2 border-t border-[#262523] space-y-1.5 text-[11px] px-1">
              <div className="flex items-center justify-between">
                <span className="text-[#8C8880]">Sync delay</span>
                <div className="flex items-center gap-1.5 tabular">
                  <button onClick={() => cmd(['add', 'sub-delay', -0.1])} className="px-2 py-0.5 rounded-[2px] bg-[#141413] border border-[#262523] hover:border-[#4D4943]">-100ms</button>
                  <span className="w-12 text-center text-[#EFECE6]">{Math.round(state.subDelay * 1000)}ms</span>
                  <button onClick={() => cmd(['add', 'sub-delay', 0.1])} className="px-2 py-0.5 rounded-[2px] bg-[#141413] border border-[#262523] hover:border-[#4D4943]">+100ms</button>
                </div>
              </div>
              <div className="flex items-center justify-between">
                <span className="text-[#8C8880]">Subtitle scale</span>
                <div className="flex items-center gap-1.5 tabular">
                  <button onClick={() => cmd(['add', 'sub-scale', -0.05])} className="px-2 py-0.5 rounded-[2px] bg-[#141413] border border-[#262523] hover:border-[#4D4943]">A-</button>
                  <span className="w-12 text-center text-[#EFECE6]">{Math.round(state.subScale * 100)}%</span>
                  <button onClick={() => cmd(['add', 'sub-scale', 0.05])} className="px-2 py-0.5 rounded-[2px] bg-[#141413] border border-[#262523] hover:border-[#4D4943]">A+</button>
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
                  cmd(['set_property', 'speed', sp]);
                  showToast(`Speed ${sp}x`);
                  setPanel('none');
                }}
                className={`w-full flex items-center justify-between px-2.5 py-1.5 rounded-[2px] text-xs tabular ${
                  Math.abs(state.speed - sp) < 0.01 ? 'bg-[#1C1B19] text-[#EFECE6]' : 'hover:bg-[#141413] text-[#D8D4CC]'
                }`}
              >
                <span>{sp.toFixed(2).replace(/\.00$/, '.0')}x</span>
                {Math.abs(state.speed - sp) < 0.01 && <Check className="w-3.5 h-3.5 text-[#E5482E]" />}
              </button>
            ))}
          </div>
        )}

        {/* Precision Scrub Timeline (<30ms native seek!) */}
        <div
          className="relative h-5 flex items-center cursor-pointer group"
          onClick={(e) => {
            if (!state.duration) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            cmd(['seek', ratio * state.duration, 'absolute']);
          }}
          onMouseMove={(e) => {
            if (!state.duration) return;
            const rect = e.currentTarget.getBoundingClientRect();
            const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
            setHoverTime({ x: e.clientX - rect.left, time: ratio * state.duration });
          }}
          onMouseLeave={() => setHoverTime(null)}
        >
          {hoverTime && (
            <div
              className="pointer-events-none absolute -top-7 -translate-x-1/2 px-2 py-0.5 rounded-[2px] bg-[#0A0A0A] border border-[#262523] text-[11px] text-[#EFECE6] tabular"
              style={{ left: `${hoverTime.x}px` }}
            >
              {formatTimecode(hoverTime.time)}
            </div>
          )}
          <div className="w-full h-1 group-hover:h-1.5 bg-white/20 overflow-hidden transition-all relative">
            <div className="h-full bg-[#E5482E]" style={{ width: `${progressPct}%` }} />
            {state.duration > 0 &&
              state.chapters.map((ch, idx) =>
                ch.time > 0 && ch.time < state.duration ? (
                  <div
                    key={idx}
                    className="absolute top-0 bottom-0 w-0.5 bg-black/70"
                    style={{ left: `${(ch.time / state.duration) * 100}%` }}
                    title={ch.title}
                  />
                ) : null,
              )}
          </div>
        </div>

        <div className="flex items-center justify-between gap-4 mt-2.5">
          <div className="flex items-center gap-2">
            <button
              onClick={() => cmd(['cycle', 'pause'])}
              className="w-9 h-9 rounded-[2px] bg-[#E5482E] hover:bg-[#ef563d] text-[#EFECE6] flex items-center justify-center transition-colors"
              title="Play / Pause (Space)"
            >
              {state.paused ? <Play className="w-4 h-4 fill-current ml-0.5" /> : <Pause className="w-4 h-4 fill-current" />}
            </button>

            {state.playlist.length > 1 && (
              <>
                <button
                  disabled={currentIdx <= 0}
                  onClick={() => playEntry(state.playlist[currentIdx - 1])}
                  className="p-2 rounded-[2px] hover:bg-[#1C1B19] text-[#EFECE6] disabled:opacity-30"
                >
                  <SkipBack className="w-4 h-4" />
                </button>
                <button
                  disabled={currentIdx < 0 || currentIdx >= state.playlist.length - 1}
                  onClick={() => playEntry(state.playlist[currentIdx + 1])}
                  className="p-2 rounded-[2px] hover:bg-[#1C1B19] text-[#EFECE6] disabled:opacity-30"
                >
                  <SkipForward className="w-4 h-4" />
                </button>
              </>
            )}

            <div className="flex items-center gap-2 ml-1">
              <button onClick={() => cmd(['cycle', 'mute'])} className="p-1.5 rounded-[2px] hover:bg-[#1C1B19] text-[#EFECE6]">
                {state.muted || state.volume === 0 ? <VolumeX className="w-4 h-4" /> : <Volume2 className="w-4 h-4" />}
              </button>
              <input
                type="range"
                min={0}
                max={150}
                value={state.muted ? 0 : state.volume}
                onChange={(e) => {
                  if (state.muted) cmd(['set_property', 'mute', 'no']);
                  cmd(['set_property', 'volume', Number(e.target.value)]);
                }}
                className="w-20 luma-slider"
              />
            </div>

            <div className="ml-2 text-xs text-[#EFECE6] tabular drop-shadow-[0_1px_2px_rgba(0,0,0,0.95)]">
              {formatTimecode(state.timePos)} <span className="text-[#A8A39B]">/</span> {formatTimecode(state.duration)}
            </div>
          </div>

          <div className="flex items-center gap-1.5">
            <button onClick={() => setPanel((p) => (p === 'speed' ? 'none' : 'speed'))} className="h-8 px-2.5 rounded-[2px] hover:bg-[#1C1B19] text-xs text-[#EFECE6] tabular">
              {state.speed}x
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
