import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  FolderPlus,
  FolderOpen,
  RefreshCw,
  Search,
  Sliders,
  ArrowLeft,
  Trash2,
  Minus,
  Square,
  X,
  Check,
  Globe,
  Zap,
} from 'lucide-react';
import {
  LibraryFolder,
  MediaItem,
  OnlineMetadataCache,
  PlaylistEntry,
  RenderDeviceId,
  RenderDeviceInfo,
  TONE_MAPPING_PRESETS,
  ToneMappingSettings,
  UpscalerSettings,
  WatchProgressEntry,
} from '../types/media';
import {
  formatAudioBadge,
  formatBytes,
  formatDurationShort,
  formatResolution,
  formatVideoCodec,
  getItemDisplayTitle,
} from '../utils/format';

type NavTab = 'movies' | 'tv' | 'hdr' | 'recent' | 'folders';
type CodecFilter = 'all' | '4k' | 'hdr' | 'av1' | 'hevc' | 'h264';

interface LibraryViewProps {
  items: MediaItem[];
  folders: LibraryFolder[];
  progress: Record<string, WatchProgressEntry>;
  loading: boolean;
  toneMapping: ToneMappingSettings;
  upscaler?: UpscalerSettings;
  renderDevice: RenderDeviceId;
  renderDevices: RenderDeviceInfo[];
  onlineMetadata: OnlineMetadataCache;
  coverVersion: number;
  onRefresh: () => void;
  onPlay: (item: MediaItem, startTimeSec: number, playlist: PlaylistEntry[]) => void;
  onOpenFile: () => void;
  onAddFolder: (type: 'movie' | 'tv' | 'other') => void;
  onRemoveFolder: (folderPath: string) => void;
  onUpdateToneMapping: (settings: Partial<ToneMappingSettings>) => void;
  onToggleUpscaler: () => void;
  onChangeRenderDevice: (device: RenderDeviceId) => void;
  onFetchTvMetadata: (showTitle: string, force?: boolean) => Promise<void>;
}

export const LibraryView: React.FC<LibraryViewProps> = ({
  items,
  folders,
  progress,
  loading,
  toneMapping,
  upscaler,
  renderDevice,
  renderDevices,
  onlineMetadata,
  coverVersion,
  onRefresh,
  onPlay,
  onOpenFile,
  onAddFolder,
  onRemoveFolder,
  onUpdateToneMapping,
  onToggleUpscaler,
  onChangeRenderDevice,
  onFetchTvMetadata,
}) => {
  const [tab, setTab] = useState<NavTab>('movies');
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState<CodecFilter>('all');
  const [selectedShow, setSelectedShow] = useState<string | null>(null);
  const [selectedSeason, setSelectedSeason] = useState<number>(1);
  const [showToneModal, setShowToneModal] = useState(false);
  const [fetchingTv, setFetchingTv] = useState(false);

  const movies = useMemo(
    () => items.filter((i) => i.folderType === 'movie' || i.folderType === 'other'),
    [items],
  );
  const tvItems = useMemo(() => items.filter((i) => i.folderType === 'tv'), [items]);
  const hdrItems = useMemo(() => items.filter((i) => i.video.isHdr), [items]);
  const recentItems = useMemo(() => {
    return items
      .filter((i) => progress[i.filePath] && progress[i.filePath].position > 15 && !progress[i.filePath].completed)
      .sort((a, b) => (progress[b.filePath]?.updatedAt || 0) - (progress[a.filePath]?.updatedAt || 0));
  }, [items, progress]);

  const tvShows = useMemo(() => {
    const map = new Map<string, { showTitle: string; year?: number; episodes: MediaItem[]; seasons: number[] }>();
    for (const ep of tvItems) {
      const key = ep.showTitle || ep.title;
      let entry = map.get(key);
      if (!entry) {
        entry = { showTitle: key, year: ep.year, episodes: [], seasons: [] };
        map.set(key, entry);
      }
      entry.episodes.push(ep);
      const s = ep.season || 1;
      if (!entry.seasons.includes(s)) entry.seasons.push(s);
    }
    for (const show of map.values()) {
      show.seasons.sort((a, b) => a - b);
      show.episodes.sort((a, b) => (a.season || 1) - (b.season || 1) || (a.episode || 1) - (b.episode || 1));
    }
    return Array.from(map.values()).sort((a, b) => a.showTitle.localeCompare(b.showTitle));
  }, [tvItems]);

  const applyFilters = (list: MediaItem[]) => {
    const q = search.trim().toLowerCase();
    return list.filter((item) => {
      if (q) {
        const hay = `${item.title} ${item.showTitle || ''} ${item.fileName} ${item.video.codec} ${item.video.hdrFormat}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      if (filter === '4k' && item.video.width < 3800 && item.video.height < 2000) return false;
      if (filter === 'hdr' && !item.video.isHdr) return false;
      if (filter === 'av1' && item.video.codec.toLowerCase() !== 'av1') return false;
      if (filter === 'hevc' && item.video.codec.toLowerCase() !== 'hevc') return false;
      if (filter === 'h264' && item.video.codec.toLowerCase() !== 'h264') return false;
      return true;
    });
  };

  const filteredMovies = useMemo(() => applyFilters(movies), [movies, search, filter]);
  const filteredHdr = useMemo(() => applyFilters(hdrItems), [hdrItems, search, filter]);
  const filteredShows = useMemo(() => {
    const q = search.trim().toLowerCase();
    if (!q) return tvShows;
    return tvShows.filter((s) => s.showTitle.toLowerCase().includes(q));
  }, [tvShows, search]);

  const activeShowObj = useMemo(
    () => (selectedShow ? tvShows.find((s) => s.showTitle === selectedShow) || null : null),
    [selectedShow, tvShows],
  );

  const activeShowMeta = useMemo(() => {
    if (!activeShowObj) return undefined;
    const key = activeShowObj.showTitle.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
    return onlineMetadata.tvShows[key];
  }, [activeShowObj, onlineMetadata.tvShows]);

  const attemptedTvRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    if (activeShowObj && !activeShowMeta && !attemptedTvRef.current.has(activeShowObj.showTitle)) {
      attemptedTvRef.current.add(activeShowObj.showTitle);
      setFetchingTv(true);
      onFetchTvMetadata(activeShowObj.showTitle, false).finally(() => setFetchingTv(false));
    }
  }, [activeShowObj, activeShowMeta, onFetchTvMetadata]);

  const openItem = (item: MediaItem, sourceList: MediaItem[]) => {
    const saved = progress[item.filePath]?.position || 0;
    const playlist: PlaylistEntry[] = sourceList.map((m) => ({
      filePath: m.filePath,
      title: getItemDisplayTitle(m),
      subtitle: `${formatResolution(m.video.width, m.video.height)} ${formatVideoCodec(m.video.codec, m.video.bitDepth)}`,
      item: m,
    }));
    onPlay(item, saved, playlist);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    const file = e.dataTransfer.files?.[0] as (File & { path?: string }) | undefined;
    if (file?.path) {
      fetch('/api/probe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ filePath: file.path }),
      })
        .then((r) => r.json())
        .then((d) => {
          if (d.success && d.item) {
            onPlay(d.item, 0, [{ filePath: d.item.filePath, title: d.item.title, item: d.item }]);
          }
        })
        .catch(() => {});
    }
  };

  // Full-bleed theatrical one-sheet poster card (no grey footer boxes, no hover-scale jitter)
  const renderPosterCard = (item: MediaItem, sourceList: MediaItem[]) => {
    const res = formatResolution(item.video.width, item.video.height);
    const prog = progress[item.filePath];
    const pct = prog && prog.duration > 0 ? Math.min(100, Math.round((prog.position / prog.duration) * 100)) : 0;
    const coverUrl = item.hasCover
      ? `/api/cover?path=${encodeURIComponent(item.filePath)}&v=${Math.floor(item.mtimeMs)}-${coverVersion}`
      : null;

    return (
      <button
        key={item.id}
        onClick={() => openItem(item, sourceList)}
        className="group text-left focus:outline-none"
      >
        <div className="relative w-full aspect-[2/3] bg-[#0F0F0E] overflow-hidden rounded-[2px] ring-1 ring-inset ring-white/[0.06] group-hover:ring-[#EFECE6]/45 transition-all duration-150 flex items-center justify-center">
          {coverUrl ? (
            <img src={coverUrl} alt={item.title} loading="lazy" className="w-full h-full object-contain" />
          ) : (
            <div className="w-full h-full p-4 flex flex-col justify-end bg-[#141413]">
              <div className="font-serif text-xl text-[#EFECE6] leading-tight">{item.title}</div>
            </div>
          )}

          {/* Minimal top-right technical mark only for 4K / HDR */}
          {(item.video.isHdr || res === '4K') && (
            <div className="absolute top-2 right-2 px-1.5 py-0.5 bg-black/80 text-[10px] font-medium tracking-wide text-[#EFECE6] tabular">
              {item.video.isHdr ? item.video.hdrFormat : res}
            </div>
          )}

          {pct > 0 && (
            <div className="absolute bottom-0 left-0 right-0 h-[3px] bg-black/75">
              <div className="h-full bg-[#E5482E]" style={{ width: `${pct}%` }} />
            </div>
          )}
        </div>

        {/* Quiet editorial caption directly on the darkroom canvas */}
        <div className="mt-2.5 space-y-0.5">
          <div className="text-[13px] font-medium text-[#EFECE6] group-hover:text-white truncate">
            {item.folderType === 'tv' && item.showTitle ? item.showTitle : item.title}
          </div>
          <div className="flex items-center justify-between text-[11px] text-[#8C8880] tabular">
            <span>
              {item.year || ''}
              {item.folderType === 'tv' ? ` S${String(item.season || 1).padStart(2, '0')}E${String(item.episode || 1).padStart(2, '0')}` : ''}
            </span>
            <span>{formatVideoCodec(item.video.codec, item.video.bitDepth)}</span>
          </div>
        </div>
      </button>
    );
  };

  return (
    <div
      className="w-full h-full flex flex-col bg-[#0A0A0A] text-[#EFECE6]"
      onDragOver={(e) => e.preventDefault()}
      onDrop={handleDrop}
    >
      {/* Top Cinema Navigation Bar (replaces generic SaaS left sidebar) */}
      <header className="h-14 shrink-0 flex items-center justify-between px-6 border-b border-[#262523] bg-[#0A0A0A] app-drag">
        <div className="flex items-center gap-8 app-no-drag">
          <span className="font-serif text-2xl tracking-tight text-[#EFECE6] leading-none">Luma</span>

          <nav className="flex items-center gap-6 text-sm">
            {(
              [
                { id: 'movies', label: 'Films', count: movies.length },
                { id: 'tv', label: 'Series', count: tvShows.length },
                { id: 'hdr', label: 'HDR', count: hdrItems.length },
                { id: 'recent', label: 'Continue', count: recentItems.length },
                { id: 'folders', label: 'Folders', count: folders.length },
              ] as const
            ).map((nav) => {
              const active = tab === nav.id;
              return (
                <button
                  key={nav.id}
                  onClick={() => {
                    setTab(nav.id);
                    setSelectedShow(null);
                  }}
                  className={`relative h-14 flex items-center gap-1.5 transition-colors ${
                    active ? 'text-[#EFECE6] font-medium' : 'text-[#8C8880] hover:text-[#EFECE6]'
                  }`}
                >
                  <span>{nav.label}</span>
                  <span className="text-[11px] text-[#66635D] tabular">{nav.count}</span>
                  {active && <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[#E5482E]" />}
                </button>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-3 app-no-drag text-xs">
          {renderDevices.length > 0 && (
            <select
              value={renderDevice}
              onChange={(e) => onChangeRenderDevice(e.target.value as RenderDeviceId)}
              className="h-8 px-2 bg-[#141413] border border-[#262523] text-[#D8D4CC] text-xs rounded-[2px] focus:outline-none focus:border-[#8C8880] max-w-[175px] truncate cursor-pointer"
              title="Video Render Device"
            >
              {renderDevices.map((d) => (
                <option key={d.id} value={d.id} disabled={!d.available} className="bg-[#141413]">
                  {d.name}
                </option>
              ))}
            </select>
          )}
          {(() => {
            const eng = upscaler?.engine || 'libplacebo';
            const isOn = eng !== 'libplacebo';
            const tag = eng === 'local-ai' ? 'Local AI' : eng === 'rtx-vsr' ? 'RTX VSR' : eng === 'libplacebo-neural' ? 'Neural' : 'Off';
            return (
              <button
                onClick={onToggleUpscaler}
                className={`h-8 px-2.5 rounded-[2px] border flex items-center gap-1.5 transition-colors ${
                  isOn
                    ? 'bg-[#1C1B19] border-[#E5482E] text-[#EFECE6]'
                    : 'bg-[#141413] border-[#262523] text-[#8C8880] hover:text-[#EFECE6]'
                }`}
                title="Toggle AI Upscaler On / Off before playback"
              >
                <Zap className={`w-3.5 h-3.5 ${isOn ? 'text-[#E5482E]' : ''}`} />
                <span>Upscaler: {tag}</span>
              </button>
            );
          })()}
          <button
            onClick={() => setShowToneModal(true)}
            className="h-8 px-2.5 text-[#8C8880] hover:text-[#EFECE6] flex items-center gap-1.5 transition-colors"
          >
            <Sliders className="w-3.5 h-3.5" />
            Tone map
          </button>
          <button
            onClick={onOpenFile}
            className="h-8 px-2.5 text-[#8C8880] hover:text-[#EFECE6] flex items-center gap-1.5 transition-colors"
          >
            <FolderOpen className="w-3.5 h-3.5" />
            Open
          </button>
          <button
            onClick={onRefresh}
            disabled={loading}
            className="h-8 px-2.5 text-[#8C8880] hover:text-[#EFECE6] flex items-center gap-1.5 transition-colors disabled:opacity-40"
            title="Rescan library and reload covers"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-[#E5482E]' : ''}`} />
            Refresh
          </button>

          <div className="w-px h-4 bg-[#262523] mx-1" />

          <button onClick={() => window.lumaAPI?.minimize()} className="h-8 w-7 flex items-center justify-center text-[#8C8880] hover:text-[#EFECE6]">
            <Minus className="w-3.5 h-3.5" />
          </button>
          <button onClick={() => window.lumaAPI?.toggleMaximize()} className="h-8 w-7 flex items-center justify-center text-[#8C8880] hover:text-[#EFECE6]">
            <Square className="w-3 h-3" />
          </button>
          <button onClick={() => window.lumaAPI?.close()} className="h-8 w-7 flex items-center justify-center text-[#8C8880] hover:text-[#E5482E]">
            <X className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Secondary Search & Codec Filter Strip */}
      {tab !== 'folders' && !activeShowObj && (
        <div className="px-8 py-3.5 border-b border-[#1D1C1A] flex flex-wrap items-center justify-between gap-4">
          <div className="relative w-72">
            <Search className="w-3.5 h-3.5 text-[#66635D] absolute left-0 top-1/2 -translate-y-1/2" />
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter by title or codec"
              className="w-full h-8 pl-6 pr-2 bg-transparent border-b border-transparent focus:border-[#4D4943] text-sm text-[#EFECE6] placeholder:text-[#66635D] focus:outline-none"
            />
          </div>

          {tab !== 'tv' && (
            <div className="flex items-center gap-5 text-xs">
              {(
                [
                  ['all', 'All'],
                  ['4k', '4K'],
                  ['hdr', 'HDR'],
                  ['hevc', 'HEVC'],
                  ['av1', 'AV1'],
                  ['h264', 'H.264'],
                ] as [CodecFilter, string][]
              ).map(([id, label]) => (
                <button
                  key={id}
                  onClick={() => setFilter(id)}
                  className={`transition-colors ${
                    filter === id ? 'text-[#EFECE6] font-medium underline underline-offset-4 decoration-[#E5482E]' : 'text-[#8C8880] hover:text-[#EFECE6]'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Main Scrollable Content */}
      <main className="flex-1 overflow-y-auto px-8 py-8">
        {loading && items.length === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-[#8C8880] gap-3">
            <RefreshCw className="w-5 h-5 animate-spin text-[#E5482E]" />
            <div className="text-sm">Scanning media folders...</div>
          </div>
        ) : tab === 'folders' ? (
          <div className="max-w-2xl space-y-8">
            <div>
              <h2 className="font-serif text-3xl text-[#EFECE6]">Library Folders</h2>
              <p className="text-sm text-[#8C8880] mt-1">
                Luma reads embedded cover art, chapters, and codec metadata directly from your files.
              </p>
            </div>

            <div className="border-t border-[#262523]">
              {folders.map((f) => (
                <div key={f.path} className="flex items-center justify-between py-4 border-b border-[#262523]">
                  <div>
                    <div className="text-sm text-[#EFECE6]">{f.path}</div>
                    <div className="text-xs text-[#8C8880] capitalize mt-0.5">{f.type}</div>
                  </div>
                  <button
                    onClick={() => onRemoveFolder(f.path)}
                    className="p-2 text-[#66635D] hover:text-[#E5482E] transition-colors"
                    title="Remove folder"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              ))}
            </div>

            <div className="flex items-center gap-3">
              <button
                onClick={() => onAddFolder('movie')}
                className="h-10 px-5 rounded-[2px] bg-[#E5482E] hover:bg-[#ef563d] text-[#EFECE6] text-sm font-medium flex items-center gap-2"
              >
                <FolderPlus className="w-4 h-4" />
                Add film folder
              </button>
              <button
                onClick={() => onAddFolder('tv')}
                className="h-10 px-5 rounded-[2px] border border-[#383633] hover:border-[#8C8880] text-[#EFECE6] text-sm flex items-center gap-2"
              >
                <FolderPlus className="w-4 h-4" />
                Add series folder
              </button>
            </div>
          </div>
        ) : tab === 'tv' && activeShowObj ? (
          /* Editorial TV Show -> Season -> Individual Episode View */
          <div className="max-w-6xl mx-auto space-y-10">
            <div className="flex items-center justify-between">
              <button
                onClick={() => setSelectedShow(null)}
                className="flex items-center gap-2 text-sm text-[#8C8880] hover:text-[#EFECE6] transition-colors"
              >
                <ArrowLeft className="w-4 h-4" />
                All series
              </button>
              <button
                disabled={fetchingTv}
                onClick={async () => {
                  setFetchingTv(true);
                  try {
                    await onFetchTvMetadata(activeShowObj.showTitle, true);
                  } finally {
                    setFetchingTv(false);
                  }
                }}
                className="flex items-center gap-1.5 text-xs text-[#8C8880] hover:text-[#EFECE6] disabled:opacity-40"
              >
                <Globe className={`w-3.5 h-3.5 ${fetchingTv ? 'animate-spin text-[#E5482E]' : ''}`} />
                {fetchingTv ? 'Fetching series info' : 'Refresh series info'}
              </button>
            </div>

            {/* Show-Level Editorial Hero */}
            {(() => {
              const coverEp = activeShowObj.episodes.find((e) => e.hasCover);
              const showPoster = coverEp
                ? `/api/cover?path=${encodeURIComponent(coverEp.filePath)}&v=${Math.floor(coverEp.mtimeMs)}-${coverVersion}`
                : activeShowMeta?.imageUrl || null;
              return (
                <div className="grid grid-cols-1 md:grid-cols-[200px_1fr] gap-8 items-start pb-8 border-b border-[#262523]">
                  {showPoster && (
                    <div className="w-44 md:w-full aspect-[2/3] rounded-[2px] bg-[#0F0F0E] flex items-center justify-center overflow-hidden">
                      <img
                        src={showPoster}
                        alt={activeShowObj.showTitle}
                        className="w-full h-full object-contain"
                      />
                    </div>
                  )}
                  <div className="space-y-4">
                    <h2 className="font-serif text-5xl text-[#EFECE6] leading-tight">{activeShowObj.showTitle}</h2>
                    <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-[#8C8880] tabular">
                      <span>{activeShowObj.seasons.length} season{activeShowObj.seasons.length !== 1 ? 's' : ''}</span>
                      <span>{activeShowObj.episodes.length} episodes</span>
                      {activeShowMeta?.rating && <span className="text-[#EFECE6]">Rating {activeShowMeta.rating} / 10</span>}
                      {activeShowMeta?.network && <span>{activeShowMeta.network}</span>}
                      {activeShowMeta?.status && <span>{activeShowMeta.status}</span>}
                      {activeShowMeta?.genres && activeShowMeta.genres.length > 0 && <span>{activeShowMeta.genres.join(', ')}</span>}
                    </div>
                    {activeShowMeta?.summary && (
                      <p className="text-[15px] text-[#D8D4CC] leading-[1.7] max-w-[65ch]">{activeShowMeta.summary}</p>
                    )}
                    {activeShowMeta?.cast && activeShowMeta.cast.length > 0 && (
                      <div className="text-xs text-[#8C8880]">
                        Cast: <span className="text-[#EFECE6]">{activeShowMeta.cast.slice(0, 6).join(', ')}</span>
                      </div>
                    )}
                  </div>
                </div>
              );
            })()}

            {/* Season Tabs + Selected Season Metadata */}
            <div className="space-y-5">
              <div className="flex items-center gap-6 border-b border-[#262523]">
                {activeShowObj.seasons.map((s) => (
                  <button
                    key={s}
                    onClick={() => setSelectedSeason(s)}
                    className={`pb-3 text-sm relative transition-colors ${
                      selectedSeason === s ? 'text-[#EFECE6] font-medium' : 'text-[#8C8880] hover:text-[#EFECE6]'
                    }`}
                  >
                    Season {s}
                    {selectedSeason === s && <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[#E5482E]" />}
                  </button>
                ))}
              </div>

              {(() => {
                const sMeta = activeShowMeta?.seasons?.[selectedSeason];
                if (!sMeta) return null;
                return (
                  <div className="space-y-1.5 max-w-[65ch]">
                    <div className="flex flex-wrap items-center gap-4 text-xs text-[#8C8880] tabular">
                      <span className="text-[#EFECE6] font-medium">{sMeta.name || `Season ${selectedSeason}`}</span>
                      {sMeta.premiereDate && (
                        <span>{sMeta.premiereDate}{sMeta.endDate ? ` — ${sMeta.endDate}` : ''}</span>
                      )}
                      {sMeta.episodeCount && <span>{sMeta.episodeCount} episodes</span>}
                    </div>
                    {sMeta.summary && <p className="text-sm text-[#B8B3AA] leading-relaxed">{sMeta.summary}</p>}
                  </div>
                );
              })()}
            </div>

            {/* Individual Episode Ledger */}
            <div className="border-t border-[#262523]">
              {activeShowObj.episodes
                .filter((ep) => (ep.season || 1) === selectedSeason)
                .map((ep) => {
                  const seasonEps = activeShowObj.episodes.filter((e) => (e.season || 1) === selectedSeason);
                  const prog = progress[ep.filePath];
                  const pct = prog && prog.duration > 0 ? Math.min(100, Math.round((prog.position / prog.duration) * 100)) : 0;
                  const epKey = `S${String(ep.season || 1).padStart(2, '0')}E${String(ep.episode || 1).padStart(2, '0')}`;
                  const epMeta = activeShowMeta?.episodes?.[epKey];
                  return (
                    <button
                      key={ep.id}
                      onClick={() => openItem(ep, seasonEps)}
                      className="w-full group py-4 px-2 border-b border-[#262523] hover:bg-[#141413] flex items-start justify-between gap-6 text-left transition-colors"
                    >
                      <div className="flex items-baseline gap-5 min-w-0 flex-1">
                        <span className="text-xs text-[#66635D] group-hover:text-[#E5482E] tabular w-6 shrink-0">
                          {String(ep.episode || 1).padStart(2, '0')}
                        </span>
                        <div className="min-w-0 flex-1 space-y-1">
                          <div className="flex flex-wrap items-baseline gap-3">
                            <span className="text-[15px] font-medium text-[#EFECE6]">
                              {epMeta?.title || ep.episodeTitle || ep.title}
                            </span>
                            {epMeta?.airdate && <span className="text-xs text-[#66635D] tabular">{epMeta.airdate}</span>}
                            {epMeta?.rating && <span className="text-xs text-[#8C8880] tabular">{epMeta.rating} / 10</span>}
                          </div>
                          {epMeta?.summary && (
                            <p className="text-xs text-[#8C8880] leading-relaxed line-clamp-2 max-w-[70ch]">{epMeta.summary}</p>
                          )}
                          <div className="text-[11px] text-[#66635D] flex items-center gap-3 pt-0.5 tabular">
                            <span>{formatResolution(ep.video.width, ep.video.height)}</span>
                            <span>{formatVideoCodec(ep.video.codec, ep.video.bitDepth)}</span>
                            <span>{formatAudioBadge(ep.audioTracks[0])}</span>
                            {ep.subtitleTracks.length > 0 && <span>{ep.subtitleTracks.length} subs</span>}
                          </div>
                          {pct > 0 && (
                            <div className="w-36 h-[2px] bg-[#262523] mt-2">
                              <div className="h-full bg-[#E5482E]" style={{ width: `${pct}%` }} />
                            </div>
                          )}
                        </div>
                      </div>
                      <div className="text-right shrink-0 text-xs text-[#66635D] tabular">
                        <div>{formatDurationShort(ep.durationSec)}</div>
                        <div className="mt-0.5">{formatBytes(ep.sizeBytes)}</div>
                      </div>
                    </button>
                  );
                })}
            </div>
          </div>
        ) : tab === 'tv' ? (
          /* Series Poster Grid */
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-x-5 gap-y-8">
            {filteredShows.map((show) => {
              const coverEp = show.episodes.find((e) => e.hasCover);
              const coverUrl = coverEp
                ? `/api/cover?path=${encodeURIComponent(coverEp.filePath)}&v=${Math.floor(coverEp.mtimeMs)}-${coverVersion}`
                : null;
              return (
                <button
                  key={show.showTitle}
                  onClick={() => {
                    setSelectedShow(show.showTitle);
                    setSelectedSeason(show.seasons[0] || 1);
                  }}
                  className="group text-left focus:outline-none"
                >
                  <div className="relative aspect-[2/3] bg-[#0F0F0E] overflow-hidden rounded-[2px] ring-1 ring-inset ring-white/[0.06] group-hover:ring-[#EFECE6]/45 transition-all flex items-center justify-center">
                    {coverUrl ? (
                      <img src={coverUrl} alt={show.showTitle} loading="lazy" className="w-full h-full object-contain" />
                    ) : (
                      <div className="w-full h-full p-4 flex flex-col justify-end">
                        <div className="font-serif text-xl text-[#EFECE6]">{show.showTitle}</div>
                      </div>
                    )}
                    <div className="absolute top-2 right-2 px-1.5 py-0.5 bg-black/80 text-[10px] text-[#EFECE6] tabular">
                      {show.seasons.length}S
                    </div>
                  </div>
                  <div className="mt-2.5 space-y-0.5">
                    <div className="text-[13px] font-medium text-[#EFECE6] truncate">{show.showTitle}</div>
                    <div className="text-[11px] text-[#8C8880] tabular">{show.episodes.length} episodes</div>
                  </div>
                </button>
              );
            })}
          </div>
        ) : (
          /* Films / HDR / Continue Watching Poster Grid */
          <div>
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-x-5 gap-y-8">
              {(tab === 'movies' ? filteredMovies : tab === 'hdr' ? filteredHdr : recentItems).map((item) =>
                renderPosterCard(item, tab === 'movies' ? filteredMovies : tab === 'hdr' ? filteredHdr : recentItems),
              )}
            </div>

            {tab === 'recent' && recentItems.length === 0 && (
              <div className="py-24 text-center text-sm text-[#8C8880]">
                Films and episodes you pause mid-way will appear here.
              </div>
            )}
          </div>
        )}
      </main>

      {/* HDR Tone Mapping Default Settings Modal */}
      {showToneModal && (
        <div
          className="fixed inset-0 bg-black/80 z-50 flex items-center justify-center p-4"
          onClick={() => setShowToneModal(false)}
        >
          <div
            className="w-full max-w-lg bg-[#141413] border border-[#262523] rounded-[2px] p-6 space-y-6"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-start justify-between">
              <div>
                <h3 className="font-serif text-2xl text-[#EFECE6]">HDR Tone Mapping</h3>
                <p className="text-xs text-[#8C8880] mt-1">
                  WebGL2 PQ-to-SDR calibration. Press H during playback to tune live.
                </p>
              </div>
              <button onClick={() => setShowToneModal(false)} className="text-[#8C8880] hover:text-[#EFECE6]">
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2">
              {TONE_MAPPING_PRESETS.map((p) => {
                const active = toneMapping.preset === p.id;
                return (
                  <button
                    key={p.id}
                    onClick={() => onUpdateToneMapping(p.settings)}
                    className={`p-3 text-left border rounded-[2px] transition-colors ${
                      active ? 'bg-[#1C1B19] border-[#E5482E]' : 'bg-[#0F0F0E] border-[#262523] hover:border-[#4D4943]'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-[#EFECE6]">{p.name}</span>
                      {active && <Check className="w-3.5 h-3.5 text-[#E5482E]" />}
                    </div>
                    <p className="text-[11px] text-[#8C8880] mt-1 leading-snug">{p.description}</p>
                  </button>
                );
              })}
            </div>

            <div className="space-y-4 pt-4 border-t border-[#262523]">
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs tabular">
                  <span className="text-[#8C8880]">Display target peak</span>
                  <span className="text-[#EFECE6]">{toneMapping.targetPeak} nits</span>
                </div>
                <input
                  type="range"
                  min={100}
                  max={450}
                  step={5}
                  value={toneMapping.targetPeak}
                  onChange={(e) => onUpdateToneMapping({ preset: 'custom', targetPeak: Number(e.target.value) })}
                  className="w-full luma-slider"
                />
              </div>
              <div className="space-y-1.5">
                <div className="flex justify-between text-xs tabular">
                  <span className="text-[#8C8880]">Highlight contrast recovery</span>
                  <span className="text-[#EFECE6]">{toneMapping.contrastRecovery.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={toneMapping.contrastRecovery}
                  onChange={(e) => onUpdateToneMapping({ preset: 'custom', contrastRecovery: Number(e.target.value) })}
                  className="w-full luma-slider"
                />
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
