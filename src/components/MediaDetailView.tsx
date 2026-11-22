import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, Play, RotateCcw, RefreshCw, Globe } from 'lucide-react';
import { MediaItem, OnlineMetadataCache, PlaylistEntry, WatchProgressEntry } from '../types/media';
import {
  formatAudioBadge,
  formatBytes,
  formatDurationShort,
  formatResolution,
  formatSubCodec,
  formatTimecode,
  formatVideoCodec,
} from '../utils/format';

interface MediaDetailViewProps {
  item: MediaItem;
  playlist: PlaylistEntry[];
  progress?: WatchProgressEntry;
  onlineMetadata: OnlineMetadataCache;
  coverVersion: number;
  onBack: () => void;
  onPlay: (item: MediaItem, startTimeSec: number, playlist: PlaylistEntry[]) => void;
  onRefreshItem: (item: MediaItem) => Promise<void>;
  onFetchMovieMetadata: (title: string, year?: number, force?: boolean) => Promise<void>;
  onFetchTvMetadata: (showTitle: string, force?: boolean) => Promise<void>;
}

function makeMovieKey(title: string, year?: number): string {
  return `${title.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim()}|${year || ''}`;
}

function makeTvKey(showTitle: string): string {
  return showTitle.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
}

export const MediaDetailView: React.FC<MediaDetailViewProps> = ({
  item,
  playlist,
  progress,
  onlineMetadata,
  coverVersion,
  onBack,
  onPlay,
  onRefreshItem,
  onFetchMovieMetadata,
  onFetchTvMetadata,
}) => {
  const [refreshing, setRefreshing] = useState(false);
  const [fetchingOnline, setFetchingOnline] = useState(false);
  const [cacheBust, setCacheBust] = useState(0);

  const onlineMovie = useMemo(
    () => (item.folderType !== 'tv' ? onlineMetadata.movies[makeMovieKey(item.title, item.year)] : undefined),
    [item.folderType, item.title, item.year, onlineMetadata.movies],
  );

  const onlineTvShow = useMemo(
    () => (item.folderType === 'tv' && item.showTitle ? onlineMetadata.tvShows[makeTvKey(item.showTitle)] : undefined),
    [item.folderType, item.showTitle, onlineMetadata.tvShows],
  );

  const epKey = `S${String(item.season || 1).padStart(2, '0')}E${String(item.episode || 1).padStart(2, '0')}`;
  const onlineEp = onlineTvShow?.episodes?.[epKey];
  const onlineSeason = onlineTvShow?.seasons?.[item.season || 1];

  const attemptedRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    if (attemptedRef.current.has(item.filePath)) return;
    if (item.folderType === 'tv' && item.showTitle) {
      if (!onlineTvShow) {
        attemptedRef.current.add(item.filePath);
        setFetchingOnline(true);
        onFetchTvMetadata(item.showTitle, false).finally(() => setFetchingOnline(false));
      }
    } else if (!item.summary && !onlineMovie) {
      attemptedRef.current.add(item.filePath);
      setFetchingOnline(true);
      onFetchMovieMetadata(item.title, item.year, false).finally(() => setFetchingOnline(false));
    }
  }, [item.filePath, item.folderType, item.showTitle, item.title, item.year, item.summary, onlineMovie, onlineTvShow, onFetchMovieMetadata, onFetchTvMetadata]);

  const summary = item.summary || onlineEp?.summary || onlineMovie?.summary || onlineSeason?.summary || onlineTvShow?.summary;
  const genre = item.genre || onlineMovie?.genre || onlineTvShow?.genres?.join(', ');
  const director = item.director || onlineMovie?.director;
  const writer = item.writer || onlineMovie?.writer;
  const actors = item.actors || onlineMovie?.actors || onlineTvShow?.cast?.slice(0, 5).join(', ');
  const rating = item.rating || onlineEp?.rating || onlineMovie?.rating || onlineTvShow?.rating;
  const contentRating = item.contentRating || onlineMovie?.contentRating;
  const airdate = onlineEp?.airdate;
  const metadataSource = onlineMovie?.source || onlineTvShow?.source;

  const coverUrl = item.hasCover
    ? `/api/cover?path=${encodeURIComponent(item.filePath)}&v=${Math.floor(item.mtimeMs)}-${coverVersion}-${cacheBust}${cacheBust > 0 ? '&nocache=1' : ''}`
    : onlineEp?.imageUrl || onlineTvShow?.imageUrl || null;

  const res = formatResolution(item.video.width, item.video.height);
  const vCodec = formatVideoCodec(item.video.codec, item.video.bitDepth);
  const resumePos = progress && !progress.completed && progress.position > 15 ? progress.position : 0;

  const handleRefreshClick = async () => {
    setRefreshing(true);
    try {
      await onRefreshItem(item);
      setCacheBust((c) => c + 1);
    } finally {
      setRefreshing(false);
    }
  };

  const handleFetchOnlineClick = async () => {
    setFetchingOnline(true);
    try {
      if (item.folderType === 'tv' && item.showTitle) {
        await onFetchTvMetadata(item.showTitle, true);
      } else {
        await onFetchMovieMetadata(item.title, item.year, true);
      }
    } finally {
      setFetchingOnline(false);
    }
  };

  return (
    <div className="w-full h-full overflow-y-auto bg-[#0A0A0A] text-[#EFECE6]">
      {/* Architectural Top Bar */}
      <header className="sticky top-0 z-20 h-14 px-8 flex items-center justify-between bg-[#0A0A0A]/95 border-b border-[#262523] app-drag">
        <button
          onClick={onBack}
          className="app-no-drag flex items-center gap-2 text-sm text-[#8C8880] hover:text-[#EFECE6] transition-colors"
        >
          <ArrowLeft className="w-4 h-4" />
          Library
        </button>

        <div className="flex items-center gap-5 app-no-drag text-xs">
          <button
            onClick={handleFetchOnlineClick}
            disabled={fetchingOnline}
            className="flex items-center gap-1.5 text-[#8C8880] hover:text-[#EFECE6] transition-colors disabled:opacity-40"
          >
            <Globe className={`w-3.5 h-3.5 ${fetchingOnline ? 'animate-spin text-[#E5482E]' : ''}`} />
            {fetchingOnline ? 'Fetching info' : 'Fetch online info'}
          </button>
          <button
            onClick={handleRefreshClick}
            disabled={refreshing}
            className="flex items-center gap-1.5 text-[#8C8880] hover:text-[#EFECE6] transition-colors disabled:opacity-40"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin text-[#E5482E]' : ''}`} />
            Refresh file
          </button>
        </div>
      </header>

      {/* Editorial Asymmetric Two-Column Cinema Layout */}
      <main className="max-w-6xl mx-auto px-8 py-12">
        <div className="grid grid-cols-1 md:grid-cols-[280px_1fr] gap-12 items-start">
          {/* Left Column: Full-Bleed Theatrical One-Sheet Poster */}
          <div className="space-y-4">
            <div className="w-full aspect-[2/3] bg-[#0F0F0E] overflow-hidden relative rounded-[2px] flex items-center justify-center">
              {coverUrl ? (
                <img src={coverUrl} alt={item.title} className="w-full h-full object-contain" />
              ) : (
                <div className="w-full h-full p-6 flex flex-col justify-end border border-[#262523]">
                  <div className="font-serif text-3xl leading-tight text-[#EFECE6]">{item.title}</div>
                  {item.year && <div className="text-xs text-[#8C8880] mt-2 tabular">{item.year}</div>}
                </div>
              )}
              {resumePos > 0 && progress && progress.duration > 0 && (
                <div className="absolute bottom-0 left-0 right-0 h-1 bg-black/70">
                  <div
                    className="h-full bg-[#E5482E]"
                    style={{ width: `${Math.min(100, Math.round((resumePos / progress.duration) * 100))}%` }}
                  />
                </div>
              )}
            </div>
            <div className="text-[11px] text-[#8C8880] break-all leading-relaxed">{item.fileName}</div>
          </div>

          {/* Right Column: Editorial Marquee Title, Synopsis, Actions & Specification Ledger */}
          <div className="min-w-0 space-y-8">
            <div className="space-y-4">
              {item.folderType === 'tv' && item.showTitle && (
                <div className="text-sm text-[#8C8880] tabular">
                  {item.showTitle} — Season {item.season || 1}, Episode {item.episode || 1}
                  {onlineTvShow?.network ? `, ${onlineTvShow.network}` : ''}
                </div>
              )}

              <h1 className="font-serif text-5xl sm:text-6xl font-normal tracking-tight text-[#EFECE6] leading-[1.05]">
                {onlineEp?.title || item.episodeTitle || item.title}
              </h1>

              {/* Plain, quiet metadata row (no pill soup, no middle dots) */}
              <div className="flex flex-wrap items-center gap-x-5 gap-y-1.5 text-sm text-[#8C8880] tabular">
                {item.year && <span className="text-[#EFECE6]">{item.year}</span>}
                {airdate && <span>{airdate}</span>}
                {item.durationSec > 0 && <span>{formatDurationShort(item.durationSec)}</span>}
                {contentRating && <span className="px-1.5 py-0.5 border border-[#383633] text-xs text-[#EFECE6]">{contentRating}</span>}
                {rating && <span className="text-[#EFECE6]">Rating {rating} / 10</span>}
                {genre && <span>{genre}</span>}
                {item.edition && <span className="italic">{item.edition}</span>}
              </div>
            </div>

            {/* Primary Playback Controls */}
            <div className="flex flex-wrap items-center gap-3">
              {resumePos > 0 ? (
                <>
                  <button
                    onClick={() => onPlay(item, resumePos, playlist)}
                    className="h-11 px-7 rounded-[2px] bg-[#E5482E] hover:bg-[#ef563d] text-[#EFECE6] font-medium text-sm flex items-center gap-2.5 transition-colors tabular"
                  >
                    <Play className="w-4 h-4 fill-current" />
                    Resume at {formatTimecode(resumePos)}
                  </button>
                  <button
                    onClick={() => onPlay(item, 0, playlist)}
                    className="h-11 px-5 rounded-[2px] border border-[#383633] hover:border-[#8C8880] text-[#EFECE6] text-sm flex items-center gap-2 transition-colors"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Play from start
                  </button>
                </>
              ) : (
                <button
                  onClick={() => onPlay(item, 0, playlist)}
                  className="h-11 px-8 rounded-[2px] bg-[#E5482E] hover:bg-[#ef563d] text-[#EFECE6] font-medium text-sm flex items-center gap-2.5 transition-colors"
                >
                  <Play className="w-4 h-4 fill-current" />
                  Play {item.folderType === 'tv' ? 'episode' : 'film'}
                </button>
              )}
            </div>

            {/* Synopsis */}
            {summary ? (
              <div className="space-y-2 max-w-[65ch]">
                <p className="text-[15px] leading-[1.7] text-[#D8D4CC]">{summary}</p>
                {!item.summary && metadataSource && (
                  <div className="text-xs text-[#66635D]">Source: {metadataSource}</div>
                )}
              </div>
            ) : (
              <p className="text-sm text-[#8C8880]">
                {fetchingOnline ? 'Fetching synopsis and credits...' : 'No synopsis embedded in this file. Use "Fetch online info" above to retrieve it.'}
              </p>
            )}

            {/* Credits Ledger */}
            {(director || writer || actors) && (
              <dl className="grid grid-cols-1 sm:grid-cols-3 gap-6 pt-6 border-t border-[#262523] text-sm">
                {director && (
                  <div>
                    <dt className="text-xs text-[#8C8880] mb-1">Director</dt>
                    <dd className="text-[#EFECE6]">{director}</dd>
                  </div>
                )}
                {writer && (
                  <div>
                    <dt className="text-xs text-[#8C8880] mb-1">Writer</dt>
                    <dd className="text-[#EFECE6]">{writer}</dd>
                  </div>
                )}
                {actors && (
                  <div>
                    <dt className="text-xs text-[#8C8880] mb-1">Cast</dt>
                    <dd className="text-[#EFECE6]">{actors}</dd>
                  </div>
                )}
              </dl>
            )}

            {/* Architectural Hairline Technical Specification Ledger (No SaaS icon cards!) */}
            <div className="pt-6 border-t border-[#262523]">
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-y-4 gap-x-6 text-sm tabular">
                <div>
                  <div className="text-xs text-[#8C8880] mb-1">Video stream</div>
                  <div className="text-[#EFECE6] font-medium">{res} {vCodec}</div>
                  <div className="text-xs text-[#8C8880] mt-0.5">{item.video.width}×{item.video.height} at {item.video.fps || 24} fps</div>
                </div>
                <div>
                  <div className="text-xs text-[#8C8880] mb-1">Dynamic range</div>
                  <div className="text-[#EFECE6] font-medium">{item.video.hdrFormat}</div>
                  <div className="text-xs text-[#8C8880] mt-0.5">{item.video.isHdr ? 'WebGL2 PQ tone map' : 'BT.709 standard'}</div>
                </div>
                <div>
                  <div className="text-xs text-[#8C8880] mb-1">Audio ({item.audioTracks.length})</div>
                  <div className="text-[#EFECE6] font-medium truncate">{formatAudioBadge(item.audioTracks[0]) || 'Stereo'}</div>
                  <div className="text-xs text-[#8C8880] mt-0.5 truncate">
                    {item.audioTracks.map((a) => a.language.toUpperCase()).slice(0, 4).join(', ')}
                  </div>
                </div>
                <div>
                  <div className="text-xs text-[#8C8880] mb-1">File &amp; subtitles</div>
                  <div className="text-[#EFECE6] font-medium">{formatBytes(item.sizeBytes)}</div>
                  <div className="text-xs text-[#8C8880] mt-0.5">
                    {item.subtitleTracks.length} track{item.subtitleTracks.length !== 1 ? 's' : ''}
                    {item.subtitleTracks[0] ? ` (${formatSubCodec(item.subtitleTracks[0].codec)})` : ''}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Sequential Chapter Index */}
        {item.chapters && item.chapters.length > 0 && (
          <section className="mt-14 pt-8 border-t border-[#262523]">
            <h2 className="font-serif text-2xl text-[#EFECE6] mb-5">Chapters</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 border-t border-[#262523]">
              {item.chapters.map((ch, idx) => (
                <button
                  key={idx}
                  onClick={() => onPlay(item, ch.startTime, playlist)}
                  className="py-3 pr-4 border-b border-[#262523] hover:bg-[#141413] text-left flex items-baseline justify-between gap-3 transition-colors"
                >
                  <span className="text-sm text-[#EFECE6] truncate">
                    <span className="text-xs text-[#66635D] mr-2.5 tabular">{String(idx + 1).padStart(2, '0')}</span>
                    {ch.title}
                  </span>
                  <span className="text-xs text-[#8C8880] tabular shrink-0">{formatTimecode(ch.startTime)}</span>
                </button>
              ))}
            </div>
          </section>
        )}
      </main>
    </div>
  );
};
