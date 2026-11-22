import fs from 'fs';
import path from 'path';
import os from 'os';
import { execFile } from 'child_process';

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

const VIDEO_EXTENSIONS = new Set(['.mkv', '.mp4', '.avi', '.mov', '.m4v', '.ts', '.m2ts', '.webm', '.wmv', '.flv']);

function getCacheFilePath(): string {
  const dir = path.join(os.homedir(), '.luma-player');
  if (!fs.existsSync(dir)) {
    fs.mkdirSync(dir, { recursive: true });
  }
  return path.join(dir, 'library-cache-v2.json');
}

function resolveFfprobePath(): string {
  // Handle packaged Electron asarUnpack path first
  const candidates: string[] = [];
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const ffprobeStatic = require('ffprobe-static');
    if (ffprobeStatic && ffprobeStatic.path) {
      const unpacked = ffprobeStatic.path.replace('app.asar', 'app.asar.unpacked');
      candidates.push(unpacked, ffprobeStatic.path);
    }
  } catch {
    // fallback below
  }
  const resPath = (process as NodeJS.Process & { resourcesPath?: string }).resourcesPath;
  if (resPath) {
    candidates.push(
      path.join(resPath, 'app.asar.unpacked', 'node_modules', 'ffprobe-static', 'bin', 'win32', 'x64', 'ffprobe.exe'),
      path.join(resPath, 'ffprobe.exe'),
    );
  }
  candidates.push(
    path.join(process.cwd(), 'node_modules', 'ffprobe-static', 'bin', 'win32', 'x64', 'ffprobe.exe'),
  );
  for (const c of candidates) {
    if (c && fs.existsSync(c)) return c;
  }
  return 'ffprobe';
}

function parseRational(str?: string): number {
  if (!str) return 0;
  const parts = String(str).split('/');
  if (parts.length === 2) {
    const num = Number(parts[0]);
    const den = Number(parts[1]);
    if (den > 0 && Number.isFinite(num)) return num / den;
  }
  const val = Number(str);
  return Number.isFinite(val) ? val : 0;
}

function formatChannelLayout(channels: number, raw?: string): string {
  if (raw && raw !== 'unknown') {
    if (raw.includes('7.1')) return '7.1';
    if (raw.includes('5.1')) return '5.1';
    if (raw.includes('stereo')) return '2.0';
    if (raw.includes('mono')) return '1.0';
  }
  if (channels >= 8) return '7.1';
  if (channels === 6) return '5.1';
  if (channels === 2) return '2.0';
  if (channels === 1) return '1.0';
  return channels ? `${channels}ch` : '';
}

function parseFileNameInfo(filePath: string, rootType: 'movie' | 'tv' | 'other') {
  const baseName = path.basename(filePath, path.extname(filePath));
  const cleaned = baseName.replace(/\[[^\]]*\]/g, '').trim();

  if (rootType === 'tv') {
    // Pattern: Show Name (2022) - S01E02 - Episode Title
    const tvMatch = cleaned.match(/^(.+?)\s*(?:\((\d{4})\))?\s*-\s*S(\d{1,2})E(\d{1,3})\s*(?:-\s*(.+))?$/i);
    if (tvMatch) {
      return {
        showTitle: tvMatch[1].trim(),
        year: tvMatch[2] ? Number(tvMatch[2]) : undefined,
        season: Number(tvMatch[3]),
        episode: Number(tvMatch[4]),
        episodeTitle: tvMatch[5] ? tvMatch[5].trim() : `Episode ${Number(tvMatch[4])}`,
        title: tvMatch[5] ? tvMatch[5].trim() : `${tvMatch[1].trim()} S${tvMatch[3]}E${tvMatch[4]}`,
      };
    }
    // Fallback SxxExx anywhere
    const seMatch = cleaned.match(/S(\d{1,2})E(\d{1,3})/i);
    const parentSeason = path.basename(path.dirname(filePath));
    const grandParentShow = path.basename(path.dirname(path.dirname(filePath)));
    const showFromDir = /^Season\s+\d+/i.test(parentSeason) ? grandParentShow : parentSeason;
    const showYearMatch = showFromDir.match(/^(.+?)\s*\((\d{4})\)$/);
    return {
      showTitle: showYearMatch ? showYearMatch[1].trim() : showFromDir,
      year: showYearMatch ? Number(showYearMatch[2]) : undefined,
      season: seMatch ? Number(seMatch[1]) : 1,
      episode: seMatch ? Number(seMatch[2]) : 1,
      episodeTitle: cleaned,
      title: cleaned,
    };
  }

  // Movie pattern: Title (Year) - Optional Edition
  const movieMatch = cleaned.match(/^(.+?)\s*\((\d{4})\)(?:\s*-\s*(.+))?$/);
  if (movieMatch) {
    return {
      title: movieMatch[1].trim(),
      year: Number(movieMatch[2]),
      edition: movieMatch[3] ? movieMatch[3].trim() : undefined,
    };
  }
  return { title: cleaned || baseName };
}

function detectHdrFormat(
  fileName: string,
  transfer: string,
  sideDataList: Array<Record<string, unknown>>,
): { isHdr: boolean; hdrFormat: VideoTrackMeta['hdrFormat'] } {
  const fn = fileName.toLowerCase();
  const hasDoviSide = sideDataList.some((d) => /dovi|dolby vision/i.test(String(d.side_data_type || '')));
  const hasHdr10PlusSide = sideDataList.some((d) => /hdr dynamic metadata|hdr10\+/i.test(String(d.side_data_type || '')));
  const hasDoviName = /\b(dovi|dv|dolby[\s._-]?vision)\b/i.test(fn);
  const hasHdr10PlusName = /hdr10\+/i.test(fn);

  const isPq = transfer === 'smpte2084';
  const isHlg = transfer === 'arib-std-b67';
  const isDovi = hasDoviSide || (isPq && hasDoviName);
  const isHdr10Plus = hasHdr10PlusSide || (isPq && hasHdr10PlusName);

  if (isDovi && isHdr10Plus) return { isHdr: true, hdrFormat: 'DoVi + HDR10+' };
  if (isDovi && isPq) return { isHdr: true, hdrFormat: 'DoVi + HDR10' };
  if (isDovi) return { isHdr: true, hdrFormat: 'Dolby Vision' };
  if (isHdr10Plus) return { isHdr: true, hdrFormat: 'HDR10+' };
  if (isPq) return { isHdr: true, hdrFormat: 'HDR10' };
  if (isHlg) return { isHdr: true, hdrFormat: 'HLG' };
  return { isHdr: false, hdrFormat: 'SDR' };
}

export function probeSingleFile(
  filePath: string,
  folderType: 'movie' | 'tv' | 'other' = 'other',
): Promise<MediaItem> {
  const ffprobePath = resolveFfprobePath();
  const stat = fs.statSync(filePath);
  const fileName = path.basename(filePath);
  const parsed = parseFileNameInfo(filePath, folderType);

  return new Promise((resolve) => {
    execFile(
      ffprobePath,
      ['-v', 'quiet', '-print_format', 'json', '-show_format', '-show_streams', '-show_chapters', filePath],
      { maxBuffer: 12 * 1024 * 1024, timeout: 15000 },
      (err, stdout) => {
        const fallbackVideo: VideoTrackMeta = {
          codec: 'unknown',
          profile: '',
          width: 0,
          height: 0,
          pixFmt: '',
          bitDepth: 8,
          fps: 0,
          colorTransfer: 'bt709',
          colorPrimaries: 'bt709',
          colorSpace: 'bt709',
          isHdr: false,
          hdrFormat: 'SDR',
        };

        if (err || !stdout) {
          return resolve({
            id: Buffer.from(filePath).toString('base64url'),
            filePath,
            fileName,
            folderType,
            ...parsed,
            sizeBytes: stat.size,
            mtimeMs: stat.mtimeMs,
            durationSec: 0,
            bitrateKbps: 0,
            video: fallbackVideo,
            audioTracks: [],
            subtitleTracks: [],
          });
        }

        try {
          const data = JSON.parse(stdout);
          const streams: Array<Record<string, any>> = data.streams || [];
          const fmt: Record<string, any> = data.format || {};

          const v = streams.find((s) => s.codec_type === 'video' && s.disposition?.attached_pic !== 1) || streams.find((s) => s.codec_type === 'video');
          const sideData: Array<Record<string, unknown>> = (v && Array.isArray(v.side_data_list)) ? v.side_data_list : [];
          const transfer = String(v?.color_transfer || 'bt709');
          const { isHdr, hdrFormat } = detectHdrFormat(fileName, transfer, sideData);

          const cll = sideData.find((d) => /content light level/i.test(String(d.side_data_type || '')));
          const mdm = sideData.find((d) => /mastering display/i.test(String(d.side_data_type || '')));

          const pixFmt = String(v?.pix_fmt || '');
          const bitDepth = pixFmt.includes('10') || String(v?.bits_per_raw_sample) === '10' ? 10 : pixFmt.includes('12') ? 12 : 8;

          const video: VideoTrackMeta = v
            ? {
                codec: String(v.codec_name || 'unknown'),
                profile: String(v.profile || ''),
                width: Number(v.width || 0),
                height: Number(v.height || 0),
                pixFmt,
                bitDepth,
                fps: Math.round(parseRational(v.r_frame_rate || v.avg_frame_rate) * 1000) / 1000,
                colorTransfer: transfer,
                colorPrimaries: String(v.color_primaries || ''),
                colorSpace: String(v.color_space || ''),
                isHdr,
                hdrFormat,
                maxCll: cll && cll.max_content ? Number(cll.max_content) : undefined,
                maxFall: cll && cll.max_average ? Number(cll.max_average) : undefined,
                masteringMaxLum: mdm && mdm.max_luminance ? Math.round(parseRational(String(mdm.max_luminance))) : undefined,
              }
            : fallbackVideo;

          const audioTracks: AudioTrackMeta[] = streams
            .filter((s) => s.codec_type === 'audio')
            .map((a, idx) => ({
              index: idx + 1,
              codec: String(a.codec_name || 'unknown'),
              profile: String(a.profile || ''),
              channels: Number(a.channels || 0),
              channelLayout: formatChannelLayout(Number(a.channels || 0), a.channel_layout),
              language: String(a.tags?.language || 'und'),
              title: String(a.tags?.title || ''),
            }));

          const subtitleTracks: SubtitleTrackMeta[] = streams
            .filter((s) => s.codec_type === 'subtitle')
            .map((s, idx) => ({
              index: idx + 1,
              codec: String(s.codec_name || 'unknown'),
              language: String(s.tags?.language || 'und'),
              title: String(s.tags?.title || ''),
            }));

          const durationSec = Number(fmt.duration || 0);
          const bitrateKbps = fmt.bit_rate ? Math.round(Number(fmt.bit_rate) / 1000) : 0;

          // Extract embedded rich metadata tags (SUMMARY, GENRE, DIRECTOR, ACTOR, RATING, etc.)
          const tags: Record<string, string> = {};
          if (fmt.tags && typeof fmt.tags === 'object') {
            for (const [k, val] of Object.entries(fmt.tags)) {
              tags[k.toUpperCase()] = String(val || '').trim();
            }
          }
          const hasCover = streams.some(
            (s) =>
              s.disposition?.attached_pic === 1 ||
              (s.codec_type === 'attachment' &&
                (/image/i.test(String(s.tags?.mimetype || '')) || /\.(jpe?g|png|webp)$/i.test(String(s.tags?.filename || '')))),
          );
          const chapters: ChapterMeta[] = Array.isArray(data.chapters)
            ? data.chapters.map((ch: any, idx: number) => ({
                title: String(ch.tags?.title || `Chapter ${idx + 1}`),
                startTime: Number(ch.start_time || 0),
              }))
            : [];

          resolve({
            id: Buffer.from(filePath).toString('base64url'),
            filePath,
            fileName,
            folderType,
            ...parsed,
            summary: tags.SUMMARY || tags.DESCRIPTION || tags.SYNOPSIS || tags.COMMENT || undefined,
            genre: tags.GENRE || undefined,
            director: tags.DIRECTOR || undefined,
            writer: tags.WRITTEN_BY || tags.WRITER || undefined,
            actors: tags.ACTOR || tags.CAST || undefined,
            rating: tags.RATING || undefined,
            contentRating: tags.LAW_RATING || tags.CONTENT_RATING || undefined,
            hasCover,
            chapters: chapters.length > 0 ? chapters : undefined,
            sizeBytes: stat.size,
            mtimeMs: stat.mtimeMs,
            durationSec: Number.isFinite(durationSec) ? durationSec : 0,
            bitrateKbps: Number.isFinite(bitrateKbps) ? bitrateKbps : 0,
            video,
            audioTracks,
            subtitleTracks,
          });
        } catch {
          resolve({
            id: Buffer.from(filePath).toString('base64url'),
            filePath,
            fileName,
            folderType,
            ...parsed,
            sizeBytes: stat.size,
            mtimeMs: stat.mtimeMs,
            durationSec: 0,
            bitrateKbps: 0,
            video: fallbackVideo,
            audioTracks: [],
            subtitleTracks: [],
          });
        }
      },
    );
  });
}

function walkVideos(dir: string): string[] {
  const results: string[] = [];
  if (!fs.existsSync(dir)) return results;
  try {
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    for (const entry of entries) {
      if (entry.name.startsWith('.') || entry.name === '$RECYCLE.BIN' || entry.name === 'System Volume Information') {
        continue;
      }
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        results.push(...walkVideos(full));
      } else if (entry.isFile()) {
        const ext = path.extname(entry.name).toLowerCase();
        if (VIDEO_EXTENSIONS.has(ext)) {
          results.push(full);
        }
      }
    }
  } catch {
    // ignore permission errors on individual folders
  }
  return results;
}

export interface LibraryRootConfig {
  path: string;
  type: 'movie' | 'tv' | 'other';
}

export async function scanMediaLibrary(roots: LibraryRootConfig[], forceRefresh = false): Promise<MediaItem[]> {
  const cachePath = getCacheFilePath();
  let cache: Record<string, MediaItem> = {};
  if (!forceRefresh && fs.existsSync(cachePath)) {
    try {
      cache = JSON.parse(fs.readFileSync(cachePath, 'utf-8'));
    } catch {
      cache = {};
    }
  }

  const discovered: Array<{ filePath: string; type: 'movie' | 'tv' | 'other'; stat: fs.Stats }> = [];
  const seen = new Set<string>();

  for (const root of roots) {
    if (!root.path || !fs.existsSync(root.path)) continue;
    const files = walkVideos(root.path);
    for (const filePath of files) {
      const key = filePath.toLowerCase();
      if (seen.has(key)) continue;
      seen.add(key);
      try {
        const stat = fs.statSync(filePath);
        discovered.push({ filePath, type: root.type, stat });
      } catch {
        // skip unreadable file
      }
    }
  }

  const toProbe: Array<{ filePath: string; type: 'movie' | 'tv' | 'other' }> = [];
  const items: MediaItem[] = [];

  for (const entry of discovered) {
    const cached = cache[entry.filePath];
    if (cached && cached.sizeBytes === entry.stat.size && Math.abs(cached.mtimeMs - entry.stat.mtimeMs) < 5) {
      items.push(cached);
    } else {
      toProbe.push({ filePath: entry.filePath, type: entry.type });
    }
  }

  // Probe uncached files in parallel batches of 8
  const BATCH_SIZE = 8;
  for (let i = 0; i < toProbe.length; i += BATCH_SIZE) {
    const batch = toProbe.slice(i, i + BATCH_SIZE);
    const probed = await Promise.all(batch.map((b) => probeSingleFile(b.filePath, b.type)));
    for (const item of probed) {
      items.push(item);
      cache[item.filePath] = item;
    }
  }

  // Save updated cache
  try {
    fs.writeFileSync(cachePath, JSON.stringify(cache), 'utf-8');
  } catch {
    // ignore disk cache write errors
  }

  items.sort((a, b) => a.title.localeCompare(b.title));
  return items;
}
