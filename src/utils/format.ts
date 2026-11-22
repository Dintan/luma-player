import { AudioTrackMeta, MediaItem } from '../types/media';

export function formatTimecode(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return '00:00';
  const total = Math.floor(sec);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const pad = (n: number) => String(n).padStart(2, '0');
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

export function formatDurationShort(sec: number): string {
  if (!Number.isFinite(sec) || sec <= 0) return '';
  const totalMin = Math.round(sec / 60);
  const h = Math.floor(totalMin / 60);
  const m = totalMin % 60;
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return '';
  const gb = bytes / (1024 * 1024 * 1024);
  if (gb >= 1) return `${gb.toFixed(gb >= 10 ? 1 : 2)} GB`;
  return `${Math.round(bytes / (1024 * 1024))} MB`;
}

export function formatResolution(w: number, h: number): string {
  if (w >= 3800 || h >= 2000) return '4K';
  if (w >= 2500 || h >= 1400) return '1440p';
  if (w >= 1800 || h >= 1000) return '1080p';
  if (w >= 1200 || h >= 700) return '720p';
  return h > 0 ? `${h}p` : '';
}

export function formatVideoCodec(codec: string, bitDepth: number): string {
  const c = (codec || '').toLowerCase();
  const label =
    c === 'hevc' || c === 'h265' ? 'HEVC' :
    c === 'h264' || c === 'avc' ? 'H.264' :
    c === 'av1' ? 'AV1' :
    c.toUpperCase();
  return bitDepth >= 10 ? `${label} ${bitDepth}b` : label;
}

export function formatAudioBadge(track?: AudioTrackMeta): string {
  if (!track) return '';
  const c = track.codec.toLowerCase();
  let name = c.toUpperCase();
  if (c === 'truehd') name = 'TrueHD';
  else if (c === 'eac3') name = 'E-AC-3';
  else if (c === 'ac3') name = 'AC-3';
  else if (c === 'dts') name = track.profile.includes('MA') ? 'DTS-HD MA' : 'DTS';
  else if (c === 'aac') name = 'AAC';
  else if (c === 'opus') name = 'Opus';
  else if (c === 'flac') name = 'FLAC';
  return track.channelLayout ? `${name} ${track.channelLayout}` : name;
}

export function formatSubCodec(codec: string): string {
  const c = (codec || '').toLowerCase();
  if (c === 'subrip' || c === 'srt') return 'SRT';
  if (c === 'hdmv_pgs_subtitle' || c === 'pgs') return 'PGS';
  if (c === 'dvd_subtitle') return 'VobSub';
  if (c === 'ass' || c === 'ssa') return 'ASS';
  return c.toUpperCase();
}

// Deterministic rich cinema gradient palette per title for offline poster cards
const CARD_PALETTES = [
  ['#1d2438', '#0d1019', '#f0a848'],
  ['#251b2e', '#100c17', '#7b8bff'],
  ['#18292b', '#0b1214', '#4ecdc4'],
  ['#2c1e1a', '#130c0b', '#e07a5f'],
  ['#1d261e', '#0c110d', '#98c379'],
  ['#262018', '#110e0a', '#e5c07b'],
];

export function getTitlePalette(title: string): [string, string, string] {
  let hash = 0;
  for (let i = 0; i < title.length; i++) {
    hash = (hash * 31 + title.charCodeAt(i)) >>> 0;
  }
  return CARD_PALETTES[hash % CARD_PALETTES.length] as [string, string, string];
}

export function getItemDisplayTitle(item: MediaItem): string {
  if (item.folderType === 'tv' && item.showTitle) {
    const se = `S${String(item.season || 1).padStart(2, '0')}E${String(item.episode || 1).padStart(2, '0')}`;
    return `${item.showTitle} — ${se} ${item.episodeTitle || ''}`.trim();
  }
  return item.year ? `${item.title} (${item.year})` : item.title;
}
