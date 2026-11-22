import fs from 'fs';
import path from 'path';
import os from 'os';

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
  episodes: Record<string, OnlineEpisodeMetadata>; // key: "S01E01"
  source: string;
  fetchedAt: number;
}

export interface OnlineMetadataCache {
  movies: Record<string, OnlineMovieMetadata>; // key: normalized title|year
  tvShows: Record<string, OnlineTvShowMetadata>; // key: normalized showTitle
}

function getCachePath(): string {
  const dir = path.join(os.homedir(), '.luma-player');
  if (!fs.existsSync(dir)) fs.mkdirSync(dir, { recursive: true });
  return path.join(dir, 'online-metadata-v1.json');
}

export function loadOnlineMetadataCache(): OnlineMetadataCache {
  const p = getCachePath();
  if (fs.existsSync(p)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(p, 'utf-8'));
      return {
        movies: parsed.movies || {},
        tvShows: parsed.tvShows || {},
      };
    } catch {}
  }
  return { movies: {}, tvShows: {} };
}

function saveOnlineMetadataCache(cache: OnlineMetadataCache) {
  try {
    fs.writeFileSync(getCachePath(), JSON.stringify(cache, null, 2), 'utf-8');
  } catch {}
}

function stripHtml(html?: string | null): string {
  if (!html) return '';
  return html
    .replace(/<[^>]+>/g, ' ')
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#39;|&apos;/g, "'")
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/\s+/g, ' ')
    .trim();
}

export function makeMovieCacheKey(title: string, year?: number): string {
  return `${title.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim()}|${year || ''}`;
}

export function makeTvCacheKey(showTitle: string): string {
  return showTitle.toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
}

function makeEpKey(season: number, episode: number): string {
  return `S${String(season).padStart(2, '0')}E${String(episode).padStart(2, '0')}`;
}

function parseCreditsFromExtract(extract: string): { director?: string; writer?: string; actors?: string } {
  const out: { director?: string; writer?: string; actors?: string } = {};
  const dirMatch = extract.match(/directed by ([A-Z][A-Za-z.\s'-]+?)(?:\s+and\s+written|\s+from\s+a|,|\.)/i);
  if (dirMatch) out.director = dirMatch[1].trim();
  const wrMatch = extract.match(/written by ([A-Z][A-Za-z.\s'-]+?)(?:,|\.| and |\s+based)/i);
  if (wrMatch) out.writer = wrMatch[1].trim();
  const starMatch = extract.match(/(?:stars|starring) ([A-Z][A-Za-z.\s,'-]+?)(?:\.| as |\s+in\s+)/i);
  if (starMatch) out.actors = starMatch[1].trim().replace(/,$/, '');
  return out;
}

export async function fetchMovieMetadata(
  title: string,
  year?: number,
  force = false,
): Promise<OnlineMovieMetadata | null> {
  const cache = loadOnlineMetadataCache();
  const key = makeMovieCacheKey(title, year);
  if (!force && cache.movies[key]) {
    return cache.movies[key];
  }

  let result: OnlineMovieMetadata = { source: '', fetchedAt: Date.now() };
  const cleanTitle = title.replace(/\s*-\s*/g, ': ').trim();

  // 1. iTunes Search API (free, no key: full studio synopsis, genre, director, content rating)
  try {
    const res = await fetch(
      `https://itunes.apple.com/search?media=movie&entity=movie&limit=10&term=${encodeURIComponent(cleanTitle)}`,
      { headers: { 'User-Agent': 'LumaPlayer/1.0' } },
    );
    if (res.ok) {
      const data: any = await res.json();
      const candidates: any[] = data.results || [];
      const normTarget = title.toLowerCase().replace(/[^a-z0-9]/g, '');
      const hit =
        candidates.find((c) => {
          const rYear = c.releaseDate ? Number(String(c.releaseDate).slice(0, 4)) : 0;
          const normName = String(c.trackName || '').toLowerCase().replace(/[^a-z0-9]/g, '');
          const yearOk = !year || Math.abs(rYear - year) <= 1;
          return yearOk && (normName.includes(normTarget) || normTarget.includes(normName));
        }) ||
        (year
          ? candidates.find((c) => c.releaseDate && Math.abs(Number(String(c.releaseDate).slice(0, 4)) - year) <= 1)
          : candidates[0]);

      if (hit) {
        result.summary = hit.longDescription || hit.shortDescription || undefined;
        result.genre = hit.primaryGenreName || undefined;
        result.director = hit.artistName || undefined;
        result.contentRating = hit.contentAdvisoryRating || undefined;
        result.source = 'iTunes';
      }
    }
  } catch {
    // fall through to Wikipedia
  }

  // 2. Wikipedia Search & REST Summary API (catches 2025/2026 films & fills missing summary/credits)
  if (!result.summary || !result.director) {
    try {
      const q = `${cleanTitle} ${year || ''} film`.trim();
      const searchRes = await fetch(
        `https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(q)}&format=json&srlimit=4`,
        { headers: { 'User-Agent': 'LumaPlayer/1.0 (desktop media player)' } },
      );
      if (searchRes.ok) {
        const searchData: any = await searchRes.json();
        const hits: any[] = searchData?.query?.search || [];
        const best =
          hits.find((h) => /film/i.test(String(h.title || '')) && (!year || String(h.title || '').includes(String(year)))) ||
          hits.find((h) => /film/i.test(String(h.title || ''))) ||
          hits[0];

        if (best?.title) {
          const sumRes = await fetch(
            `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(best.title)}`,
            { headers: { 'User-Agent': 'LumaPlayer/1.0 (desktop media player)' } },
          );
          if (sumRes.ok) {
            const sumData: any = await sumRes.json();
            const extract = String(sumData.extract || '').trim();
            if (extract) {
              if (!result.summary) result.summary = extract;
              const credits = parseCreditsFromExtract(extract);
              if (!result.director && credits.director) result.director = credits.director;
              if (!result.writer && credits.writer) result.writer = credits.writer;
              if (!result.actors && credits.actors) result.actors = credits.actors;
              result.source = result.source ? `${result.source} + Wikipedia` : 'Wikipedia';
            }
          }
        }
      }
    } catch {
      // ignore network errors
    }
  }

  if (!result.summary && !result.director && !result.genre) {
    return null;
  }

  cache.movies[key] = result;
  saveOnlineMetadataCache(cache);
  return result;
}

export async function fetchTvShowBundle(showTitle: string, force = false): Promise<OnlineTvShowMetadata | null> {
  const cache = loadOnlineMetadataCache();
  const key = makeTvCacheKey(showTitle);
  if (!force && cache.tvShows[key]) {
    return cache.tvShows[key];
  }

  try {
    const cleanShow = showTitle.replace(/\s*\(\d{4}\)\s*$/, '').trim();
    const colonShow = cleanShow.replace(/\s+-\s+/g, ': ');
    const queries = Array.from(new Set([colonShow, cleanShow, cleanShow.replace(/\s+-\s+/g, ' ')]));

    let tv: any = null;
    for (const q of queries) {
      const res = await fetch(
        `https://api.tvmaze.com/singlesearch/shows?q=${encodeURIComponent(q)}&embed[]=seasons&embed[]=episodes&embed[]=cast`,
        { headers: { 'User-Agent': 'LumaPlayer/1.0' } },
      );
      if (res.ok) {
        tv = await res.json();
        if (tv?.name) break;
      }
    }

    // Fallback to TVmaze fuzzy search + full show embed
    if (!tv) {
      const searchRes = await fetch(
        `https://api.tvmaze.com/search/shows?q=${encodeURIComponent(colonShow)}`,
        { headers: { 'User-Agent': 'LumaPlayer/1.0' } },
      );
      if (searchRes.ok) {
        const list: any[] = await searchRes.json();
        const bestId = list?.[0]?.show?.id;
        if (bestId) {
          const fullRes = await fetch(
            `https://api.tvmaze.com/shows/${bestId}?embed[]=seasons&embed[]=episodes&embed[]=cast`,
            { headers: { 'User-Agent': 'LumaPlayer/1.0' } },
          );
          if (fullRes.ok) tv = await fullRes.json();
        }
      }
    }

    if (!tv || !tv.name) return null;

    const seasons: Record<number, OnlineSeasonMetadata> = {};
    for (const s of tv._embedded?.seasons || []) {
      const num = Number(s.number || 0);
      if (num > 0) {
        seasons[num] = {
          seasonNumber: num,
          name: s.name || `Season ${num}`,
          summary: stripHtml(s.summary) || undefined,
          premiereDate: s.premiereDate || undefined,
          endDate: s.endDate || undefined,
          episodeCount: s.episodeOrder ? Number(s.episodeOrder) : undefined,
          imageUrl: s.image?.medium || s.image?.original || undefined,
        };
      }
    }

    const episodes: Record<string, OnlineEpisodeMetadata> = {};
    for (const ep of tv._embedded?.episodes || []) {
      const s = Number(ep.season || 0);
      const e = Number(ep.number || 0);
      if (s > 0 && e > 0) {
        episodes[makeEpKey(s, e)] = {
          season: s,
          episode: e,
          title: ep.name || undefined,
          summary: stripHtml(ep.summary) || undefined,
          airdate: ep.airdate || undefined,
          rating: ep.rating?.average ? String(ep.rating.average) : undefined,
          runtime: ep.runtime ? Number(ep.runtime) : undefined,
          imageUrl: ep.image?.medium || ep.image?.original || undefined,
        };
      }
    }

    const castNames = Array.from(
      new Set<string>(
        (tv._embedded?.cast || [])
          .map((c: any) => String(c.person?.name || '').trim())
          .filter(Boolean),
      ),
    ).slice(0, 8);

    const bundle: OnlineTvShowMetadata = {
      showTitle: tv.name,
      summary: stripHtml(tv.summary) || undefined,
      genres: Array.isArray(tv.genres) ? tv.genres : undefined,
      rating: tv.rating?.average ? String(tv.rating.average) : undefined,
      network: tv.network?.name || tv.webChannel?.name || undefined,
      status: tv.status || undefined,
      premiered: tv.premiered || undefined,
      cast: castNames.length > 0 ? castNames : undefined,
      imageUrl: tv.image?.original || tv.image?.medium || undefined,
      seasons,
      episodes,
      source: 'TVmaze',
      fetchedAt: Date.now(),
    };

    cache.tvShows[key] = bundle;
    saveOnlineMetadataCache(cache);
    return bundle;
  } catch {
    return null;
  }
}
