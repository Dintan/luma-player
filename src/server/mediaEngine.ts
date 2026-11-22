import fs from 'fs';
import path from 'path';
import os from 'os';
import crypto from 'crypto';
import { spawn, execFile, ChildProcess } from 'child_process';
import { probeSingleFile } from './mediaScanner';

interface HttpReq {
  query: Record<string, unknown>;
  on: (event: string, cb: () => void) => void;
}
interface HttpRes {
  status: (code: number) => HttpRes;
  json: (body: unknown) => void;
  send: (body: string | Buffer) => void;
  setHeader: (name: string, value: string) => void;
  on: (event: string, cb: () => void) => void;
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

let cachedDevices: RenderDeviceInfo[] | null = null;
const activeStreams = new Set<ChildProcess>();

export function resolveFfmpegPath(): string {
  const candidates: string[] = [];
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const ffStatic = require('ffmpeg-static');
    if (typeof ffStatic === 'string' && ffStatic) {
      candidates.push(ffStatic.replace('app.asar', 'app.asar.unpacked'), ffStatic);
    }
  } catch {
    // ignore
  }
  const resPath = (process as NodeJS.Process & { resourcesPath?: string }).resourcesPath;
  if (resPath) {
    candidates.push(
      path.join(resPath, 'app.asar.unpacked', 'node_modules', 'ffmpeg-static', 'ffmpeg.exe'),
      path.join(resPath, 'ffmpeg.exe'),
    );
  }
  candidates.push(path.join(process.cwd(), 'node_modules', 'ffmpeg-static', 'ffmpeg.exe'));
  for (const c of candidates) {
    if (c && fs.existsSync(c)) return c;
  }
  return 'ffmpeg';
}

function execFileAsync(cmd: string, args: string[], timeout = 4500): Promise<string> {
  return new Promise((resolve, reject) => {
    execFile(cmd, args, { timeout, windowsHide: true, maxBuffer: 4 * 1024 * 1024 }, (err, stdout) => {
      if (err) return reject(err);
      resolve(stdout ? String(stdout) : '');
    });
  });
}

async function queryWindowsGpusAsync(): Promise<Array<{ name: string; vendor: string }>> {
  try {
    const out = (
      await execFileAsync(
        'powershell',
        ['-NoProfile', '-Command', 'Get-CimInstance Win32_VideoController | Select-Object Name, AdapterCompatibility | ConvertTo-Json -Compress'],
        4000,
      )
    ).trim();
    if (!out) return [];
    const parsed = JSON.parse(out);
    const list = Array.isArray(parsed) ? parsed : [parsed];
    return list.map((g: any) => ({
      name: String(g.Name || ''),
      vendor: String(g.AdapterCompatibility || ''),
    }));
  } catch {
    return [];
  }
}

async function testEncoderAsync(ffmpeg: string, encoder: string): Promise<boolean> {
  try {
    await execFileAsync(
      ffmpeg,
      ['-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=256x256:d=0.05', '-frames:v', '1', '-c:v', encoder, '-f', 'null', '-'],
      4500,
    );
    return true;
  } catch {
    return false;
  }
}

let devicesPromise: Promise<RenderDeviceInfo[]> | null = null;

export async function getAvailableRenderDevices(): Promise<RenderDeviceInfo[]> {
  if (cachedDevices) return cachedDevices;
  if (devicesPromise) return devicesPromise;

  devicesPromise = (async () => {
    const ffmpeg = resolveFfmpegPath();
    const [gpus, hasNvenc, hasAmf, hasQsv] = await Promise.all([
      queryWindowsGpusAsync(),
      testEncoderAsync(ffmpeg, 'h264_nvenc'),
      testEncoderAsync(ffmpeg, 'h264_amf'),
      testEncoderAsync(ffmpeg, 'h264_qsv'),
    ]);

    const nvidiaGpu = gpus.find((g) => /nvidia/i.test(g.name) || /nvidia/i.test(g.vendor))?.name;
    const amdGpu = gpus.find((g) => /amd|radeon/i.test(g.name) || /amd|advanced micro/i.test(g.vendor))?.name;
    const intelGpu = gpus.find((g) => /intel/i.test(g.name) || /intel/i.test(g.vendor))?.name;

    const devices: RenderDeviceInfo[] = [
      {
        id: 'auto',
        name: `Auto (${hasNvenc ? nvidiaGpu || 'NVIDIA NVENC' : hasAmf ? amdGpu || 'AMD AMF' : hasQsv ? intelGpu || 'Intel QuickSync' : 'CPU'})`,
        vendor: 'auto',
        available: true,
        gpuName: hasNvenc ? nvidiaGpu : hasAmf ? amdGpu : intelGpu,
        powerPreference: 'high-performance',
      },
    ];

    if (hasNvenc || nvidiaGpu) {
      devices.push({
        id: 'nvenc',
        name: nvidiaGpu ? `${nvidiaGpu} (NVENC)` : 'NVIDIA GPU (NVENC)',
        vendor: 'nvidia',
        available: hasNvenc,
        gpuName: nvidiaGpu,
        powerPreference: 'high-performance',
      });
    }

    if (hasAmf || amdGpu) {
      devices.push({
        id: 'amf',
        name: amdGpu ? `${amdGpu} (AMF)` : 'AMD GPU (AMF)',
        vendor: 'amd',
        available: hasAmf,
        gpuName: amdGpu,
        powerPreference: 'high-performance',
      });
    }

    if (hasQsv || intelGpu) {
      devices.push({
        id: 'qsv',
        name: intelGpu ? `${intelGpu} (QuickSync iGPU)` : 'Intel Integrated GPU (QuickSync)',
        vendor: 'intel',
        available: hasQsv,
        gpuName: intelGpu,
        powerPreference: 'low-power',
      });
    }

    devices.push({
      id: 'cpu',
      name: 'CPU Software Renderer (libx264)',
      vendor: 'cpu',
      available: true,
      powerPreference: 'default',
    });

    cachedDevices = devices;
    return devices;
  })();

  return devicesPromise;
}

async function resolveEncoderForDevice(device: RenderDeviceId): Promise<'h264_nvenc' | 'h264_amf' | 'h264_qsv' | 'libx264'> {
  const devices = await getAvailableRenderDevices();
  const isAvail = (id: RenderDeviceId) => devices.some((d) => d.id === id && d.available);

  if (device === 'nvenc' && isAvail('nvenc')) return 'h264_nvenc';
  if (device === 'amf' && isAvail('amf')) return 'h264_amf';
  if (device === 'qsv' && isAvail('qsv')) return 'h264_qsv';
  if (device === 'cpu') return 'libx264';

  if (isAvail('nvenc')) return 'h264_nvenc';
  if (isAvail('amf')) return 'h264_amf';
  if (isAvail('qsv')) return 'h264_qsv';
  return 'libx264';
}

export function killAllActiveStreams() {
  for (const proc of activeStreams) {
    try {
      proc.kill('SIGKILL');
    } catch {}
  }
  activeStreams.clear();
}

function resolveFfprobeForSync(): string {
  try {
    // eslint-disable-next-line @typescript-eslint/no-var-requires
    const fp = require('ffprobe-static');
    if (fp?.path) {
      const unpacked = fp.path.replace('app.asar', 'app.asar.unpacked');
      if (fs.existsSync(unpacked)) return unpacked;
      if (fs.existsSync(fp.path)) return fp.path;
    }
  } catch {}
  return 'ffprobe';
}

/**
 * Finds the exact video keyframe PTS at or just before targetSec so that
 * `-c:v copy` and decoded audio start at the exact same timestamp (0ms A/V drift!).
 */
async function snapToKeyframeSec(filePath: string, targetSec: number): Promise<number> {
  if (targetSec <= 0.5) return 0;
  try {
    const fp = resolveFfprobeForSync();
    const lo = Math.max(0, targetSec - 12);
    const hi = targetSec + 2;
    const out = (
      await execFileAsync(
        fp,
        [
          '-v', 'error',
          '-select_streams', 'v:0',
          '-skip_frame', 'nokey',
          '-read_intervals', `${lo.toFixed(2)}%${hi.toFixed(2)}`,
          '-show_entries', 'packet=pts_time',
          '-of', 'csv=p=0',
          filePath,
        ],
        2500,
      )
    ).trim();
    const ptsList = out
      .split(/\r?\n/)
      .map(Number)
      .filter((n) => Number.isFinite(n) && n <= targetSec + 0.05);
    if (ptsList.length > 0) {
      return Math.max(0, ptsList[ptsList.length - 1]);
    }
  } catch {
    // fall back to requested targetSec
  }
  return targetSec;
}

export async function handleVideoStream(req: HttpReq, res: HttpRes) {
  const filePath = String(req.query.path || '');
  const startSec = Math.max(0, Number(req.query.start || 0));
  const audioIdx = Math.max(0, Number(req.query.audio || 0));
  const mode = String(req.query.mode || 'direct');
  const device = (String(req.query.device || 'auto') as RenderDeviceId) || 'auto';
  const burnSub = req.query.burnSub !== undefined && req.query.burnSub !== '' ? Number(req.query.burnSub) : -1;

  if (!filePath || !fs.existsSync(filePath)) {
    res.status(404).json({ error: 'Video file not found' });
    return;
  }

  const meta = await probeSingleFile(filePath, 'other');
  const ffmpeg = resolveFfmpegPath();
  const codec = (meta.video.codec || '').toLowerCase();
  const isHdr = meta.video.isHdr;
  const canDirectCopy = mode === 'direct' && burnSub < 0 && (codec === 'h264' || codec === 'hevc' || codec === 'av1');

  const args: string[] = ['-hide_banner', '-loglevel', 'error', '-fflags', '+discardcorrupt'];
  if (startSec > 0) {
    // Snap direct-copy seeks to the exact video keyframe PTS asynchronously (0ms UI block!)
    const alignedStart = canDirectCopy ? await snapToKeyframeSec(filePath, startSec) : startSec;
    if (alignedStart > 0) {
      args.push('-ss', alignedStart.toFixed(6));
    }
  }
  args.push('-i', filePath);

  let chosenEncoder = 'copy';
  if (canDirectCopy) {
    // ZERO CPU VIDEO RE-ENCODING (300-700+ FPS remux, zero stutter even on 4K60 10-bit!)
    args.push('-map', '0:v:0', '-c:v', 'copy');
    if (codec === 'hevc') {
      args.push('-tag:v', 'hvc1');
      if (isHdr) {
        // Raw PQ passthrough: flip primaries/transfer header to BT.709 while keeping BT.2020 YUV matrix (9)
        args.push('-bsf:v', 'hevc_metadata=colour_primaries=1:transfer_characteristics=1');
      }
    } else if (codec === 'av1' && isHdr) {
      args.push('-bsf:v', 'av1_metadata=color_primaries=1:transfer_characteristics=1');
    }
  } else {
    const encoder = await resolveEncoderForDevice(device);
    chosenEncoder = encoder;
    const outW = meta.video.width > 1920 ? 1920 : (meta.video.width || 1920);
    const outH = meta.video.width > 1920 && meta.video.height > 0
      ? Math.round((meta.video.height * 1920) / meta.video.width / 2) * 2
      : (meta.video.height || 1080);

    const scalePrefix = meta.video.width > 1920 ? `scale=${outW}:${outH},` : '';

    if (burnSub >= 0) {
      // Aspect-ratio-preserving bitmap subtitle overlay (PGS / VobSub) with eof_action=pass for lock-step A/V sync
      const filterGraph =
        `[0:v:0]${scalePrefix}setsar=1,format=yuv420p[vbase];` +
        `[0:s:${burnSub}]setsar=1,scale=w='if(gt(a,${outW}/${outH}),${outW},-2)':h='if(gt(a,${outW}/${outH}),-2,${outH})':flags=lanczos[sub_s];` +
        `[vbase][sub_s]overlay=(W-w)/2:(H-h):eof_action=pass[vout]`;
      args.push('-filter_complex', filterGraph, '-map', '[vout]');
    } else {
      args.push('-map', '0:v:0', '-vf', `${scalePrefix}format=yuv420p`);
    }

    if (encoder === 'h264_nvenc') {
      args.push('-c:v', 'h264_nvenc', '-preset', 'p1', '-tune', 'll', '-bf', '0', '-rc', 'vbr', '-cq', '20', '-b:v', '0');
    } else if (encoder === 'h264_amf') {
      args.push('-c:v', 'h264_amf', '-quality', 'speed', '-bf', '0', '-rc', 'cqp', '-qp_i', '20', '-qp_p', '21');
    } else if (encoder === 'h264_qsv') {
      args.push('-c:v', 'h264_qsv', '-preset', 'veryfast', '-bf', '0', '-global_quality', '21');
    } else {
      args.push('-c:v', 'libx264', '-preset', 'ultrafast', '-tune', 'zerolatency', '-crf', '20');
    }
    args.push('-pix_fmt', 'yuv420p', '-fps_mode', 'cfr', '-g', '48');
  }

  // Universal audio decode (TrueHD 7.1, DTS-HD MA, E-AC-3, AC-3, AAC, Opus -> crisp 320k stereo AAC)
  // NOTE: Do NOT force first_pts=0 here—let -avoid_negative_ts make_zero shift both streams together!
  if (meta.audioTracks.length > 0) {
    const safeAudioIdx = Math.min(audioIdx, meta.audioTracks.length - 1);
    args.push(
      '-map', `0:a:${safeAudioIdx}?`,
      '-c:a', 'aac',
      '-b:a', '320k',
      '-ac', '2',
      '-ar', '48000',
      '-af', 'aresample=async=1',
    );
  } else {
    args.push('-an');
  }

  args.push(
    '-avoid_negative_ts', 'make_zero',
    '-max_interleave_delta', '0',
    '-movflags', 'frag_keyframe+empty_moov+default_base_moof',
    '-f', 'mp4',
    'pipe:1',
  );

  res.setHeader('Content-Type', 'video/mp4');
  res.setHeader('Cache-Control', 'no-store');
  res.setHeader('X-Luma-Video-Mode', canDirectCopy ? `direct-copy-${codec}` : `hw-${chosenEncoder}`);

  const proc = spawn(ffmpeg, args, { stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true });
  activeStreams.add(proc);

  proc.stdout.pipe(res as unknown as NodeJS.WritableStream);

  const cleanup = () => {
    if (activeStreams.has(proc)) {
      activeStreams.delete(proc);
      try {
        proc.kill('SIGKILL');
      } catch {}
    }
  };

  req.on('close', cleanup);
  res.on('close', cleanup);
  proc.on('exit', () => activeStreams.delete(proc));
  proc.on('error', cleanup);
}

export function handleSubtitleExtract(req: HttpReq, res: HttpRes) {
  const filePath = String(req.query.path || '');
  const subIdx = Math.max(0, Number(req.query.index || 0));
  const startSec = Math.max(0, Number(req.query.start || 0));
  const externalPath = String(req.query.external || '');

  const ffmpeg = resolveFfmpegPath();

  if (externalPath && fs.existsSync(externalPath)) {
    const ext = path.extname(externalPath).toLowerCase();
    if (ext === '.vtt') {
      res.setHeader('Content-Type', 'text/vtt; charset=utf-8');
      res.send(fs.readFileSync(externalPath, 'utf-8'));
      return;
    }
    const proc = spawn(ffmpeg, ['-hide_banner', '-loglevel', 'error', '-i', externalPath, '-f', 'webvtt', 'pipe:1'], {
      stdio: ['ignore', 'pipe', 'ignore'],
      windowsHide: true,
    });
    res.setHeader('Content-Type', 'text/vtt; charset=utf-8');
    proc.stdout.pipe(res as unknown as NodeJS.WritableStream);
    req.on('close', () => { try { proc.kill('SIGKILL'); } catch {} });
    return;
  }

  if (!filePath || !fs.existsSync(filePath)) {
    res.status(404).send('WEBVTT\n\n');
    return;
  }

  // Fast seek right before current playback timestamp with -copyts so cues stream in <200ms!
  const seekStart = Math.max(0, startSec - 15);
  const args = ['-hide_banner', '-loglevel', 'error'];
  if (seekStart > 0) {
    args.push('-ss', seekStart.toFixed(2), '-copyts');
  }
  args.push('-i', filePath, '-map', `0:s:${subIdx}`, '-f', 'webvtt', 'pipe:1');

  const proc = spawn(ffmpeg, args, { stdio: ['ignore', 'pipe', 'ignore'], windowsHide: true });
  res.setHeader('Content-Type', 'text/vtt; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  proc.stdout.pipe(res as unknown as NodeJS.WritableStream);
  req.on('close', () => { try { proc.kill('SIGKILL'); } catch {} });
}

// Non-blocking concurrency limiter for cover extraction (max 3 concurrent ffmpeg processes)
let activeCoverJobs = 0;
const coverWaitQueue: Array<() => void> = [];
function acquireCoverSlot(): Promise<void> {
  if (activeCoverJobs < 3) {
    activeCoverJobs++;
    return Promise.resolve();
  }
  return new Promise((resolve) => coverWaitQueue.push(() => { activeCoverJobs++; resolve(); }));
}
function releaseCoverSlot() {
  activeCoverJobs = Math.max(0, activeCoverJobs - 1);
  const next = coverWaitQueue.shift();
  if (next) next();
}

function detectImageMime(buf: Buffer): string {
  if (buf.length >= 12 && buf.toString('ascii', 0, 4) === 'RIFF' && buf.toString('ascii', 8, 12) === 'WEBP') {
    return 'image/webp';
  }
  if (buf.length >= 4 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
    return 'image/png';
  }
  return 'image/jpeg';
}

export async function handleCoverExtract(req: HttpReq, res: HttpRes) {
  const filePath = String(req.query.path || '');
  const forceNoCache = req.query.nocache === '1';
  if (!filePath || !fs.existsSync(filePath)) {
    res.status(404).send('Not Found');
    return;
  }

  const coversDir = path.join(os.homedir(), '.luma-player', 'covers');
  if (!fs.existsSync(coversDir)) fs.mkdirSync(coversDir, { recursive: true });

  // Include file mtime & size in cache key so updating covers in Mp3tag immediately refreshes!
  const stat = fs.statSync(filePath);
  const hash = crypto
    .createHash('sha1')
    .update(`v2|${filePath.toLowerCase()}|${Math.floor(stat.mtimeMs)}|${stat.size}`)
    .digest('hex');
  const cachedFile = path.join(coversDir, `${hash}.img`);

  if (!forceNoCache && fs.existsSync(cachedFile) && fs.statSync(cachedFile).size > 256) {
    const data = await fs.promises.readFile(cachedFile);
    res.setHeader('Content-Type', detectImageMime(data));
    res.setHeader('Cache-Control', 'no-cache');
    res.send(data);
    return;
  }

  await acquireCoverSlot();
  try {
    if (forceNoCache || !fs.existsSync(cachedFile) || fs.statSync(cachedFile).size <= 256) {
      if (forceNoCache && fs.existsSync(cachedFile)) {
        try { fs.unlinkSync(cachedFile); } catch {}
      }

      const ffmpeg = resolveFfmpegPath();
      const ffprobe = resolveFfprobeForSync();

      // Inspect streams to pick the exact Mp3tag / Matroska Front Cover (cover.webp / cover.jpg / attached_pic)
      let streams: Array<any> = [];
      try {
        const probeJson = await execFileAsync(ffprobe, ['-v', 'quiet', '-print_format', 'json', '-show_streams', filePath], 3500);
        streams = JSON.parse(probeJson).streams || [];
      } catch {}

      const isImageAttachment = (s: any) =>
        s.codec_type === 'attachment' &&
        (/image/i.test(String(s.tags?.mimetype || '')) || /\.(jpe?g|png|webp)$/i.test(String(s.tags?.filename || '')));
      const isCoverName = (s: any) => /^cover\./i.test(String(s.tags?.filename || ''));

      // Priority 1: Named cover.* attachment (e.g. Dune's cover.webp)
      const namedAttachment = streams.find((s) => isImageAttachment(s) && isCoverName(s));
      // Priority 2: attached_pic === 1 (e.g. Supergirl's cover.jpg, preferring named cover.* or largest)
      const attachedPics = streams.filter((s) => s.disposition?.attached_pic === 1);
      const bestAttachedPic =
        attachedPics.find((s) => isCoverName(s)) ||
        attachedPics.sort((a, b) => (Number(b.width || 0) * Number(b.height || 0)) - (Number(a.width || 0) * Number(a.height || 0)))[0];
      // Priority 3: Any other image attachment
      const anyAttachment = streams.find((s) => isImageAttachment(s));

      if (namedAttachment) {
        try {
          await execFileAsync(
            ffmpeg,
            ['-hide_banner', '-loglevel', 'error', '-y', `-dump_attachment:${namedAttachment.index}`, cachedFile, '-i', filePath],
            4000,
          );
        } catch {}
      }

      if ((!fs.existsSync(cachedFile) || fs.statSync(cachedFile).size <= 256) && bestAttachedPic) {
        try {
          await execFileAsync(
            ffmpeg,
            ['-hide_banner', '-loglevel', 'error', '-y', '-i', filePath, '-map', `0:${bestAttachedPic.index}`, '-frames:v', '1', '-q:v', '2', '-f', 'mjpeg', cachedFile],
            4000,
          );
        } catch {}
      }

      if ((!fs.existsSync(cachedFile) || fs.statSync(cachedFile).size <= 256) && anyAttachment) {
        try {
          await execFileAsync(
            ffmpeg,
            ['-hide_banner', '-loglevel', 'error', '-y', `-dump_attachment:${anyAttachment.index}`, cachedFile, '-i', filePath],
            4000,
          );
        } catch {}
      }
    }
  } finally {
    releaseCoverSlot();
  }

  if (fs.existsSync(cachedFile) && fs.statSync(cachedFile).size > 256) {
    const data = await fs.promises.readFile(cachedFile);
    res.setHeader('Content-Type', detectImageMime(data));
    res.setHeader('Cache-Control', 'no-cache');
    res.send(data);
    return;
  }

  res.status(404).send('No cover');
}
