const fs = require('fs');
const path = require('path');
const zlib = require('zlib');

// Pure-Node supersampled PNG + multi-size Windows ICO generator for Luma Player
function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function encodePng(width, height, rgba) {
  const raw = Buffer.alloc(height * (1 + width * 4));
  for (let y = 0; y < height; y++) {
    const rowStart = y * (1 + width * 4);
    raw[rowStart] = 0;
    rgba.copy(raw, rowStart + 1, y * width * 4, (y + 1) * width * 4);
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  return Buffer.concat([
    sig,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', zlib.deflateSync(raw, { level: 9 })),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

function sdRoundedBox(px, py, bx, by, r) {
  const qx = Math.abs(px) - bx + r;
  const qy = Math.abs(py) - by + r;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0) - r;
}

function pointInTriangle(px, py, ax, ay, bx, by, cx, cy) {
  const v0x = cx - ax, v0y = cy - ay;
  const v1x = bx - ax, v1y = by - ay;
  const v2x = px - ax, v2y = py - ay;
  const dot00 = v0x * v0x + v0y * v0y;
  const dot01 = v0x * v1x + v0y * v1y;
  const dot02 = v0x * v2x + v0y * v2y;
  const dot11 = v1x * v1x + v1y * v1y;
  const dot12 = v1x * v2x + v1y * v2y;
  const invDen = 1 / (dot00 * dot11 - dot01 * dot01);
  const u = (dot11 * dot02 - dot01 * dot12) * invDen;
  const v = (dot00 * dot12 - dot01 * dot02) * invDen;
  return u >= 0 && v >= 0 && u + v <= 1;
}

function samplePixel(nx, ny) {
  // Normalized coordinates [-1, 1]
  const bgDist = sdRoundedBox(nx, ny, 0.90, 0.90, 0.34);
  if (bgDist > 0) return [0, 0, 0, 0];

  // Anodized border ring (#262523)
  let r = 10, g = 10, b = 10, a = 255;
  if (bgDist > -0.045) {
    r = 42; g = 40; b = 38;
  }

  // Archival warm-white cinema aperture ring (#EFECE6)
  const distCenter = Math.hypot(nx, ny);
  if (Math.abs(distCenter - 0.59) < 0.038) {
    r = 239; g = 236; b = 230;
  }

  // Kodak-vermilion projection play wedge (#E5482E)
  if (pointInTriangle(nx, ny, -0.15, -0.32, 0.33, 0.0, -0.15, 0.32)) {
    r = 229; g = 72; b = 46;
  }

  return [r, g, b, a];
}

function renderIconPng(size) {
  const rgba = Buffer.alloc(size * size * 4);
  const ss = 4; // 4x4 supersampling for razor-sharp anti-aliasing
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let sr = 0, sg = 0, sb = 0, sa = 0;
      for (let sy = 0; sy < ss; sy++) {
        for (let sx = 0; sx < ss; sx++) {
          const nx = ((x + (sx + 0.5) / ss) / size) * 2 - 1;
          const ny = ((y + (sy + 0.5) / ss) / size) * 2 - 1;
          const [r, g, b, a] = samplePixel(nx, ny);
          sr += r * (a / 255);
          sg += g * (a / 255);
          sb += b * (a / 255);
          sa += a;
        }
      }
      const total = ss * ss;
      const alpha = sa / total;
      const idx = (y * size + x) * 4;
      if (alpha > 0.5) {
        const invA = 255 / alpha;
        rgba[idx] = Math.min(255, Math.round((sr / total) * invA));
        rgba[idx + 1] = Math.min(255, Math.round((sg / total) * invA));
        rgba[idx + 2] = Math.min(255, Math.round((sb / total) * invA));
        rgba[idx + 3] = Math.min(255, Math.round(alpha));
      }
    }
  }
  return encodePng(size, size, rgba);
}

function buildIco(pngBuffers) {
  const count = pngBuffers.length;
  const header = Buffer.alloc(6);
  header.writeUInt16LE(0, 0);
  header.writeUInt16LE(1, 2); // ICO
  header.writeUInt16LE(count, 4);

  const dirEntries = [];
  let offset = 6 + count * 16;
  for (const { size, buf } of pngBuffers) {
    const entry = Buffer.alloc(16);
    entry[0] = size >= 256 ? 0 : size;
    entry[1] = size >= 256 ? 0 : size;
    entry[2] = 0;
    entry[3] = 0;
    entry.writeUInt16LE(1, 4);
    entry.writeUInt16LE(32, 6);
    entry.writeUInt32LE(buf.length, 8);
    entry.writeUInt32LE(offset, 12);
    dirEntries.push(entry);
    offset += buf.length;
  }
  return Buffer.concat([header, ...dirEntries, ...pngBuffers.map((p) => p.buf)]);
}

const outDir = path.join(__dirname, '..', 'build');
if (!fs.existsSync(outDir)) fs.mkdirSync(outDir, { recursive: true });

const sizes = [256, 128, 64, 48, 32, 16];
const pngs = sizes.map((size) => ({ size, buf: renderIconPng(size) }));

fs.writeFileSync(path.join(outDir, 'icon.png'), pngs[0].buf);
fs.writeFileSync(path.join(outDir, 'icon.ico'), buildIco(pngs));
console.log('Generated build/icon.png (256x256) and build/icon.ico (multi-size 16..256)');
