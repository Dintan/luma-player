/**
 * Luma HDR-to-SDR Tone Mapping Engine
 *
 * Dedicated mathematical HDR10 (SMPTE ST 2084 PQ / ITU-R BT.2020) -> SDR (BT.709 / sRGB)
 * tone-mapping module written in GLSL ES 3.00 + TypeScript.
 *
 * Key color-science fixes:
 *  - Converts BT.2020 -> BT.709 linear primaries with soft out-of-gamut compression
 *    BEFORE highlight roll-off, preventing the +66% red channel gain from oversaturating
 *    skin tones and warm torchlight into neon orange.
 *  - Applies smooth highlight desaturation toward D65 white as luminance approaches peak.
 *  - Provides content-aware smart defaults (`getSmartToneMappingForMedia`) tuned by
 *    codec (AV1 / HEVC / H.264), HDR format (DoVi / HDR10+ / HDR10), and Movie vs TV.
 */

import { MediaItem, ToneMappingSettings } from '../types/media';

// SMPTE ST 2084 (PQ) constants
const PQ_M1 = 2610.0 / 16384.0;
const PQ_M2 = (2523.0 / 4096.0) * 128.0;
const PQ_C1 = 3424.0 / 4096.0;
const PQ_C2 = (2413.0 / 4096.0) * 32.0;
const PQ_C3 = (2392.0 / 4096.0) * 32.0;

export function pqToNits(v: number): number {
  const clamped = Math.max(0, Math.min(1, v));
  if (clamped <= 0) return 0;
  const p = Math.pow(clamped, 1.0 / PQ_M2);
  const num = Math.max(p - PQ_C1, 0);
  const den = Math.max(PQ_C2 - PQ_C3 * p, 1e-6);
  return 10000.0 * Math.pow(num / den, 1.0 / PQ_M1);
}

/**
 * Smart content-aware HDR-to-SDR profile selector based on file metadata
 * (codec, HDR format, mastering luminance, and Movie vs TV).
 */
export function getSmartToneMappingForMedia(item: MediaItem): { settings: ToneMappingSettings; label: string } {
  const codec = (item.video.codec || '').toLowerCase();
  const fmt = item.video.hdrFormat;
  const isTv = item.folderType === 'tv';

  if (!item.video.isHdr) {
    return {
      label: 'SDR Native 1:1',
      settings: {
        preset: 'smart-auto',
        algorithm: 'bt.2446a',
        targetPeak: 230,
        computePeak: false,
        contrastRecovery: 0,
        gamutMapping: 'perceptual',
        brightness: 0,
        contrast: 0,
        gamma: 0,
        saturation: 0,
      },
    };
  }

  // Dolby Vision / HDR10+ Movies (e.g. LOTR, The Odyssey, MI: Dead Reckoning, Spider-Man)
  if (fmt.includes('DoVi') || fmt.includes('Dolby') || fmt.includes('HDR10+')) {
    return {
      label: `Auto · ${fmt} Film`,
      settings: {
        preset: 'smart-auto',
        algorithm: 'bt.2446a',
        targetPeak: 235,
        computePeak: true,
        contrastRecovery: 0.14,
        gamutMapping: 'perceptual',
        brightness: 0,
        contrast: 0,
        gamma: 0,
        saturation: -3,
      },
    };
  }

  // AV1 10-bit 4K HDR10 Movies (e.g. Blade Runner 2049)
  if (codec === 'av1') {
    return {
      label: 'Auto · AV1 HDR10',
      settings: {
        preset: 'smart-auto',
        algorithm: 'spline',
        targetPeak: 230,
        computePeak: true,
        contrastRecovery: 0.18,
        gamutMapping: 'perceptual',
        brightness: 0,
        contrast: 0,
        gamma: 0,
        saturation: -2,
      },
    };
  }

  // TV Shows in HDR (typically mastered closer to 400-1000 nits)
  if (isTv) {
    return {
      label: 'Auto · TV HDR',
      settings: {
        preset: 'smart-auto',
        algorithm: 'bt.2390',
        targetPeak: 215,
        computePeak: true,
        contrastRecovery: 0.12,
        gamutMapping: 'perceptual',
        brightness: 0,
        contrast: 0,
        gamma: 0,
        saturation: -2,
      },
    };
  }

  // Standard 4K/1080p HEVC HDR10 Movies (e.g. Lawrence of Arabia, Doctor Strange MoM)
  return {
    label: 'Auto · HDR10 Cinema',
    settings: {
      preset: 'smart-auto',
      algorithm: 'bt.2446a',
      targetPeak: 230,
      computePeak: true,
      contrastRecovery: 0.16,
      gamutMapping: 'perceptual',
      brightness: 0,
      contrast: 0,
      gamma: 0,
      saturation: -2,
    },
  };
}

export function measurePqFrameStats(rgba: Uint8ClampedArray): { peakNits: number; avgNits: number } {
  const count = rgba.length >> 2;
  if (count === 0) return { peakNits: 650, avgNits: 45 };

  const lumas = new Float32Array(count);
  let sumNits = 0;

  for (let i = 0, p = 0; i < rgba.length; i += 4, p++) {
    const pqMax = Math.max(rgba[i], rgba[i + 1], rgba[i + 2]) / 255.0;
    const pqLuma = (0.2627 * rgba[i] + 0.6780 * rgba[i + 1] + 0.0593 * rgba[i + 2]) / 255.0;
    lumas[p] = pqToNits(pqMax);
    sumNits += pqToNits(pqLuma);
  }

  lumas.sort();
  const p98Idx = Math.min(count - 1, Math.floor(count * 0.98));
  const peakNits = Math.max(220, Math.min(4000, lumas[p98Idx]));
  const avgNits = sumNits / count;

  return { peakNits, avgNits };
}

export const HDR_VERTEX_SHADER = `#version 300 es
in vec2 a_pos;
in vec2 a_uv;
out vec2 v_uv;
void main() {
  v_uv = a_uv;
  gl_Position = vec4(a_pos, 0.0, 1.0);
}
`;

export const HDR_TONEMAP_FRAGMENT_SHADER = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 outColor;

uniform sampler2D u_frame;
uniform int u_isHdr;             // 1 = raw PQ BT.2020 input, 0 = standard SDR BT.709 input
uniform int u_algo;              // 0=spline, 1=bt2446a, 2=bt2390, 3=aces, 4=reinhard, 5=mobius
uniform float u_targetPeak;      // Target SDR display brightness in nits (100..450)
uniform float u_scenePeakNits;   // Dynamic measured scene peak in nits (or static 1000)
uniform float u_contrastRec;     // Highlight contrast recovery (0.0..1.0)
uniform int u_gamutMode;         // 0=perceptual, 1=desaturate, 2=saturation, 3=clip
uniform float u_brightness;      // -0.25..+0.25
uniform float u_contrast;        // 0.75..1.25
uniform float u_gamma;           // 0.75..1.25
uniform float u_saturation;      // 0.50..1.50

const float M1 = 2610.0 / 16384.0;
const float M2 = 2523.0 / 4096.0 * 128.0;
const float C1 = 3424.0 / 4096.0;
const float C2 = 2413.0 / 4096.0 * 32.0;
const float C3 = 2392.0 / 4096.0 * 32.0;

const vec3 LUMA_709 = vec3(0.2126, 0.7152, 0.0722);

// Exact ITU-R BT.2020 linear RGB -> BT.709 linear RGB matrix (column-major)
const mat3 BT2020_TO_BT709 = mat3(
   1.6604910, -0.1245505, -0.0181508,
  -0.5876411,  1.1328999, -0.1005789,
  -0.0728499, -0.0083494,  1.1187297
);

vec3 pqToNits(vec3 pq) {
  vec3 p = pow(max(pq, 0.0), vec3(1.0 / M2));
  vec3 num = max(p - C1, 0.0);
  vec3 den = max(C2 - C3 * p, 1e-6);
  return 10000.0 * pow(num / den, vec3(1.0 / M1));
}

float nitsToPq(float nits) {
  float y = pow(max(nits, 0.0) / 10000.0, M1);
  return pow((C1 + C2 * y) / (1.0 + C3 * y), M2);
}

vec3 linearToSrgb(vec3 c) {
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(max(c, 0.0), vec3(1.0 / 2.4)) - 0.055;
  return mix(lo, hi, step(vec3(0.0031308), c));
}

// 0: Cinema Bright Spline (maps diffuse SDR white brightly so dark/sunset HDR scenes are never murky!)
float tmSpline(float nits, float peakNits, float targetPeak) {
  // Higher targetPeak intuitively lifts diffuse exposure (240 nits -> ~95 nit diffuse white)
  float diffuseWhite = clamp(24000.0 / max(targetPeak, 100.0), 55.0, 180.0);
  float x = nits / diffuseWhite;
  float maxX = max(peakNits / diffuseWhite, 2.0);
  float knee = 0.55;
  if (x <= knee) {
    // Gentle cinema toe lift so dark HDR scenes (5..40 nits) stay rich and visible
    return x * (1.12 - 0.12 * (x / knee));
  }
  float t = (x - knee) / max(maxX - knee, 0.001);
  return clamp(knee + (1.0 - knee) * (t / (t + 0.38)), 0.0, 1.0);
}

// 1: ITU-R BT.2446 Method A (calibrated diffuse white so twilight/dark HDR scenes stay bright & natural)
float tmBt2446a(float nits, float peakNits, float targetPeak) {
  float diffuseWhite = clamp(24500.0 / max(targetPeak, 100.0), 60.0, 180.0);
  float gain = 203.0 / diffuseWhite;
  float refPeak = max(peakNits * 0.75, 450.0);
  float lHdr = clamp((nits * gain) / refPeak, 0.0, 1.0);
  float pHdr = 1.0 + 32.0 * pow(refPeak / 10000.0, 1.0 / 2.4);
  float pSdr = 1.0 + 32.0 * pow(203.0 / 10000.0, 1.0 / 2.4);
  float yP = log(1.0 + (pHdr - 1.0) * lHdr) / log(pHdr);
  float yC = yP <= 0.7399 ? (yP * 1.0770) :
             yP < 0.9909  ? (-1.1510 * yP * yP + 2.7811 * yP - 0.6302) :
                            (0.5 * yP + 0.5);
  float ySdr = (pow(pSdr, yC) - 1.0) / max(pSdr - 1.0, 0.001);
  return clamp(ySdr, 0.0, 1.0);
}

// 2: ITU-R BT.2390 Hermite EETF (with proper diffuse exposure scaling)
float tmBt2390(float nits, float peakNits, float targetPeak) {
  float diffuseWhite = clamp(25000.0 / max(targetPeak, 100.0), 65.0, 185.0);
  float scaledNits = nits * (203.0 / diffuseWhite);
  float maxLum = nitsToPq(max(peakNits, 600.0));
  float dstMax = nitsToPq(260.0);
  float e1 = nitsToPq(scaledNits) / max(maxLum, 0.001);
  float maxL = dstMax / max(maxLum, 0.001);
  float ks = 1.5 * maxL - 0.5;
  float e2 = e1;
  if (e1 > ks) {
    float t = clamp((e1 - ks) / max(1.0 - ks, 0.001), 0.0, 1.0);
    float t2 = t * t;
    float t3 = t2 * t;
    e2 = (2.0 * t3 - 3.0 * t2 + 1.0) * ks
       + (t3 - 2.0 * t2 + t) * (1.0 - ks)
       + (-2.0 * t3 + 3.0 * t2) * maxL;
  }
  float outPq = e2 * maxLum;
  float p = pow(max(outPq, 0.0), 1.0 / M2);
  float num = max(p - C1, 0.0);
  float den = max(C2 - C3 * p, 1e-6);
  float outNits = 10000.0 * pow(num / den, 1.0 / M1);
  return clamp(outNits / 260.0, 0.0, 1.0);
}

// 3: ACES Filmic
vec3 tmAces(vec3 nits709, float targetPeak) {
  float diffuseWhite = clamp(23500.0 / max(targetPeak, 100.0), 55.0, 175.0);
  vec3 x = (nits709 / diffuseWhite) * 0.85;
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// 4: Extended Reinhard
float tmReinhard(float nits, float peakNits, float targetPeak) {
  float diffuseWhite = clamp(24000.0 / max(targetPeak, 100.0), 55.0, 180.0);
  float x = nits / diffuseWhite;
  float wp = max(peakNits / diffuseWhite, 2.2);
  return clamp((x * (1.0 + x / (wp * wp))) / (1.0 + x), 0.0, 1.0);
}

// 5: Mobius
float tmMobius(float nits, float peakNits, float targetPeak) {
  float diffuseWhite = clamp(24000.0 / max(targetPeak, 100.0), 55.0, 180.0);
  float x = nits / diffuseWhite;
  float peak = max(peakNits / diffuseWhite, 2.0);
  float j = 0.52;
  if (x <= j) return x;
  float a = -j * j * (peak - 1.0) / (j * j - 2.0 * j + peak);
  float b = (j * j - 2.0 * j * peak + peak) / max(peak - 1.0, 0.001);
  return clamp((b * b + 2.0 * b * j + j * j) / max(b - a, 0.001) * (x + a) / (x + b), 0.0, 1.0);
}

// Soft gamut compression in linear BT.709 nits before tone mapping (prevents neon orange/red clipping!)
vec3 softGamut2020To709(vec3 nits2020) {
  vec3 rgb709 = BT2020_TO_BT709 * nits2020;
  float luma = max(dot(rgb709, LUMA_709), 0.0);
  float minC = min(min(rgb709.r, rgb709.g), rgb709.b);
  if (minC < 0.0 && luma > 0.0001) {
    float coeff = luma / (luma - minC);
    // Smoothly pull out-of-gamut colors inside BT.709 triangle preserving luminance
    rgb709 = mix(vec3(luma), rgb709, coeff * 0.92);
  }
  return max(rgb709, 0.0);
}

void main() {
  vec4 tex = texture(u_frame, v_uv);
  vec3 display;

  if (u_isHdr == 1) {
    // 1. Decode raw PQ BT.2020 pixels to absolute linear nits (0..10000)
    vec3 nits2020 = pqToNits(tex.rgb);

    // 2. Convert BT.2020 -> BT.709 linear nits with soft gamut compression FIRST
    vec3 nits709 = softGamut2020To709(nits2020);
    float peakNits = max(u_scenePeakNits, u_targetPeak * 1.25);
    vec3 mapped;

    if (u_algo == 3) {
      mapped = tmAces(nits709, u_targetPeak);
    } else {
      float lumaNits = max(dot(nits709, LUMA_709), 0.0001);
      float maxChan = max(max(nits709.r, nits709.g), nits709.b);
      // Use luminance-dominant signal so warm highlights don't oversaturate
      float sigNits = mix(lumaNits, maxChan, 0.45);

      float mappedSig = 0.0;
      if (u_algo == 0) mappedSig = tmSpline(sigNits, peakNits, u_targetPeak);
      else if (u_algo == 1) mappedSig = tmBt2446a(sigNits, peakNits, u_targetPeak);
      else if (u_algo == 2) mappedSig = tmBt2390(sigNits, peakNits, u_targetPeak);
      else if (u_algo == 4) mappedSig = tmReinhard(sigNits, peakNits, u_targetPeak);
      else mappedSig = tmMobius(sigNits, peakNits, u_targetPeak);

      mapped = nits709 * (mappedSig / max(sigNits, 0.0001));

      // Smooth highlight desaturation toward D65 white (eliminates glowing orange skin/fire!)
      float mappedLuma = dot(mapped, LUMA_709);
      float peakRatio = clamp(sigNits / max(u_targetPeak * 1.2, 1.0), 0.0, 2.0);
      if (u_gamutMode == 0) {
        // Perceptual natural roll-off
        float desat = smoothstep(0.55, 1.4, peakRatio) * 0.42;
        mapped = mix(mapped, vec3(mappedLuma), desat);
      } else if (u_gamutMode == 1) {
        float desat = smoothstep(0.45, 1.2, peakRatio) * 0.62;
        mapped = mix(mapped, vec3(mappedLuma), desat);
      } else if (u_gamutMode == 2) {
        mapped = mix(vec3(mappedLuma), mapped, 1.08);
      }
    }

    // 3. Gentle highlight contrast recovery (luminance-only so chroma never oversaturates!)
    if (u_contrastRec > 0.001) {
      vec3 c = clamp(mapped, 0.0, 1.0);
      float y = max(dot(c, LUMA_709), 0.0001);
      float yCurve = y * y * (3.0 - 2.0 * y);
      float yOut = mix(y, yCurve, u_contrastRec * 0.35);
      mapped = c * (yOut / y);
    }

    // 4. Encode to sRGB / BT.709 display transfer
    display = linearToSrgb(clamp(mapped, 0.0, 1.0));
  } else {
    display = tex.rgb;
  }

  // 5. User picture balance (Brightness / Contrast / Gamma / Saturation)
  display = (display - 0.5) * u_contrast + 0.5 + u_brightness;
  display = clamp(display, 0.0, 1.0);
  display = pow(display, vec3(1.0 / max(u_gamma, 0.2)));
  float dLuma = dot(display, LUMA_709);
  display = mix(vec3(dLuma), display, u_saturation);

  outColor = vec4(clamp(display, 0.0, 1.0), 1.0);
}
`;

export function mapAlgorithmToUniform(algo: ToneMappingSettings['algorithm']): number {
  switch (algo) {
    case 'spline': return 0;
    case 'bt.2446a': return 1;
    case 'bt.2390': return 2;
    case 'st2094-40': return 3;
    case 'reinhard': return 4;
    case 'mobius': return 5;
    default: return 1;
  }
}

export function mapGamutToUniform(mode: ToneMappingSettings['gamutMapping']): number {
  switch (mode) {
    case 'perceptual': return 0;
    case 'desaturate': return 1;
    case 'saturation': return 2;
    case 'clip': return 3;
    default: return 0;
  }
}
