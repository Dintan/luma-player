# Luma Player

A local desktop cinema library and native 10-bit / 16-bit float HDR-to-SDR media player for Windows (x64) — built with **Electron**, **React**, **TypeScript**, and a custom **C++ N-API native addon** driving **`libmpv` + `libplacebo` (`gpu-next`)** in-process (no external `mpv.exe`, no background media server).

---

## Key Features

### Native 10-Bit → 16-Bit Float Video Pipeline
- **Zero-copy GPU decode:** Hardware-decodes 10-bit HEVC, 10-bit AV1, and H.264 directly into `P010` GPU textures via **Direct3D 11 (`d3d11va`)** or **NVIDIA `nvdec`** (with live decoder switching and CPU software fallback).
- **Full HDR metadata fidelity:** Native support for **Dolby Vision (Profile 5 & 8.1 RPU)**, **HDR10+**, **HDR10**, and **HLG**.
- **In-process C++ addon (`native/luma_native.cpp`):** Loads `libmpv-2.dll` directly into a child Win32 `HWND` with native DWM caption dragging across mixed-DPI multi-monitor setups and `<30 ms` Matroska seeking.
- **Native GPU subtitles:** Instant hardware-composited **Blu-ray PGS bitmaps**, styled **ASS/SSA**, **SRT**, and external subtitle loading with live sync delay and scale controls.

### Color-Science HDR-to-SDR Tone Mapping (`libplacebo`)
- **8 Standardized Operators (`tone-mapping`):**
  - `ITU-R BT.2446a` (Broadcast $Y'C_bC_r$)
  - `ITU-R BT.2390` ($IC_TC_P$ Hermite EETF)
  - `SMPTE ST 2094-40` (HDR10+ Dynamic Bezier)
  - `SMPTE ST 2094-10` (Dolby Dynamic Bezier)
  - `Spline` (Monotonic Cubic PQ)
  - `Hable Filmic` (Two-Shoulder Algebraic)
  - `Reinhard` (SIGGRAPH 2002 Zone System)
  - `Möbius` (Rational Linear-Knee)
- **6 CIE / IPT / $J_zA_zB_z$ Perceptual Gamut Modes:** `perceptual`, `softclip`, `darken`, `highlight`, `relative`, and `absolute`.
- **Live On-Screen PQ Curve & Histogram Graph:** Toggle `libplacebo`'s real-time mathematical EETF visualizer (`tone-mapping-visualize`) directly over playback.
- **Psychophysical Controls:** Dynamic per-frame peak detection, peak histogram percentile (`hdr-peak-percentile`), local contrast recovery (`hdr-contrast-recovery`), spatial smoothness (`hdr-contrast-smoothness`), display target peak (nits), and picture balance (`brightness`, `contrast`, `gamma`, `saturation`).

### Home-Theater Audio
- **Native WASAPI clock:** Eliminates A/V drift during long playback and rapid scrubbing.
- **HDMI Audio Bitstreaming (WASAPI Exclusive):** One-click toggle in the Audio drawer (`audio-exclusive=yes` + `audio-spdif=ac3,eac3,truehd,dts-hd,dts`) to pass untouched **Dolby TrueHD Atmos**, **DTS-HD MA**, **E-AC-3**, and **AC-3** directly to an AVR receiver.

### Local Darkroom Library Browser
- **Zero-daemon local library:** Scans local movie and TV folders with `ffprobe` and caches results in `~/.luma-player/`.
- **Embedded posters & metadata:** Extracts embedded MKV covers (`cover.webp` / `cover.jpg`), chapters, codec/HDR specs, and embedded tags.
- **Zero-API-key online metadata:** Fetches Movie (iTunes + Wikipedia) and TV Show / Season / Episode synopses, cast, and ratings (TVmaze) on demand and caches them locally.
- **Continue Watching:** Automatically tracks watch progress and resumes where you left off.

---

## Keyboard Shortcuts (Player)

| Key | Action |
| --- | --- |
| `Space` | Play / Pause |
| `←` / `→` | Seek `-5s` / `+5s` |
| `Shift + ←` / `Shift + →` | Seek `-30s` / `+30s` |
| `↑` / `↓` or Scroll Wheel | Volume `+5%` / `-5%` (up to `150%`) |
| `M` | Mute / Unmute |
| `F` / `Enter` / `F11` / Double-click | Toggle Fullscreen |
| `H` | Toggle Live `libplacebo` HDR Tuner |
| `Tab` | Toggle Signal & Pipeline Telemetry HUD |
| `A` / `S` | Cycle Audio / Subtitle Tracks |
| `,` / `.` | Frame Step Backward / Forward |
| `Esc` | Close Drawer → Exit Fullscreen → Return to Library |

---

## Architecture

```text
├── electron/
│   ├── main.cjs              # Main process, embedded Express API, native addon lifecycle, overlay window sync
│   └── preload.cjs           # Context-isolated IPC bridge (window.lumaAPI)
├── native/
│   └── luma_native.cpp       # C++ N-API addon loading libmpv-2.dll + Win32 child HWND & DWM drag hook
├── src/
│   ├── App.tsx               # Root app (handles both Library window and transparent HUD overlay window)
│   ├── components/
│   │   ├── LibraryView.tsx          # Films / Series / HDR / Continue / Folders browser
│   │   ├── MediaDetailView.tsx      # Editorial detail view, chapters, technical ledger, online metadata
│   │   └── NativePlayerOverlay.tsx  # Floating transparent playback HUD, drawers, telemetry, shortcuts
│   ├── server/
│   │   ├── mediaScanner.ts          # Parallel ffprobe library scanner + disk cache
│   │   ├── mediaEngine.ts           # Async cover extraction queue & GPU adapter probing
│   │   └── metadataFetcher.ts       # Zero-API-key Movie & TV metadata fetcher (iTunes / Wikipedia / TVmaze)
│   └── types/media.ts        # Shared TypeScript interfaces & tone-mapping presets
├── scripts/
│   ├── build-native.cjs      # Compiles native/luma_native.cpp via MSVC x64 with /DELAYLOAD:NODE.EXE
│   ├── build-all.cjs         # Bundles server modules (ESBuild) + frontend (Vite)
│   └── generate-icon.cjs     # Generates Windows .ico / .png assets from public/icon.svg
└── vendor/libmpv/include/    # libmpv C headers (place libmpv-2.dll in vendor/libmpv/libmpv-2.dll)
```

---

## Building from Source (Windows x64)

### Prerequisites
1. **Node.js 20+**
2. **Visual Studio 2022 / 18 Build Tools** (Desktop development with C++ / MSVC x64)
3. **`libmpv-2.dll` (x86_64):** Download a Windows `mpv-dev-x86_64-*.7z` release (e.g. from shinchiro's `mpv-winbuild-cmake` builds) and place `libmpv-2.dll` at:
   ```text
   vendor/libmpv/libmpv-2.dll
   ```

### Install & Build
```bash
npm install
npm run build
```

### Package Windows Installer (`.exe`)
```bash
npm run dist:win
```
Outputs:
- `release/Luma Player Setup 1.0.0.exe` — self-contained NSIS installer
- `release/win-unpacked/Luma Player.exe` — portable unpacked build

---

## Platform Notes
- **Windows 10 / 11 (x64)** is currently supported. The native video host (`native/luma_native.cpp`) uses Win32 `HWND`, Direct3D 11 (`d3d11va` / `gpu-next`), and WASAPI; Linux / Flatpak support is not yet implemented.
- **No external runtime dependencies:** `luma_native.node` links only against standard Windows system DLLs (`KERNEL32`, `USER32`, `GDI32`), and `ffmpeg`/`ffprobe`/`libmpv-2.dll` are bundled directly inside the packaged `.exe`.
