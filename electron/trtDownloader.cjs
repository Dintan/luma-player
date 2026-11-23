const fs = require('fs');
const path = require('path');
const os = require('os');
const { execFile } = require('child_process');
const { pipeline } = require('stream/promises');

const PYPI_TIMEOUT_MS = 30000;

async function fetchJson(url) {
  const res = await fetch(url, { signal: AbortSignal.timeout(PYPI_TIMEOUT_MS) });
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  return res.json();
}

async function resolveLatestPyPiWin64Wheel(pkgName, pinnedVersion = null) {
  const url = pinnedVersion
    ? `https://pypi.org/pypi/${pkgName}/${pinnedVersion}/json`
    : `https://pypi.org/pypi/${pkgName}/json`;
  const j = await fetchJson(url);
  // Try latest/pinned version first, then walk backwards for latest win_amd64 wheel
  const latestUrls = j.urls || [];
  const latestWhl = latestUrls.find((u) => u.filename && u.filename.includes('win_amd64.whl'));
  if (latestWhl) {
    return { pkg: pkgName, version: j.info.version, filename: latestWhl.filename, url: latestWhl.url, size: latestWhl.size || 0 };
  }
  const versions = Object.keys(j.releases || {}).reverse();
  for (const v of versions) {
    const whl = (j.releases[v] || []).find((u) => u.filename && u.filename.includes('win_amd64.whl'));
    if (whl) {
      return { pkg: pkgName, version: v, filename: whl.filename, url: whl.url, size: whl.size || 0 };
    }
  }
  throw new Error(`No official win_amd64 wheel found on PyPI for ${pkgName}`);
}

async function resolveNvidiaPyPiTrt10Wheel() {
  const indexUrl = 'https://pypi.nvidia.com/tensorrt-cu12-libs/';
  const res = await fetch(indexUrl, { signal: AbortSignal.timeout(PYPI_TIMEOUT_MS) });
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${indexUrl}`);
  const html = await res.text();
  const matches = [...html.matchAll(/href="([^"]*tensorrt_cu12_libs-10\.[^"]*win_amd64\.whl)(?:#[^"]*)?"/gi)];
  if (matches.length === 0) {
    throw new Error('No TensorRT 10.x win_amd64 wheel found on pypi.nvidia.com');
  }
  // Pick the latest TensorRT 10.x release (classic TRT 10 for Turing/Ampere/Ada/Blackwell)
  const href = matches[matches.length - 1][1];
  const fullUrl = href.startsWith('http') ? href : new URL(href, indexUrl).toString();
  const filename = path.basename(href.split('#')[0]);
  const verMatch = filename.match(/tensorrt_cu12_libs-([0-9.]+)-/i);
  return {
    pkg: 'tensorrt-cu12-libs',
    version: verMatch ? verMatch[1] : '10.x',
    filename,
    url: fullUrl,
    size: 0,
  };
}

async function downloadFile(url, destPath, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Download failed (${res.status}) for ${url}`);
  const total = Number(res.headers.get('content-length') || 0);
  let received = 0;

  const out = fs.createWriteStream(destPath);
  const reader = res.body.getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      out.write(Buffer.from(value));
      received += value.byteLength;
      if (onProgress && total > 0) {
        onProgress(received, total);
      }
    }
  } finally {
    out.end();
    await new Promise((resolve) => out.on('finish', resolve));
  }
}

function extractWheelZip(whlPath, extractDir) {
  return new Promise((resolve, reject) => {
    // Windows 10/11 ships bsdtar (tar.exe) which extracts ZIP/.whl files ~10x faster than PowerShell Expand-Archive
    execFile('tar.exe', ['-xf', whlPath, '-C', extractDir], { windowsHide: true }, (err) => {
      if (!err) return resolve();
      // Fallback to PowerShell Expand-Archive if tar.exe unavailable
      const psCmd = `Expand-Archive -Path '${whlPath.replace(/'/g, "''")}' -DestinationPath '${extractDir.replace(/'/g, "''")}' -Force`;
      execFile('powershell.exe', ['-NoProfile', '-Command', psCmd], { windowsHide: true }, (err2) => {
        if (err2) reject(err2);
        else resolve();
      });
    });
  });
}

function collectDllsRecursive(dir, destDir, copiedList) {
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const e of entries) {
    const full = path.join(dir, e.name);
    if (e.isDirectory()) {
      collectDllsRecursive(full, destDir, copiedList);
    } else if (e.isFile() && e.name.toLowerCase().endsWith('.dll')) {
      const target = path.join(destDir, e.name);
      fs.copyFileSync(full, target);
      copiedList.push(e.name);
    }
  }
}

/**
 * Downloads official NVIDIA & Microsoft PyPI wheels and extracts ONLY the required
 * TensorRT + CUDA 12 + ONNX Runtime GPU DLLs into `~/.luma-player/tensorrt/`.
 */
async function installTensorRtRuntime(targetDir, onProgress) {
  const emit = (stage, percent, detail) => {
    if (typeof onProgress === 'function') {
      onProgress({ stage, percent: Math.round(percent), detail });
    }
  };

  if (!fs.existsSync(targetDir)) fs.mkdirSync(targetDir, { recursive: true });
  const tmpRoot = path.join(os.tmpdir(), `luma-trt-${Date.now()}`);
  fs.mkdirSync(tmpRoot, { recursive: true });

  try {
    emit('resolving', 2, 'Resolving official NVIDIA & ONNX Runtime CUDA 12 PyPI wheels...');
    const wheels = [
      // Pin onnxruntime-gpu 1.22.0 (CUDA 12 + TensorRT 10 ABI) to match cublas64_12 / cudart64_12 / nvinfer_10
      await resolveLatestPyPiWin64Wheel('onnxruntime-gpu', '1.22.0'),
      await resolveNvidiaPyPiTrt10Wheel(),
      await resolveLatestPyPiWin64Wheel('nvidia-cuda-runtime-cu12'),
      await resolveLatestPyPiWin64Wheel('nvidia-cublas-cu12'),
      await resolveLatestPyPiWin64Wheel('nvidia-cufft-cu12'),
      await resolveLatestPyPiWin64Wheel('nvidia-cudnn-cu12'),
    ];

    const copiedDlls = [];
    const totalSteps = wheels.length;

    for (let i = 0; i < totalSteps; i++) {
      const w = wheels[i];
      const basePct = 5 + (i / totalSteps) * 85;
      const stepSpan = 85 / totalSteps;

      const whlPath = path.join(tmpRoot, w.filename);
      const extDir = path.join(tmpRoot, `ext_${i}`);
      fs.mkdirSync(extDir, { recursive: true });

      emit('downloading', basePct, `Downloading ${w.pkg} ${w.version} (${i + 1}/${totalSteps})...`);
      await downloadFile(w.url, whlPath, (recv, tot) => {
        const mbDone = (recv / (1024 * 1024)).toFixed(0);
        const mbTot = (tot / (1024 * 1024)).toFixed(0);
        const pct = basePct + (recv / tot) * (stepSpan * 0.75);
        emit('downloading', pct, `Downloading ${w.pkg} ${w.version}: ${mbDone} / ${mbTot} MB`);
      });

      emit('extracting', basePct + stepSpan * 0.8, `Extracting DLLs from ${w.pkg}...`);
      await extractWheelZip(whlPath, extDir);
      collectDllsRecursive(extDir, targetDir, copiedDlls);

      // Clean up each wheel immediately to minimize temp disk usage
      try { fs.rmSync(whlPath, { force: true }); } catch {}
      try { fs.rmSync(extDir, { recursive: true, force: true }); } catch {}
    }

    const manifest = {
      ortVersion: wheels[0].version,
      trtVersion: wheels[1].version,
      cudaVersion: wheels[2].version,
      cublasVersion: wheels[3].version,
      cudnnVersion: wheels[4].version,
      dllCount: copiedDlls.length,
      installedAt: new Date().toISOString(),
    };
    fs.writeFileSync(path.join(targetDir, 'manifest.json'), JSON.stringify(manifest, null, 2), 'utf-8');
    emit('done', 100, `TensorRT ${manifest.trtVersion} ready (${copiedDlls.length} DLLs)`);
    return { success: true, manifest };
  } finally {
    try { fs.rmSync(tmpRoot, { recursive: true, force: true }); } catch {}
  }
}

module.exports = { installTensorRtRuntime };
