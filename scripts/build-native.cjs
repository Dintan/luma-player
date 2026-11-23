const fs = require('fs');
const path = require('path');
const { execSync } = require('child_process');

const root = path.join(__dirname, '..');
const outDir = path.join(root, 'native', 'build');
if (!fs.existsSync(outDir)) fs.mkdirSync(outDir, { recursive: true });

// Find Visual Studio vcvarsall.bat
const vsCandidates = [
  'C:\\Program Files (x86)\\Microsoft Visual Studio\\18\\BuildTools\\VC\\Auxiliary\\Build\\vcvarsall.bat',
  'C:\\Program Files\\Microsoft Visual Studio\\18\\Community\\VC\\Auxiliary\\Build\\vcvarsall.bat',
  'C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvarsall.bat',
  'C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvarsall.bat',
];
const vcvars = vsCandidates.find((p) => fs.existsSync(p));
if (!vcvars) {
  throw new Error('Could not find Visual Studio vcvarsall.bat');
}

const napiInc = path.join(root, 'node_modules', 'node-api-headers', 'include');
const napiDef = path.join(root, 'node_modules', 'node-api-headers', 'def', 'node_api.def');
const mpvInc = path.join(root, 'vendor', 'libmpv', 'include');
const ortInc = path.join(root, 'vendor', 'onnxruntime', 'include');
const srcNative = path.join(root, 'native', 'luma_native.cpp');
const srcUpscaler = path.join(root, 'native', 'upscaler_stage.cpp');
const napiLib = path.join(outDir, 'node_api.lib');
const outNode = path.join(outDir, 'luma_native.node');

const cmd = [
  `call "${vcvars}" x64 >nul`,
  `lib /nologo /DEF:"${napiDef}" /MACHINE:X64 /OUT:"${napiLib}"`,
  `cl /nologo /O2 /EHsc /std:c++17 /LD /DNODE_GYP_MODULE_NAME=luma_native /I"${napiInc}" /I"${mpvInc}" /I"${ortInc}" "${srcNative}" "${srcUpscaler}" /Fe:"${outNode}" /Fo:"${outDir}/" /link "${napiLib}" delayimp.lib user32.lib gdi32.lib d3d11.lib dxgi.lib d3dcompiler.lib /DELAYLOAD:NODE.EXE`,
].join(' && ');

console.log('--- Compiling luma_native.node with MSVC x64 ---');
execSync(cmd, { stdio: 'inherit', shell: 'cmd.exe' });
console.log('Built:', outNode);
