const fs = require('fs');
const { buildSync: esbuildSync } = require('esbuild');
const { execSync } = require('child_process');

console.log('--- [1/2] Compiling Server Modules with ESBuild ---');
if (!fs.existsSync('dist-server')) fs.mkdirSync('dist-server', { recursive: true });

esbuildSync({
  entryPoints: [
    'src/server/mediaScanner.ts',
    'src/server/mediaEngine.ts',
    'src/server/metadataFetcher.ts',
  ],
  platform: 'node',
  format: 'cjs',
  outdir: 'dist-server',
  outExtension: { '.js': '.cjs' },
  bundle: true,
  packages: 'external',
});

console.log('--- [2/2] Building Frontend with Vite ---');
execSync('npx.cmd vite build', { stdio: 'inherit' });

console.log('All builds completed successfully!');
