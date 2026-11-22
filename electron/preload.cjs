const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('lumaAPI', {
  isOverlay: process.argv.includes('--luma-overlay'),

  minimize: () => ipcRenderer.invoke('window:minimize'),
  toggleMaximize: () => ipcRenderer.invoke('window:toggle-maximize'),
  toggleFullscreen: () => ipcRenderer.invoke('window:toggle-fullscreen'),
  getFullscreen: () => ipcRenderer.invoke('window:get-fullscreen'),
  dragStart: () => ipcRenderer.send('window:drag-start'),
  dragMove: () => ipcRenderer.send('window:drag-move'),
  dragEnd: () => ipcRenderer.send('window:drag-end'),
  close: () => ipcRenderer.invoke('window:close'),
  openVideoDialog: () => ipcRenderer.invoke('dialog:open-video'),
  openSubtitleDialog: () => ipcRenderer.invoke('dialog:open-subtitle'),
  openFolderDialog: () => ipcRenderer.invoke('dialog:open-folder'),

  // Native C++ D3D11 + libplacebo Engine API
  nativePlay: (payload) => ipcRenderer.invoke('native:play', payload),
  nativeStop: () => ipcRenderer.invoke('native:stop'),
  nativeCommand: (command) => ipcRenderer.invoke('native:command', command),
  nativeSetToneMapping: (settings) => ipcRenderer.invoke('native:tone-mapping', settings),
  nativeSetRenderDevice: (device) => ipcRenderer.invoke('native:render-device', device),
  nativeSetAudioExclusive: (enabled) => ipcRenderer.invoke('native:audio-exclusive', enabled),
  nativeGetState: () => ipcRenderer.invoke('native:state'),

  onFullscreenChange: (cb) => {
    const listener = (_evt, isFull) => cb(isFull);
    ipcRenderer.on('window:fullscreen-changed', listener);
    return () => ipcRenderer.removeListener('window:fullscreen-changed', listener);
  },
  onOpenFile: (cb) => {
    const listener = (_evt, filePath) => cb(filePath);
    ipcRenderer.on('app:open-file', listener);
    return () => ipcRenderer.removeListener('app:open-file', listener);
  },
  onNativeState: (cb) => {
    const listener = (_evt, state) => cb(state);
    ipcRenderer.on('native:state-update', listener);
    return () => ipcRenderer.removeListener('native:state-update', listener);
  },
});
