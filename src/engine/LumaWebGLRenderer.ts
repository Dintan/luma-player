import { ToneMappingSettings } from '../types/media';
import {
  HDR_TONEMAP_FRAGMENT_SHADER,
  HDR_VERTEX_SHADER,
  mapAlgorithmToUniform,
  mapGamutToUniform,
  measurePqFrameStats,
} from './hdrToneMapper';

export interface FrameTelemetry {
  fps: number;
  scenePeakNits: number;
  sceneAvgNits: number;
  renderer: string;
}

export class LumaWebGLRenderer {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;
  private program: WebGLProgram | null = null;
  private texture: WebGLTexture | null = null;
  private sampleCanvas: HTMLCanvasElement;
  private sampleCtx: CanvasRenderingContext2D | null;
  private uniforms: Record<string, WebGLUniformLocation | null> = {};

  private frameCount = 0;
  private lastFpsTime = performance.now();
  private lastSampleTime = 0;
  private smoothedPeakNits = 650;
  private smoothedAvgNits = 55;
  private hasTexture = false;

  public telemetry: FrameTelemetry = {
    fps: 0,
    scenePeakNits: 650,
    sceneAvgNits: 55,
    renderer: 'WebGL2 Custom HDR GLSL',
  };

  constructor(canvas: HTMLCanvasElement, powerPreference: 'default' | 'high-performance' | 'low-power' = 'high-performance') {
    this.canvas = canvas;
    this.sampleCanvas = document.createElement('canvas');
    this.sampleCanvas.width = 24;
    this.sampleCanvas.height = 14;
    this.sampleCtx = this.sampleCanvas.getContext('2d', { willReadFrequently: true });
    this.init(powerPreference);
  }

  private compile(type: number, src: string): WebGLShader | null {
    if (!this.gl) return null;
    const sh = this.gl.createShader(type);
    if (!sh) return null;
    this.gl.shaderSource(sh, src);
    this.gl.compileShader(sh);
    if (!this.gl.getShaderParameter(sh, this.gl.COMPILE_STATUS)) {
      console.error('Luma HDR GLSL compile error:', this.gl.getShaderInfoLog(sh));
      this.gl.deleteShader(sh);
      return null;
    }
    return sh;
  }

  private init(powerPreference: 'default' | 'high-performance' | 'low-power') {
    const gl = this.canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      depth: false,
      powerPreference,
      preserveDrawingBuffer: false,
    });
    if (!gl) return;
    this.gl = gl;

    const debugInfo = gl.getExtension('WEBGL_debug_renderer_info');
    if (debugInfo) {
      const gpu = gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL);
      if (gpu) this.telemetry.renderer = `WebGL2 · ${String(gpu).slice(0, 42)}`;
    }

    const vs = this.compile(gl.VERTEX_SHADER, HDR_VERTEX_SHADER);
    const fs = this.compile(gl.FRAGMENT_SHADER, HDR_TONEMAP_FRAGMENT_SHADER);
    if (!vs || !fs) return;

    const prog = gl.createProgram();
    if (!prog) return;
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      console.error('Luma HDR GLSL link error:', gl.getProgramInfoLog(prog));
      return;
    }
    this.program = prog;
    gl.useProgram(prog);

    const verts = new Float32Array([
      -1, -1, 0, 1,
       1, -1, 1, 1,
      -1,  1, 0, 0,
       1,  1, 1, 0,
    ]);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

    const aPos = gl.getAttribLocation(prog, 'a_pos');
    const aUv = gl.getAttribLocation(prog, 'a_uv');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(aUv);
    gl.vertexAttribPointer(aUv, 2, gl.FLOAT, false, 16, 8);

    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    this.texture = tex;

    const names = [
      'u_frame', 'u_isHdr', 'u_algo', 'u_targetPeak', 'u_scenePeakNits',
      'u_contrastRec', 'u_gamutMode', 'u_brightness', 'u_contrast',
      'u_gamma', 'u_saturation',
    ];
    for (const n of names) {
      this.uniforms[n] = gl.getUniformLocation(prog, n);
    }
  }

  private samplePqPeak(video: HTMLVideoElement) {
    const now = performance.now();
    // Sample at ~2Hz to keep GPU->CPU readback overhead negligible
    if (now - this.lastSampleTime < 500 || !this.sampleCtx || video.readyState < 2) return;
    this.lastSampleTime = now;
    try {
      this.sampleCtx.drawImage(video, 0, 0, 24, 14);
      const data = this.sampleCtx.getImageData(0, 0, 24, 14).data;
      const { peakNits, avgNits } = measurePqFrameStats(data);
      // Smooth temporal filter prevents flickering during cuts
      this.smoothedPeakNits = this.smoothedPeakNits * 0.72 + peakNits * 0.28;
      this.smoothedAvgNits = this.smoothedAvgNits * 0.75 + avgNits * 0.25;
      this.telemetry.scenePeakNits = Math.round(this.smoothedPeakNits);
      this.telemetry.sceneAvgNits = Math.round(this.smoothedAvgNits);
    } catch {
      // ignore readback errors
    }
  }

  private updateCanvasSize(video: HTMLVideoElement) {
    const parent = this.canvas.parentElement;
    if (!parent || video.videoWidth === 0 || video.videoHeight === 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = parent.clientWidth;
    const ch = parent.clientHeight;
    const vAspect = video.videoWidth / video.videoHeight;
    const cAspect = cw / Math.max(ch, 1);
    let drawW = cw;
    let drawH = ch;
    if (vAspect > cAspect) {
      drawH = Math.round(cw / vAspect);
    } else {
      drawW = Math.round(ch * vAspect);
    }
    const targetW = Math.max(1, Math.round(drawW * dpr));
    const targetH = Math.max(1, Math.round(drawH * dpr));
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
      this.canvas.style.width = `${drawW}px`;
      this.canvas.style.height = `${drawH}px`;
    }
  }

  /**
   * Upload a new video frame to the GPU texture and render with our HDR-to-SDR shader.
   */
  public renderVideoFrame(video: HTMLVideoElement, settings: ToneMappingSettings, isHdr: boolean) {
    const gl = this.gl;
    if (!gl || !this.program || !this.texture || video.readyState < 2 || video.videoWidth === 0) return;

    this.updateCanvasSize(video);
    if (isHdr && settings.computePeak) {
      this.samplePqPeak(video);
    }

    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);
    this.hasTexture = true;

    this.drawUniforms(settings, isHdr);

    this.frameCount++;
    const now = performance.now();
    if (now - this.lastFpsTime >= 1000) {
      this.telemetry.fps = Math.round((this.frameCount * 1000) / (now - this.lastFpsTime));
      this.frameCount = 0;
      this.lastFpsTime = now;
    }
  }

  /**
   * Re-draw the current GPU texture immediately when the user adjusts tone-mapping sliders while paused.
   */
  public redrawCurrentFrame(settings: ToneMappingSettings, isHdr: boolean) {
    if (!this.hasTexture) return;
    this.drawUniforms(settings, isHdr);
  }

  private drawUniforms(settings: ToneMappingSettings, isHdr: boolean) {
    const gl = this.gl;
    if (!gl || !this.program || !this.texture) return;

    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(this.program);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.uniform1i(this.uniforms.u_frame, 0);

    const effectivePeakNits = settings.computePeak ? this.smoothedPeakNits : 1000;

    gl.uniform1i(this.uniforms.u_isHdr, isHdr ? 1 : 0);
    gl.uniform1i(this.uniforms.u_algo, mapAlgorithmToUniform(settings.algorithm));
    gl.uniform1f(this.uniforms.u_targetPeak, settings.targetPeak);
    gl.uniform1f(this.uniforms.u_scenePeakNits, effectivePeakNits);
    gl.uniform1f(this.uniforms.u_contrastRec, settings.contrastRecovery);
    gl.uniform1i(this.uniforms.u_gamutMode, mapGamutToUniform(settings.gamutMapping));
    gl.uniform1f(this.uniforms.u_brightness, settings.brightness / 100);
    gl.uniform1f(this.uniforms.u_contrast, 1.0 + settings.contrast / 100);
    gl.uniform1f(this.uniforms.u_gamma, 1.0 + settings.gamma / 100);
    gl.uniform1f(this.uniforms.u_saturation, 1.0 + settings.saturation / 50);

    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  public dispose() {
    if (this.gl) {
      if (this.texture) this.gl.deleteTexture(this.texture);
      if (this.program) this.gl.deleteProgram(this.program);
    }
    this.gl = null;
  }
}
