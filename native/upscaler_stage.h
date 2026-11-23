#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

struct UpscalerRuntimeInfo {
  bool onnxDirectMlAvailable = false;
  bool tensorRtAvailable = false;
  bool trtexecAvailable = false;
  bool rtxVsrAvailable = false;
  bool hdrDisplayDetected = false;
  double hdrDisplayMaxNits = 0.0;
  std::string trtexecPath;
  std::string gpuName;
  std::string driverVersion;
  uint64_t vramTotalMb = 0;
  uint64_t vramUsedMb = 0;
};

struct UpscalerTelemetry {
  std::string engine = "libplacebo";  // "libplacebo" | "libplacebo-neural" | "rtx-vsr" | "local-ai"
  std::string backend = "libplacebo"; // "libplacebo" | "libplacebo Neural GLSL" | "RTX VSR (D3D11VPP)" | "ONNX DirectML (Live)" | "TensorRT FP16"
  std::string modelName;
  int scaleFactor = 1;
  std::string precision = "FP16";
  double inferMs = 0.0;
  double frameBudgetMs = 41.7;
  bool exceedsBudget = false;
  bool exceedsMaxShape = false;
  uint64_t framesProcessed = 0;
  int activeInputW = 0;
  int activeInputH = 0;
  uint64_t vramUsedMb = 0;
  uint64_t vramTotalMb = 0;
  std::string status = "idle"; // "idle" | "ready" | "compiling" | "exceeds-budget" | "exceeds-max-shape" | "missing-runtime" | "error"
  std::string statusDetail;
};

class UpscalerStage {
 public:
  struct Impl;
  UpscalerStage();
  ~UpscalerStage();

  // Installs an in-process DXGI SwapChain Present/Present1 hook scoped strictly to targetHwnd.
  void installSwapChainHook(HWND targetHwnd);

  // Probes DXGI adapter, bundled ONNX Runtime + DirectML, and optional TensorRT/CUDA DLLs.
  UpscalerRuntimeInfo probeRuntime(const std::wstring& ortDir, const std::wstring& trtDir);

  // Loads a local .onnx (TensorRT FP16 if installed, else DirectML GPU) or .engine model for live frame upscaling.
  UpscalerTelemetry loadModel(
      const std::string& modelPathUtf8,
      int sourceWidth,
      int sourceHeight,
      double sourceFps,
      int maxInputHeight,
      const std::string& trtCacheDirUtf8 = "");

  // Unloads any active AI model session and frees GPU memory.
  void unloadModel();

  // Loads/unloads an optional Stage 2 1x Creative Refiner sidecar (.onnx) that runs on top of any base model.
  void loadRefinerModel(const std::string& refinerPathUtf8, const std::string& trtCacheDirUtf8 = "");
  void unloadRefinerModel();

  // Updates active engine mode, blend strength (0.0 - 1.0), max input height cap, and Clarity creative controls (0.0 - 1.0).
  void setEngineMode(
      const std::string& engine,
      float blendStrength,
      int maxInputHeight,
      float creativity = 0.0f,
      float dynamicClarity = 0.0f,
      float sharpen = 0.0f);

  // Queries live telemetry including real-time DXGI VRAM usage, live frame count, and frame-budget status.
  UpscalerTelemetry getTelemetry(int sourceWidth, int sourceHeight, double sourceFps, int maxInputHeight);

  // Updates exact SwapChain black-bar margins reported by libmpv (osd-dimensions/ml, mr, mt, mb, w, h).
  void setVideoMargins(int osdW, int osdH, int ml, int mr, int mt, int mb);

  // Notifies the upscaler that a new video frame was decoded / sought / tone-mapped
  // so duplicate Present() calls on high-refresh monitors reuse the cached GPU upscaled texture.
  void notifyVideoFrame();

  // Non-blocking screenshot capture of the exact final post-upscaler / post-Clarity video frame.
  // When forceFresh is true, skips any cached frame and waits for the next freshly rendered frame.
  void armScreenshot(bool forceFresh = false);
  bool pollScreenshot(std::vector<uint8_t>& outBgra, int& outW, int& outH);

  void shutdown();

 private:
  Impl* impl_;
  std::mutex mutex_;
};
