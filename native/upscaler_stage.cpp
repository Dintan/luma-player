#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include "upscaler_stage.h"

#include <windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <onnxruntime_c_api.h>
#include <dml_provider_factory.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

// Dynamic CUDA / D3D11 interop function signatures (no compile-time CUDA SDK needed)
using cudaError_t = int;
using cudaStream_t = void*;
using cudaGraphicsResource_t = void*;
using fn_cudaStreamCreate = cudaError_t (*)(cudaStream_t*);
using fn_cudaStreamDestroy = cudaError_t (*)(cudaStream_t);
using fn_cudaStreamSynchronize = cudaError_t (*)(cudaStream_t);
using fn_cudaMemGetInfo = cudaError_t (*)(size_t*, size_t*);
using fn_cudaGraphicsD3D11RegisterResource = cudaError_t (*)(cudaGraphicsResource_t*, ID3D11Resource*, unsigned int);
using fn_cudaGraphicsUnregisterResource = cudaError_t (*)(cudaGraphicsResource_t);
using fn_cudaGraphicsMapResources = cudaError_t (*)(int, cudaGraphicsResource_t*, cudaStream_t);
using fn_cudaGraphicsUnmapResources = cudaError_t (*)(int, cudaGraphicsResource_t*, cudaStream_t);

using fn_OrtGetApiBase = const OrtApiBase* (ORT_API_CALL*)();

// DXGI SwapChain Present / Present1 hook signatures
using fn_Present = HRESULT (STDMETHODCALLTYPE*)(IDXGISwapChain*, UINT, UINT);
using fn_Present1 = HRESULT (STDMETHODCALLTYPE*)(IDXGISwapChain1*, UINT, UINT, const DXGI_PRESENT_PARAMETERS*);

// Fast IEEE-754 float32 <-> float16 conversion for FP16 ONNX tensors
static inline uint16_t floatToHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

static inline float halfToFloat(uint16_t h) {
  uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      exp = 127 - 14;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03FFu;
      f = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

// Precomputed LUTs for ultra-fast FP16 <-> uint8 tensor pack/unpack (fits in L1/L2 cache!)
static uint16_t g_byteToHalf[256];
static uint8_t g_halfToByte[65536];
static std::atomic<bool> g_lutsReady{false};

static void ensureHalfLuts() {
  if (g_lutsReady.load(std::memory_order_acquire)) return;
  for (int i = 0; i < 256; ++i) {
    g_byteToHalf[i] = floatToHalf(static_cast<float>(i) / 255.0f);
  }
  for (uint32_t h = 0; h < 65536; ++h) {
    float v = halfToFloat(static_cast<uint16_t>(h));
    if (std::isnan(v) || v <= 0.0f) g_halfToByte[h] = 0;
    else if (v >= 1.0f) g_halfToByte[h] = 255;
    else g_halfToByte[h] = static_cast<uint8_t>(v * 255.0f + 0.5f);
  }
  g_lutsReady.store(true, std::memory_order_release);
}

static std::wstring utf8ToWide(const std::string& s) {
  if (s.empty()) return L"";
  int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
  std::wstring out(len, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), &out[0], len);
  return out;
}

static std::string wideToUtf8(const std::wstring& w) {
  if (w.empty()) return "";
  int len = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), nullptr, 0, nullptr, nullptr);
  std::string out(len, '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), static_cast<int>(w.size()), &out[0], len, nullptr, nullptr);
  return out;
}

static std::string toLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

static int inferScaleFromFilename(const std::string& name) {
  std::string lower = toLower(name);
  if (lower.find("4x") != std::string::npos || lower.find("x4") != std::string::npos) return 4;
  if (lower.find("3x") != std::string::npos || lower.find("x3") != std::string::npos) return 3;
  if (lower.find("2x") != std::string::npos || lower.find("x2") != std::string::npos) return 2;
  return 4;
}

static std::string findTrtexec(const std::wstring& trtDir) {
  namespace fs = std::filesystem;
  if (!trtDir.empty()) {
    fs::path p = fs::path(trtDir) / L"trtexec.exe";
    if (fs::exists(p)) return wideToUtf8(p.wstring());
  }
  wchar_t found[MAX_PATH] = {};
  if (SearchPathW(nullptr, L"trtexec.exe", nullptr, MAX_PATH, found, nullptr) > 0) {
    return wideToUtf8(found);
  }
  return "";
}

static bool queryDxgiAdapterInfo(
    ComPtr<IDXGIAdapter3>& outAdapter,
    std::string& gpuName,
    std::string& driverVersion,
    uint64_t& vramTotalMb,
    uint64_t& vramUsedMb,
    bool& isNvidia,
    bool& hdrDisplayDetected,
    double& hdrDisplayMaxNits) {
  ComPtr<IDXGIFactory4> factory;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return false;

  ComPtr<IDXGIAdapter1> bestAdapter;
  SIZE_T bestVram = 0;
  hdrDisplayDetected = false;
  hdrDisplayMaxNits = 0.0;
  driverVersion = "unknown";

  for (UINT i = 0;; ++i) {
    ComPtr<IDXGIAdapter1> adapter;
    if (factory->EnumAdapters1(i, &adapter) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC1 desc = {};
    if (FAILED(adapter->GetDesc1(&desc))) continue;
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
    if (desc.DedicatedVideoMemory >= bestVram) {
      bestVram = desc.DedicatedVideoMemory;
      bestAdapter = adapter;
    }

    // Check connected outputs on this adapter for active Windows HDR (IDXGIOutput6)
    for (UINT o = 0;; ++o) {
      ComPtr<IDXGIOutput> output;
      if (adapter->EnumOutputs(o, &output) == DXGI_ERROR_NOT_FOUND) break;
      ComPtr<IDXGIOutput6> output6;
      if (SUCCEEDED(output.As(&output6))) {
        DXGI_OUTPUT_DESC1 odesc = {};
        if (SUCCEEDED(output6->GetDesc1(&odesc))) {
          if (odesc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020) {
            hdrDisplayDetected = true;
            if (odesc.MaxLuminance > hdrDisplayMaxNits) {
              hdrDisplayMaxNits = static_cast<double>(odesc.MaxLuminance);
            }
          }
        }
      }
    }
  }
  if (!bestAdapter) return false;

  DXGI_ADAPTER_DESC1 desc = {};
  bestAdapter->GetDesc1(&desc);
  gpuName = wideToUtf8(desc.Description);
  vramTotalMb = static_cast<uint64_t>(desc.DedicatedVideoMemory / (1024ULL * 1024ULL));
  isNvidia = (desc.VendorId == 0x10DE);

  // Query exact UMD display driver version for version-keyed TensorRT engine cache
  LARGE_INTEGER umdVer = {};
  if (SUCCEEDED(bestAdapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umdVer))) {
    uint64_t v = static_cast<uint64_t>(umdVer.QuadPart);
    uint16_t a = static_cast<uint16_t>((v >> 48) & 0xFFFF);
    uint16_t b = static_cast<uint16_t>((v >> 32) & 0xFFFF);
    uint16_t c = static_cast<uint16_t>((v >> 16) & 0xFFFF);
    uint16_t d = static_cast<uint16_t>(v & 0xFFFF);
    driverVersion = std::to_string(a) + "." + std::to_string(b) + "." + std::to_string(c) + "." + std::to_string(d);
  }

  if (SUCCEEDED(bestAdapter.As(&outAdapter))) {
    DXGI_QUERY_VIDEO_MEMORY_INFO memInfo = {};
    if (SUCCEEDED(outAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memInfo))) {
      vramUsedMb = static_cast<uint64_t>(memInfo.CurrentUsage / (1024ULL * 1024ULL));
    }
  }
  return true;
}

// Embedded HLSL shaders for GPU downscale (normalizing any swapchain format -> RGBA8)
// and live A/B blend of AI-upscaled output back onto the swapchain backbuffer.
static const char* kFullscreenVsHlsl = R"(
struct VSOut {
  float4 pos : SV_Position;
  float2 uv  : TEXCOORD0;
};
VSOut main(uint id : SV_VertexID) {
  VSOut o;
  float2 uv = float2((id << 1) & 2, id & 2);
  o.uv = uv;
  o.pos = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
  return o;
}
)";

static const char* kCopyPsHlsl = R"(
cbuffer CropParams : register(b0) {
  float uvX0;
  float uvY0;
  float uvScaleX;
  float uvScaleY;
};
Texture2D srcTex : register(t0);
SamplerState linSamp : register(s0);
float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
  float2 srcUv = float2(uvX0 + uv.x * uvScaleX, uvY0 + uv.y * uvScaleY);
  return float4(saturate(srcTex.Sample(linSamp, srcUv).rgb), 1.0);
}
)";

static const char* kBlendPsHlsl = R"(
cbuffer BlendParams : register(b0) {
  float blendStrength;
  float creativity;
  float dynamicClarity;
  float sharpen;
  float uvX0;
  float uvY0;
  float uvScaleX;
  float uvScaleY;
  float texelX;
  float texelY;
  float2 _pad;
};
Texture2D origTex : register(t0);
Texture2D aiTex   : register(t1);
SamplerState linSamp : register(s0);

float luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// Deterministic spatial micro-texture hash (zero temporal flicker on static regions)
float microHash(float2 p) {
  float3 p3 = frac(float3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return frac((p3.x + p3.y) * p3.z) - 0.5;
}

float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
  float2 origUv = float2(uvX0 + uv.x * uvScaleX, uvY0 + uv.y * uvScaleY);
  float4 orig = origTex.Sample(linSamp, origUv);
  float3 ai   = aiTex.Sample(linSamp, uv).rgb;
  float2 px   = float2(texelX, texelY);

  // 4-neighbor + 4-diagonal samples around the ONNX upscaled frame
  float3 n  = aiTex.Sample(linSamp, uv + float2( 0.0,  -px.y)).rgb;
  float3 s  = aiTex.Sample(linSamp, uv + float2( 0.0,   px.y)).rgb;
  float3 w  = aiTex.Sample(linSamp, uv + float2(-px.x,  0.0 )).rgb;
  float3 e  = aiTex.Sample(linSamp, uv + float2( px.x,  0.0 )).rgb;
  float3 mn = min(min(min(n, s), min(w, e)), ai);
  float3 mx = max(max(max(n, s), max(w, e)), ai);
  float edgeEnergy = saturate(luma(mx - mn) * 4.5);

  float3 res = ai;

  // 1. Clarity Creativity: edge-masked neural residual extrapolation + detail-masked micro-texture
  if (creativity > 0.001) {
    float3 delta = ai - orig.rgb;
    float yOrig = luma(orig.rgb);
    // Protect deep shadows and clipped highlights from noise amplification
    float tonalMask = smoothstep(0.04, 0.18, yOrig) * (1.0 - smoothstep(0.84, 0.98, yOrig));
    float detailMask = saturate(edgeEnergy * 0.85 + 0.15) * tonalMask;
    float3 creativeDelta = delta * (creativity * 1.15 * detailMask);
    res = saturate(res + creativeDelta);

    // Subtle organic micro-texture in textured zones so surfaces never look waxy/painted
    float grain = microHash(floor(uv / max(px, float2(1e-5, 1e-5))));
    res = saturate(res + grain * (creativity * 0.028 * edgeEnergy * tonalMask));
  }

  // 2. Clarity Dynamic (Local Micro-Contrast): wide-radius luminance-only Clarity pass
  if (dynamicClarity > 0.001) {
    float2 r = px * 3.5;
    float3 b0 = aiTex.Sample(linSamp, uv + float2( r.x,  r.y)).rgb;
    float3 b1 = aiTex.Sample(linSamp, uv + float2(-r.x,  r.y)).rgb;
    float3 b2 = aiTex.Sample(linSamp, uv + float2( r.x, -r.y)).rgb;
    float3 b3 = aiTex.Sample(linSamp, uv + float2(-r.x, -r.y)).rgb;
    float yCur = luma(res);
    float yLocal = (luma(b0) + luma(b1) + luma(b2) + luma(b3) + luma(n) + luma(s) + luma(w) + luma(e)) * 0.125;
    float shoulder = smoothstep(0.03, 0.15, yCur) * (1.0 - smoothstep(0.85, 0.98, yCur));
    float dY = (yCur - yLocal) * (dynamicClarity * 0.65 * shoulder);
    float scaleY = (yCur > 0.001) ? clamp((yCur + dY) / yCur, 0.72, 1.32) : 1.0;
    res = saturate(res * scaleY);
  }

  // 3. Clarity Post-Sharpen: Halo-clamped Contrast-Adaptive Sharpening (CAS)
  if (sharpen > 0.001) {
    float3 amp = saturate(min(mn, 1.0 - mx) / max(mx, float3(0.0001, 0.0001, 0.0001)));
    amp = sqrt(amp);
    float peak = lerp(0.0, -0.22, sharpen);
    float3 wgt = amp * peak;
    float3 sharp = (res + (n + s + w + e) * wgt) / (1.0 + 4.0 * wgt);
    res = clamp(sharp, mn * 0.96, mx * 1.04);
  }

  // 4. Resemblance / Strength anchor back to clean original
  return float4(lerp(orig.rgb, saturate(res), saturate(blendStrength)), orig.a);
}
)";

struct CropCB {
  float uvX0;
  float uvY0;
  float uvScaleX;
  float uvScaleY;
};

struct BlendCB {
  float blendStrength;
  float creativity;
  float dynamicClarity;
  float sharpen;
  float uvX0;
  float uvY0;
  float uvScaleX;
  float uvScaleY;
  float texelX;
  float texelY;
  float pad[2];
};

// D3D11 cached resources tied to libmpv's active ID3D11Device
struct D3D11LiveResources {
  ID3D11Device* deviceRaw = nullptr; // non-owning identity check
  ComPtr<ID3D11VertexShader> vs;
  ComPtr<ID3D11PixelShader> psCopy;
  ComPtr<ID3D11PixelShader> psBlend;
  ComPtr<ID3D11SamplerState> sampler;
  ComPtr<ID3D11Buffer> cropCb;
  ComPtr<ID3D11Buffer> blendCb;
  ComPtr<ID3D11RasterizerState> rsState;
  ComPtr<ID3D11BlendState> blendState;

  ComPtr<ID3D11Texture2D> backBufCopy;
  ComPtr<ID3D11ShaderResourceView> backBufCopySrv;
  UINT copyW = 0, copyH = 0;
  DXGI_FORMAT copyFmt = DXGI_FORMAT_UNKNOWN;

  ComPtr<ID3D11Texture2D> downscaleTex;
  ComPtr<ID3D11RenderTargetView> downscaleRtv;
  ComPtr<ID3D11Texture2D> stagingReadTex;
  UINT inW = 0, inH = 0;

  ComPtr<ID3D11Texture2D> aiOutTex;
  ComPtr<ID3D11ShaderResourceView> aiOutSrv;
  UINT outW = 0, outH = 0;

  void reset() {
    deviceRaw = nullptr;
    vs.Reset();
    psCopy.Reset();
    psBlend.Reset();
    sampler.Reset();
    cropCb.Reset();
    blendCb.Reset();
    rsState.Reset();
    blendState.Reset();
    backBufCopy.Reset();
    backBufCopySrv.Reset();
    copyW = copyH = 0;
    copyFmt = DXGI_FORMAT_UNKNOWN;
    downscaleTex.Reset();
    downscaleRtv.Reset();
    stagingReadTex.Reset();
    inW = inH = 0;
    aiOutTex.Reset();
    aiOutSrv.Reset();
    outW = outH = 0;
  }

  bool ensureBase(ID3D11Device* dev) {
    if (deviceRaw == dev && vs && psCopy && psBlend && sampler && blendCb) return true;
    reset();
    deviceRaw = dev;

    ComPtr<ID3DBlob> vsBlob, psCopyBlob, psBlendBlob, errBlob;
    if (FAILED(D3DCompile(kFullscreenVsHlsl, std::strlen(kFullscreenVsHlsl), nullptr, nullptr, nullptr, "main", "vs_5_0", 0, 0, &vsBlob, &errBlob))) return false;
    if (FAILED(D3DCompile(kCopyPsHlsl, std::strlen(kCopyPsHlsl), nullptr, nullptr, nullptr, "main", "ps_5_0", 0, 0, &psCopyBlob, &errBlob))) return false;
    if (FAILED(D3DCompile(kBlendPsHlsl, std::strlen(kBlendPsHlsl), nullptr, nullptr, nullptr, "main", "ps_5_0", 0, 0, &psBlendBlob, &errBlob))) return false;

    if (FAILED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs))) return false;
    if (FAILED(dev->CreatePixelShader(psCopyBlob->GetBufferPointer(), psCopyBlob->GetBufferSize(), nullptr, &psCopy))) return false;
    if (FAILED(dev->CreatePixelShader(psBlendBlob->GetBufferPointer(), psBlendBlob->GetBufferSize(), nullptr, &psBlend))) return false;

    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    if (FAILED(dev->CreateSamplerState(&sd, &sampler))) return false;

    D3D11_BUFFER_DESC cbd = {};
    cbd.ByteWidth = sizeof(CropCB);
    cbd.Usage = D3D11_USAGE_DEFAULT;
    cbd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    if (FAILED(dev->CreateBuffer(&cbd, nullptr, &cropCb))) return false;

    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = sizeof(BlendCB);
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &blendCb))) return false;

    D3D11_RASTERIZER_DESC rd = {};
    rd.FillMode = D3D11_FILL_SOLID;
    rd.CullMode = D3D11_CULL_NONE;
    rd.DepthClipEnable = FALSE;
    dev->CreateRasterizerState(&rd, &rsState);

    D3D11_BLEND_DESC bld = {};
    bld.RenderTarget[0].BlendEnable = FALSE;
    bld.RenderTarget[0].RenderTargetWriteMask = D3D11_COLOR_WRITE_ENABLE_ALL;
    dev->CreateBlendState(&bld, &blendState);

    return true;
  }

  bool ensureBackBufCopy(ID3D11Device* dev, const D3D11_TEXTURE2D_DESC& bbDesc) {
    if (backBufCopy && copyW == bbDesc.Width && copyH == bbDesc.Height && copyFmt == bbDesc.Format) return true;
    backBufCopy.Reset();
    backBufCopySrv.Reset();

    D3D11_TEXTURE2D_DESC td = bbDesc;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.SampleDesc = {1, 0};
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    td.CPUAccessFlags = 0;
    td.MiscFlags = 0;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &backBufCopy))) return false;
    if (FAILED(dev->CreateShaderResourceView(backBufCopy.Get(), nullptr, &backBufCopySrv))) return false;
    copyW = bbDesc.Width;
    copyH = bbDesc.Height;
    copyFmt = bbDesc.Format;
    return true;
  }

  bool ensureInputBuffers(ID3D11Device* dev, UINT w, UINT h) {
    if (downscaleTex && stagingReadTex && inW == w && inH == h) return true;
    downscaleTex.Reset();
    downscaleRtv.Reset();
    stagingReadTex.Reset();

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc = {1, 0};
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_RENDER_TARGET;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &downscaleTex))) return false;
    if (FAILED(dev->CreateRenderTargetView(downscaleTex.Get(), nullptr, &downscaleRtv))) return false;

    td.Usage = D3D11_USAGE_STAGING;
    td.BindFlags = 0;
    td.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &stagingReadTex))) return false;

    inW = w;
    inH = h;
    return true;
  }

  bool ensureOutputTex(ID3D11Device* dev, UINT w, UINT h) {
    if (aiOutTex && aiOutSrv && outW == w && outH == h) return true;
    aiOutTex.Reset();
    aiOutSrv.Reset();

    D3D11_TEXTURE2D_DESC td = {};
    td.Width = w;
    td.Height = h;
    td.MipLevels = 1;
    td.ArraySize = 1;
    td.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    td.SampleDesc = {1, 0};
    td.Usage = D3D11_USAGE_DEFAULT;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    if (FAILED(dev->CreateTexture2D(&td, nullptr, &aiOutTex))) return false;
    if (FAILED(dev->CreateShaderResourceView(aiOutTex.Get(), nullptr, &aiOutSrv))) return false;
    outW = w;
    outH = h;
    return true;
  }
};

// Global hook state (singleton per process; Electron main process only runs libmpv's D3D11 swapchain)
static std::atomic<bool> g_hookInstalled{false};
static std::atomic<bool> g_liveAiEnabled{false};
static std::atomic<bool> g_captureRequested{false};
static HWND g_targetHwnd = nullptr;
static void** g_swapChainVtbl = nullptr;
static void** g_swapChainCompVtbl = nullptr;
static fn_Present g_origPresent = nullptr;
static fn_Present1 g_origPresent1 = nullptr;
static fn_Present g_origCompPresent = nullptr;
static fn_Present1 g_origCompPresent1 = nullptr;
static thread_local bool t_inPresentHook = false;

} // namespace

struct UpscalerStage::Impl {
  // DXGI / D3D11 telemetry & live SwapChain resources
  ComPtr<IDXGIAdapter3> dxgiAdapter;
  D3D11LiveResources liveRes;
  std::mutex inferMutex;

  // Dynamic ONNX Runtime + DirectML (always-available bundled fallback)
  HMODULE dmlDll = nullptr;
  HMODULE ortDll = nullptr;
  const OrtApi* ortApi = nullptr;
  const OrtDmlApi* dmlApi = nullptr;
  OrtEnv* ortEnv = nullptr;
  OrtMemoryInfo* cpuMemInfo = nullptr;

  // Dynamic ONNX Runtime GPU + Classic TensorrtExecutionProvider (optional, downloaded to ~/.luma-player/tensorrt/)
  HMODULE trtOrtDll = nullptr;
  const OrtApi* trtOrtApi = nullptr;
  OrtEnv* trtOrtEnv = nullptr;
  OrtMemoryInfo* trtCpuMemInfo = nullptr;
  DLL_DIRECTORY_COOKIE trtDllCookie = nullptr;

  // Active session (points to either trtOrtApi or ortApi)
  const OrtApi* activeApi = nullptr;
  OrtMemoryInfo* activeMemInfo = nullptr;
  OrtSession* ortSession = nullptr;
  std::string ortInputName;
  std::string ortOutputName;
  ONNXTensorElementDataType ortInputType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;

  // Reusable host buffers for tensor pack/unpack (avoids per-frame heap allocs)
  std::vector<uint16_t> fp16InBuf;
  std::vector<float> fp32InBuf;
  std::vector<uint8_t> outRgbaBuf;

  // Stage 2 Modular 1x Creative Refiner sidecar (runs on top of ANY base ONNX model when creativity > 0)
  const OrtApi* refinerApi = nullptr;
  OrtMemoryInfo* refinerMemInfo = nullptr;
  OrtSession* refinerSession = nullptr;
  std::string refinerInputName;
  std::string refinerOutputName;
  ONNXTensorElementDataType refinerInputType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
  std::string loadedRefinerPath;
  std::atomic<uint64_t> refinerLoadGen{0};
  std::thread refinerLoaderThread;
  std::vector<uint16_t> refFp16InBuf;
  std::vector<float> refFp32InBuf;

  // Dynamic TensorRT + CUDA runtime (optional)
  HMODULE nvinferDll = nullptr;
  HMODULE cudartDll = nullptr;
  fn_cudaStreamCreate pCudaStreamCreate = nullptr;
  fn_cudaStreamDestroy pCudaStreamDestroy = nullptr;
  fn_cudaStreamSynchronize pCudaStreamSynchronize = nullptr;
  fn_cudaMemGetInfo pCudaMemGetInfo = nullptr;
  fn_cudaGraphicsD3D11RegisterResource pCudaGraphicsD3D11RegisterResource = nullptr;
  fn_cudaGraphicsUnregisterResource pCudaGraphicsUnregisterResource = nullptr;
  fn_cudaGraphicsMapResources pCudaGraphicsMapResources = nullptr;
  fn_cudaGraphicsUnmapResources pCudaGraphicsUnmapResources = nullptr;
  cudaStream_t cudaStream = nullptr;

  UpscalerRuntimeInfo runtime;
  UpscalerTelemetry telemetry;
  std::string loadedModelPath;
  std::atomic<float> blendStrength{1.0f};
  std::atomic<float> creativity{0.0f};
  std::atomic<float> dynamicClarity{0.0f};
  std::atomic<float> sharpen{0.0f};
  std::atomic<int> maxInputHeight{270};
  std::atomic<double> liveInferMs{0.0};
  std::atomic<uint64_t> framesProcessed{0};
  std::atomic<int> liveInW{0};
  std::atomic<int> liveInH{0};
  std::atomic<int> videoSrcW{0};
  std::atomic<int> videoSrcH{0};
  std::atomic<int> osdDimW{0};
  std::atomic<int> osdDimH{0};
  std::atomic<int> osdMarginL{0};
  std::atomic<int> osdMarginR{0};
  std::atomic<int> osdMarginT{0};
  std::atomic<int> osdMarginB{0};

  // Computes the exact active video rect inside the swapchain (strictly excludes letterbox/pillarbox black bars)
  void computeActiveVideoRect(
      UINT bbW,
      UINT bbH,
      UINT& activeX,
      UINT& activeY,
      UINT& activeW,
      UINT& activeH,
      float& uvX0,
      float& uvY0,
      float& uvScaleX,
      float& uvScaleY) const {
    activeX = 0;
    activeY = 0;
    activeW = bbW;
    activeH = bbH;
    uvX0 = 0.0f;
    uvY0 = 0.0f;
    uvScaleX = 1.0f;
    uvScaleY = 1.0f;

    // 1. Prefer exact libmpv osd-dimensions margins (pixel-accurate even with zoom, pan, SAR, or HiDPI)
    const int ow = osdDimW.load(std::memory_order_relaxed);
    const int oh = osdDimH.load(std::memory_order_relaxed);
    const int ml = osdMarginL.load(std::memory_order_relaxed);
    const int mr = osdMarginR.load(std::memory_order_relaxed);
    const int mt = osdMarginT.load(std::memory_order_relaxed);
    const int mb = osdMarginB.load(std::memory_order_relaxed);
    if (ow > 64 && oh > 64 && ml >= 0 && mr >= 0 && mt >= 0 && mb >= 0 &&
        (ml + mr) < ow - 32 && (mt + mb) < oh - 32 &&
        (ml > 0 || mr > 0 || mt > 0 || mb > 0)) {
      const double sx = static_cast<double>(bbW) / static_cast<double>(ow);
      const double sy = static_cast<double>(bbH) / static_cast<double>(oh);
      const UINT x0 = static_cast<UINT>(std::round(ml * sx));
      const UINT y0 = static_cast<UINT>(std::round(mt * sy));
      const UINT x1 = bbW - std::min<UINT>(bbW, static_cast<UINT>(std::round(mr * sx)));
      const UINT y1 = bbH - std::min<UINT>(bbH, static_cast<UINT>(std::round(mb * sy)));
      if (x1 > x0 + 32 && y1 > y0 + 32) {
        activeX = x0;
        activeY = y0;
        activeW = x1 - x0;
        activeH = y1 - y0;
        uvX0 = static_cast<float>(activeX) / static_cast<float>(bbW);
        uvY0 = static_cast<float>(activeY) / static_cast<float>(bbH);
        uvScaleX = static_cast<float>(activeW) / static_cast<float>(bbW);
        uvScaleY = static_cast<float>(activeH) / static_cast<float>(bbH);
        return;
      }
    }

    // 2. Fallback: exact aspect-ratio math from videoSrcW x videoSrcH
    const int srcW = videoSrcW.load(std::memory_order_relaxed);
    const int srcH = videoSrcH.load(std::memory_order_relaxed);
    if (srcW > 0 && srcH > 0) {
      const double srcAspect = static_cast<double>(srcW) / static_cast<double>(srcH);
      const double dstAspect = static_cast<double>(bbW) / static_cast<double>(bbH);
      if (srcAspect > dstAspect + 0.01) {
        activeH = std::max<UINT>(64, static_cast<UINT>(std::round(bbW / srcAspect)));
        activeY = (bbH > activeH) ? ((bbH - activeH) / 2) : 0;
        uvY0 = static_cast<float>(activeY) / static_cast<float>(bbH);
        uvScaleY = static_cast<float>(activeH) / static_cast<float>(bbH);
      } else if (srcAspect < dstAspect - 0.01) {
        activeW = std::max<UINT>(64, static_cast<UINT>(std::round(bbH * srcAspect)));
        activeX = (bbW > activeW) ? ((bbW - activeW) / 2) : 0;
        uvX0 = static_cast<float>(activeX) / static_cast<float>(bbW);
        uvScaleX = static_cast<float>(activeW) / static_cast<float>(bbW);
      }
    }
  }

  // Async model loader state (keeps Electron UI thread & libmpv render thread 100% freeze-free!)
  std::atomic<uint64_t> loadGen{0};
  std::atomic<bool> isLoadingModel{false};
  std::thread loaderThread;

  // Screenshot capture synchronization (post-upscaler swapchain backbuffer)
  std::mutex captureMutex;
  std::condition_variable captureCv;
  std::vector<uint8_t> capturedBgra;
  int capturedW = 0;
  int capturedH = 0;
  bool captureDone = false;

  // Cached last full-res AI output frame for instant, zero-timeout paused screenshots
  std::vector<uint8_t> lastAiBgra;
  int lastAiW = 0;
  int lastAiH = 0;

  void refreshVram() {
    if (dxgiAdapter) {
      DXGI_QUERY_VIDEO_MEMORY_INFO memInfo = {};
      if (SUCCEEDED(dxgiAdapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memInfo))) {
        runtime.vramUsedMb = static_cast<uint64_t>(memInfo.CurrentUsage / (1024ULL * 1024ULL));
        telemetry.vramUsedMb = runtime.vramUsedMb;
      }
    }
    telemetry.vramTotalMb = runtime.vramTotalMb;
  }

  void unloadRefiner() {
    refinerLoadGen.fetch_add(1);
    std::lock_guard<std::mutex> ilock(inferMutex);
    if (refinerSession && refinerApi) {
      refinerApi->ReleaseSession(refinerSession);
      refinerSession = nullptr;
    }
    refinerApi = nullptr;
    refinerMemInfo = nullptr;
    refinerInputName.clear();
    refinerOutputName.clear();
    loadedRefinerPath.clear();
  }

  void unloadSession() {
    g_liveAiEnabled.store(false);
    std::lock_guard<std::mutex> ilock(inferMutex);
    if (ortSession && activeApi) {
      activeApi->ReleaseSession(ortSession);
      ortSession = nullptr;
    }
    activeApi = nullptr;
    activeMemInfo = nullptr;
    if (cudaStream && pCudaStreamDestroy) {
      pCudaStreamDestroy(cudaStream);
      cudaStream = nullptr;
    }
    loadedModelPath.clear();
    ortInputName.clear();
    ortOutputName.clear();
    liveInferMs.store(0.0);
    framesProcessed.store(0);
    liveInW.store(0);
    liveInH.store(0);
    {
      std::lock_guard<std::mutex> clk(captureMutex);
      lastAiBgra.clear();
      lastAiW = 0;
      lastAiH = 0;
    }
  }

  void updateBudgetState(int srcW, int srcH, double srcFps, int maxInH) {
    if (srcW > 0 && srcH > 0) {
      videoSrcW.store(srcW, std::memory_order_relaxed);
      videoSrcH.store(srcH, std::memory_order_relaxed);
    }
    const double fps = (srcFps > 1.0 && srcFps < 240.0) ? srcFps : 23.976;
    telemetry.frameBudgetMs = std::round((1000.0 / fps) * 10.0) / 10.0;
    telemetry.framesProcessed = framesProcessed.load();
    telemetry.activeInputW = liveInW.load();
    telemetry.activeInputH = liveInH.load();

    if (telemetry.engine != "local-ai") {
      telemetry.exceedsMaxShape = false;
      telemetry.exceedsBudget = false;
      telemetry.inferMs = 0.0;
      telemetry.status = (telemetry.engine == "rtx-vsr" && !runtime.rtxVsrAvailable) ? "missing-runtime" : "ready";
      telemetry.statusDetail = (telemetry.status == "missing-runtime") ? "Requires an NVIDIA RTX GPU." : "";
      return;
    }

    if (isLoadingModel.load(std::memory_order_relaxed)) {
      telemetry.status = "compiling";
      return;
    }

    if (loadedModelPath.empty()) {
      telemetry.exceedsMaxShape = false;
      telemetry.exceedsBudget = false;
      telemetry.inferMs = 0.0;
      if (telemetry.status != "compiling" && telemetry.status != "missing-runtime" && telemetry.status != "error") {
        telemetry.status = "idle";
      }
      return;
    }

    telemetry.exceedsMaxShape = false;

    double curMs = liveInferMs.load();
    telemetry.inferMs = std::round(curMs * 10.0) / 10.0;
    telemetry.exceedsBudget = (telemetry.inferMs > telemetry.frameBudgetMs);

    if (telemetry.exceedsBudget) {
      telemetry.status = "exceeds-budget";
      telemetry.statusDetail = "Live inference (" + std::to_string(static_cast<int>(std::round(telemetry.inferMs))) +
                               " ms) exceeds " + std::to_string(static_cast<int>(std::round(telemetry.frameBudgetMs))) +
                               " ms budget at " + std::to_string(static_cast<int>(std::round(fps))) + " fps.";
    } else {
      telemetry.status = "ready";
      telemetry.statusDetail.clear();
    }
  }

  // Called synchronously on libmpv's D3D11 render thread inside HookedPresent/Present1!
  void processSwapChainFrame(IDXGISwapChain* sc) {
    if (!g_liveAiEnabled.load(std::memory_order_relaxed)) return;
    float blend = blendStrength.load(std::memory_order_relaxed);
    if (blend <= 0.001f) return;

    std::unique_lock<std::mutex> lock(inferMutex, std::try_to_lock);
    const OrtApi* runApi = activeApi ? activeApi : ortApi;
    OrtMemoryInfo* runMem = activeMemInfo ? activeMemInfo : cpuMemInfo;
    if (!lock.owns_lock() || !ortSession || !runApi || !runMem) return;
    if (ortInputName.empty() || ortOutputName.empty()) return;

    ComPtr<ID3D11Texture2D> backBuf;
    if (FAILED(sc->GetBuffer(0, IID_PPV_ARGS(&backBuf)))) return;
    ComPtr<ID3D11Device> dev;
    if (FAILED(sc->GetDevice(IID_PPV_ARGS(&dev)))) return;
    ComPtr<ID3D11DeviceContext> ctx;
    dev->GetImmediateContext(&ctx);
    if (!ctx) return;

    D3D11_TEXTURE2D_DESC bbDesc = {};
    backBuf->GetDesc(&bbDesc);
    if (bbDesc.Width < 64 || bbDesc.Height < 64) return;

    if (!liveRes.ensureBase(dev.Get())) return;
    if (!liveRes.ensureBackBufCopy(dev.Get(), bbDesc)) return;

    // Compute exact active video rect inside swapchain (crops out letterbox/pillarbox black bars
    // so the neural network never wastes GPU compute or distorts black bars!)
    UINT activeX = 0, activeY = 0;
    UINT activeW = bbDesc.Width, activeH = bbDesc.Height;
    float uvX0 = 0.0f, uvY0 = 0.0f, uvScaleX = 1.0f, uvScaleY = 1.0f;
    computeActiveVideoRect(
        bbDesc.Width, bbDesc.Height,
        activeX, activeY, activeW, activeH,
        uvX0, uvY0, uvScaleX, uvScaleY);

    // Determine AI input size from active video rect, NEVER exceeding the native source video resolution!
    // (e.g. a 720x480 video displayed in a 1616x1080 window must feed 720x480 into the AI, not 1616x1080!)
    const int srcW = videoSrcW.load(std::memory_order_relaxed);
    const int srcH = videoSrcH.load(std::memory_order_relaxed);
    int capH = maxInputHeight.load(std::memory_order_relaxed);
    UINT inW = activeW;
    UINT inH = activeH;
    if (srcW > 0 && srcH > 0 && (static_cast<int>(inW) > srcW || static_cast<int>(inH) > srcH)) {
      inW = static_cast<UINT>(srcW);
      inH = static_cast<UINT>(srcH);
    }
    if (capH > 0 && static_cast<int>(inH) > capH) {
      double ratio = static_cast<double>(capH) / static_cast<double>(inH);
      inH = static_cast<UINT>(capH);
      inW = std::max<UINT>(64, static_cast<UINT>(std::round(static_cast<double>(inW) * ratio)));
    }
    // Keep 2x TensorRT inputs strictly inside the cached [320..1920] x [180..1080] profile
    if (runApi == trtOrtApi && telemetry.scaleFactor < 4) {
      if (inW > 1920 || inH > 1080) {
        double s = std::min(1920.0 / static_cast<double>(inW), 1080.0 / static_cast<double>(inH));
        inW = static_cast<UINT>(std::round(inW * s));
        inH = static_cast<UINT>(std::round(inH * s));
      }
      inW = std::clamp<UINT>(inW, 320, 1920);
      inH = std::clamp<UINT>(inH, 180, 1080);
    }
    inW = std::max<UINT>(64, (inW / 4) * 4);
    inH = std::max<UINT>(64, (inH / 4) * 4);
    liveInW.store(static_cast<int>(inW));
    liveInH.store(static_cast<int>(inH));

    if (!liveRes.ensureInputBuffers(dev.Get(), inW, inH)) return;

    auto t0 = std::chrono::steady_clock::now();

    // Save libmpv's D3D11 immediate context state
    ComPtr<ID3D11RenderTargetView> prevRtv;
    ComPtr<ID3D11DepthStencilView> prevDsv;
    ctx->OMGetRenderTargets(1, &prevRtv, &prevDsv);
    UINT numVp = 1;
    D3D11_VIEWPORT prevVp = {};
    ctx->RSGetViewports(&numVp, &prevVp);
    ComPtr<ID3D11VertexShader> prevVs;
    ComPtr<ID3D11PixelShader> prevPs;
    ctx->VSGetShader(&prevVs, nullptr, nullptr);
    ctx->PSGetShader(&prevPs, nullptr, nullptr);
    ID3D11ShaderResourceView* prevSrvs[2] = {nullptr, nullptr};
    ctx->PSGetShaderResources(0, 2, prevSrvs);
    ComPtr<ID3D11SamplerState> prevSamp;
    ctx->PSGetSamplers(0, 1, &prevSamp);
    ComPtr<ID3D11Buffer> prevCb;
    ctx->PSGetConstantBuffers(0, 1, &prevCb);
    D3D11_PRIMITIVE_TOPOLOGY prevTopo = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
    ctx->IAGetPrimitiveTopology(&prevTopo);
    ComPtr<ID3D11InputLayout> prevLayout;
    ctx->IAGetInputLayout(&prevLayout);
    ComPtr<ID3D11BlendState> prevBlend;
    FLOAT prevBlendFactor[4] = {};
    UINT prevSampleMask = 0xFFFFFFFFu;
    ctx->OMGetBlendState(&prevBlend, prevBlendFactor, &prevSampleMask);
    ComPtr<ID3D11RasterizerState> prevRs;
    ctx->RSGetState(&prevRs);

    // 1. GPU copy backbuffer -> SRV texture & crop/downscale active video rect to RGBA8 (inW x inH)
    ctx->CopyResource(liveRes.backBufCopy.Get(), backBuf.Get());

    CropCB cropData = {uvX0, uvY0, uvScaleX, uvScaleY};
    ctx->UpdateSubresource(liveRes.cropCb.Get(), 0, nullptr, &cropData, 0, 0);

    D3D11_VIEWPORT inVp = {0.0f, 0.0f, static_cast<float>(inW), static_cast<float>(inH), 0.0f, 1.0f};
    ID3D11RenderTargetView* downRtv = liveRes.downscaleRtv.Get();
    ID3D11ShaderResourceView* copySrv = liveRes.backBufCopySrv.Get();
    ID3D11SamplerState* samp = liveRes.sampler.Get();
    ID3D11Buffer* cropCbPtr = liveRes.cropCb.Get();

    ctx->OMSetRenderTargets(1, &downRtv, nullptr);
    ctx->RSSetViewports(1, &inVp);
    ctx->RSSetState(liveRes.rsState.Get());
    ctx->OMSetBlendState(liveRes.blendState.Get(), nullptr, 0xFFFFFFFFu);
    ctx->IASetInputLayout(nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(liveRes.vs.Get(), nullptr, 0);
    ctx->PSSetShader(liveRes.psCopy.Get(), nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, &cropCbPtr);
    ctx->PSSetShaderResources(0, 1, &copySrv);
    ctx->PSSetSamplers(0, 1, &samp);
    ctx->Draw(3, 0);

    // Unbind SRV/RTV before staging copy
    ID3D11ShaderResourceView* nullSrvs[2] = {nullptr, nullptr};
    ctx->PSSetShaderResources(0, 2, nullSrvs);
    ctx->CopyResource(liveRes.stagingReadTex.Get(), liveRes.downscaleTex.Get());

    // 2. Pack RGBA8 -> FP16 or FP32 NCHW [0, 1] tensor & execute ONNX model on GPU (tiled automatically for large native frames!)
    D3D11_MAPPED_SUBRESOURCE mapped = {};
    bool ranAi = false;
    UINT outW = 0, outH = 0;

    if (SUCCEEDED(ctx->Map(liveRes.stagingReadTex.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
      const uint8_t* srcBase = static_cast<const uint8_t*>(mapped.pData);
      const float inv255 = 1.0f / 255.0f;
      const char* inNames[] = {ortInputName.c_str()};
      const char* outNames[] = {ortOutputName.c_str()};

      // Tile only heavy 4x models on >540p inputs; 2x compact models run in a single fast GPU dispatch!
      // Split evenly so remainder tiles are NEVER < 64 px (which violates TensorRT's 64x64 minShapes!).
      const UINT tileMax = 480;
      const bool useTiling = (telemetry.scaleFactor >= 4) && (inW > 960 || inH > 540);
      UINT stepW = inW;
      UINT stepH = inH;
      if (useTiling) {
        const UINT tilesX = std::max<UINT>(1, (inW + tileMax - 1) / tileMax);
        const UINT tilesY = std::max<UINT>(1, (inH + tileMax - 1) / tileMax);
        stepW = std::min<UINT>(tileMax, ((inW + tilesX - 1) / tilesX + 3) & ~3u);
        stepH = std::min<UINT>(tileMax, ((inH + tilesY - 1) / tilesY + 3) & ~3u);
      }

      int detectedScale = std::max(1, telemetry.scaleFactor);
      bool outAllocated = false;

      for (UINT ty = 0; ty < inH; ty += stepH) {
        const UINT th = std::min(stepH, inH - ty);
        for (UINT tx = 0; tx < inW; tx += stepW) {
          const UINT tw = std::min(stepW, inW - tx);
          const size_t plane = static_cast<size_t>(tw) * th;
          const int64_t inShape[4] = {1, 3, static_cast<int64_t>(th), static_cast<int64_t>(tw)};
          OrtValue* inputTensor = nullptr;

          if (ortInputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            ensureHalfLuts();
            fp16InBuf.resize(plane * 3);
            uint16_t* dstR = fp16InBuf.data();
            uint16_t* dstG = dstR + plane;
            uint16_t* dstB = dstG + plane;
            for (UINT y = 0; y < th; ++y) {
              const uint8_t* row = srcBase + (ty + y) * mapped.RowPitch + tx * 4;
              size_t rowOff = static_cast<size_t>(y) * tw;
              for (UINT x = 0; x < tw; ++x) {
                dstR[rowOff + x] = g_byteToHalf[row[x * 4 + 0]];
                dstG[rowOff + x] = g_byteToHalf[row[x * 4 + 1]];
                dstB[rowOff + x] = g_byteToHalf[row[x * 4 + 2]];
              }
            }
            OrtStatus* st = runApi->CreateTensorWithDataAsOrtValue(
                runMem, fp16InBuf.data(), fp16InBuf.size() * sizeof(uint16_t),
                inShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &inputTensor);
            if (st) runApi->ReleaseStatus(st);
          } else {
            fp32InBuf.resize(plane * 3);
            float* dstR = fp32InBuf.data();
            float* dstG = dstR + plane;
            float* dstB = dstG + plane;
            for (UINT y = 0; y < th; ++y) {
              const uint8_t* row = srcBase + (ty + y) * mapped.RowPitch + tx * 4;
              size_t rowOff = static_cast<size_t>(y) * tw;
              for (UINT x = 0; x < tw; ++x) {
                dstR[rowOff + x] = row[x * 4 + 0] * inv255;
                dstG[rowOff + x] = row[x * 4 + 1] * inv255;
                dstB[rowOff + x] = row[x * 4 + 2] * inv255;
              }
            }
            OrtStatus* st = runApi->CreateTensorWithDataAsOrtValue(
                runMem, fp32InBuf.data(), fp32InBuf.size() * sizeof(float),
                inShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &inputTensor);
            if (st) runApi->ReleaseStatus(st);
          }

          if (!inputTensor) continue;
          OrtValue* outTensor = nullptr;
          OrtStatus* st = runApi->Run(ortSession, nullptr, inNames, &inputTensor, 1, outNames, 1, &outTensor);
          if (!st && outTensor) {
            OrtTensorTypeAndShapeInfo* outInfo = nullptr;
            if (!runApi->GetTensorTypeAndShape(outTensor, &outInfo) && outInfo) {
              ONNXTensorElementDataType outType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
              runApi->GetTensorElementType(outInfo, &outType);
              int64_t dims[4] = {};
              size_t dimCnt = 0;
              runApi->GetDimensionsCount(outInfo, &dimCnt);
              if (dimCnt == 4) {
                runApi->GetDimensions(outInfo, dims, 4);
                if (dims[1] == 3 && dims[2] > 0 && dims[3] > 0) {
                  const UINT oTh = static_cast<UINT>(dims[2]);
                  const UINT oTw = static_cast<UINT>(dims[3]);
                  if (!outAllocated) {
                    detectedScale = std::max(1, static_cast<int>(oTw / tw));
                    outW = inW * static_cast<UINT>(detectedScale);
                    outH = inH * static_cast<UINT>(detectedScale);
                    outRgbaBuf.assign(static_cast<size_t>(outW) * outH * 4, 255);
                    outAllocated = true;
                  }
                  const size_t tilePlane = static_cast<size_t>(oTw) * oTh;
                  void* outData = nullptr;
                  runApi->GetTensorMutableData(outTensor, &outData);
                  const UINT dstX0 = tx * static_cast<UINT>(detectedScale);
                  const UINT dstY0 = ty * static_cast<UINT>(detectedScale);

                  if (outData && outType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                    const uint16_t* r = static_cast<const uint16_t*>(outData);
                    const uint16_t* g = r + tilePlane;
                    const uint16_t* b = g + tilePlane;
                    for (UINT y = 0; y < oTh && (dstY0 + y) < outH; ++y) {
                      uint8_t* dstRow = outRgbaBuf.data() + (static_cast<size_t>(dstY0 + y) * outW + dstX0) * 4;
                      size_t srcRow = static_cast<size_t>(y) * oTw;
                      for (UINT x = 0; x < oTw && (dstX0 + x) < outW; ++x) {
                        dstRow[x * 4 + 0] = g_halfToByte[r[srcRow + x]];
                        dstRow[x * 4 + 1] = g_halfToByte[g[srcRow + x]];
                        dstRow[x * 4 + 2] = g_halfToByte[b[srcRow + x]];
                        dstRow[x * 4 + 3] = 255;
                      }
                    }
                    ranAi = true;
                  } else if (outData && outType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                    const float* r = static_cast<const float*>(outData);
                    const float* g = r + tilePlane;
                    const float* b = g + tilePlane;
                    for (UINT y = 0; y < oTh && (dstY0 + y) < outH; ++y) {
                      uint8_t* dstRow = outRgbaBuf.data() + (static_cast<size_t>(dstY0 + y) * outW + dstX0) * 4;
                      size_t srcRow = static_cast<size_t>(y) * oTw;
                      for (UINT x = 0; x < oTw && (dstX0 + x) < outW; ++x) {
                        dstRow[x * 4 + 0] = static_cast<uint8_t>(std::clamp(r[srcRow + x], 0.0f, 1.0f) * 255.0f + 0.5f);
                        dstRow[x * 4 + 1] = static_cast<uint8_t>(std::clamp(g[srcRow + x], 0.0f, 1.0f) * 255.0f + 0.5f);
                        dstRow[x * 4 + 2] = static_cast<uint8_t>(std::clamp(b[srcRow + x], 0.0f, 1.0f) * 255.0f + 0.5f);
                        dstRow[x * 4 + 3] = 255;
                      }
                    }
                    ranAi = true;
                  }
                }
              }
              runApi->ReleaseTensorTypeAndShapeInfo(outInfo);
            }
            runApi->ReleaseValue(outTensor);
          } else if (st) {
            runApi->ReleaseStatus(st);
          }
          runApi->ReleaseValue(inputTensor);
        }
      }
      ctx->Unmap(liveRes.stagingReadTex.Get(), 0);
    }

    // 3b. Stage 2 Modular 1x Creative Refiner sidecar (runs on top of ANY base model when creativity > 0!)
    float curCreat = creativity.load(std::memory_order_relaxed);
    if (ranAi && outW > 0 && outH > 0 && curCreat > 0.005f && refinerSession && refinerApi && refinerMemInfo &&
        !refinerInputName.empty() && !refinerOutputName.empty()) {
      ensureHalfLuts();
      const char* rInNames[] = {refinerInputName.c_str()};
      const char* rOutNames[] = {refinerOutputName.c_str()};
      // Tile evenly into <= 960x540 chunks for >1080p outputs so remainder tiles are never < 64 px
      const bool refTile = (outW > 1920 || outH > 1080);
      UINT rStepW = outW;
      UINT rStepH = outH;
      if (refTile) {
        const UINT rTilesX = std::max<UINT>(1, (outW + 960 - 1) / 960);
        const UINT rTilesY = std::max<UINT>(1, (outH + 540 - 1) / 540);
        rStepW = std::min<UINT>(960, ((outW + rTilesX - 1) / rTilesX + 3) & ~3u);
        rStepH = std::min<UINT>(540, ((outH + rTilesY - 1) / rTilesY + 3) & ~3u);
      }
      const float inv255 = 1.0f / 255.0f;
      const float keepW = 1.0f - curCreat;

      for (UINT ry = 0; ry < outH; ry += rStepH) {
        const UINT rh = std::min(rStepH, outH - ry);
        for (UINT rx = 0; rx < outW; rx += rStepW) {
          const UINT rw = std::min(rStepW, outW - rx);
          if (rw < 64 || rh < 64) continue;
          const size_t rPlane = static_cast<size_t>(rw) * rh;
          const int64_t rShape[4] = {1, 3, static_cast<int64_t>(rh), static_cast<int64_t>(rw)};
          OrtValue* rIn = nullptr;

          if (refinerInputType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            refFp16InBuf.resize(rPlane * 3);
            uint16_t* dR = refFp16InBuf.data();
            uint16_t* dG = dR + rPlane;
            uint16_t* dB = dG + rPlane;
            for (UINT y = 0; y < rh; ++y) {
              const uint8_t* srcRow = outRgbaBuf.data() + (static_cast<size_t>(ry + y) * outW + rx) * 4;
              size_t off = static_cast<size_t>(y) * rw;
              for (UINT x = 0; x < rw; ++x) {
                dR[off + x] = g_byteToHalf[srcRow[x * 4 + 0]];
                dG[off + x] = g_byteToHalf[srcRow[x * 4 + 1]];
                dB[off + x] = g_byteToHalf[srcRow[x * 4 + 2]];
              }
            }
            OrtStatus* st = refinerApi->CreateTensorWithDataAsOrtValue(
                refinerMemInfo, refFp16InBuf.data(), refFp16InBuf.size() * sizeof(uint16_t),
                rShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &rIn);
            if (st) refinerApi->ReleaseStatus(st);
          } else {
            refFp32InBuf.resize(rPlane * 3);
            float* dR = refFp32InBuf.data();
            float* dG = dR + rPlane;
            float* dB = dG + rPlane;
            for (UINT y = 0; y < rh; ++y) {
              const uint8_t* srcRow = outRgbaBuf.data() + (static_cast<size_t>(ry + y) * outW + rx) * 4;
              size_t off = static_cast<size_t>(y) * rw;
              for (UINT x = 0; x < rw; ++x) {
                dR[off + x] = srcRow[x * 4 + 0] * inv255;
                dG[off + x] = srcRow[x * 4 + 1] * inv255;
                dB[off + x] = srcRow[x * 4 + 2] * inv255;
              }
            }
            OrtStatus* st = refinerApi->CreateTensorWithDataAsOrtValue(
                refinerMemInfo, refFp32InBuf.data(), refFp32InBuf.size() * sizeof(float),
                rShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &rIn);
            if (st) refinerApi->ReleaseStatus(st);
          }

          if (!rIn) continue;
          OrtValue* rOut = nullptr;
          OrtStatus* st = refinerApi->Run(refinerSession, nullptr, rInNames, &rIn, 1, rOutNames, 1, &rOut);
          if (!st && rOut) {
            OrtTensorTypeAndShapeInfo* info = nullptr;
            if (!refinerApi->GetTensorTypeAndShape(rOut, &info) && info) {
              ONNXTensorElementDataType oType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
              refinerApi->GetTensorElementType(info, &oType);
              void* oData = nullptr;
              refinerApi->GetTensorMutableData(rOut, &oData);
              if (oData && oType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
                const uint16_t* r = static_cast<const uint16_t*>(oData);
                const uint16_t* g = r + rPlane;
                const uint16_t* b = g + rPlane;
                for (UINT y = 0; y < rh; ++y) {
                  uint8_t* dstRow = outRgbaBuf.data() + (static_cast<size_t>(ry + y) * outW + rx) * 4;
                  size_t off = static_cast<size_t>(y) * rw;
                  for (UINT x = 0; x < rw; ++x) {
                    dstRow[x * 4 + 0] = static_cast<uint8_t>(dstRow[x * 4 + 0] * keepW + g_halfToByte[r[off + x]] * curCreat + 0.5f);
                    dstRow[x * 4 + 1] = static_cast<uint8_t>(dstRow[x * 4 + 1] * keepW + g_halfToByte[g[off + x]] * curCreat + 0.5f);
                    dstRow[x * 4 + 2] = static_cast<uint8_t>(dstRow[x * 4 + 2] * keepW + g_halfToByte[b[off + x]] * curCreat + 0.5f);
                  }
                }
              } else if (oData && oType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                const float* r = static_cast<const float*>(oData);
                const float* g = r + rPlane;
                const float* b = g + rPlane;
                for (UINT y = 0; y < rh; ++y) {
                  uint8_t* dstRow = outRgbaBuf.data() + (static_cast<size_t>(ry + y) * outW + rx) * 4;
                  size_t off = static_cast<size_t>(y) * rw;
                  for (UINT x = 0; x < rw; ++x) {
                    uint8_t rr = static_cast<uint8_t>(std::clamp(r[off + x], 0.0f, 1.0f) * 255.0f + 0.5f);
                    uint8_t gg = static_cast<uint8_t>(std::clamp(g[off + x], 0.0f, 1.0f) * 255.0f + 0.5f);
                    uint8_t bb = static_cast<uint8_t>(std::clamp(b[off + x], 0.0f, 1.0f) * 255.0f + 0.5f);
                    dstRow[x * 4 + 0] = static_cast<uint8_t>(dstRow[x * 4 + 0] * keepW + rr * curCreat + 0.5f);
                    dstRow[x * 4 + 1] = static_cast<uint8_t>(dstRow[x * 4 + 1] * keepW + gg * curCreat + 0.5f);
                    dstRow[x * 4 + 2] = static_cast<uint8_t>(dstRow[x * 4 + 2] * keepW + bb * curCreat + 0.5f);
                  }
                }
              }
              refinerApi->ReleaseTensorTypeAndShapeInfo(info);
            }
            refinerApi->ReleaseValue(rOut);
          } else if (st) {
            refinerApi->ReleaseStatus(st);
          }
          refinerApi->ReleaseValue(rIn);
        }
      }
    }

    // 4. Upload AI output texture & blend strictly inside the active video rect viewport
    if (ranAi && outW > 0 && outH > 0 && liveRes.ensureOutputTex(dev.Get(), outW, outH)) {
      ctx->UpdateSubresource(liveRes.aiOutTex.Get(), 0, nullptr, outRgbaBuf.data(), outW * 4, 0);

      BlendCB cbData = {
          blend,
          creativity.load(std::memory_order_relaxed),
          dynamicClarity.load(std::memory_order_relaxed),
          sharpen.load(std::memory_order_relaxed),
          uvX0,
          uvY0,
          uvScaleX,
          uvScaleY,
          1.0f / static_cast<float>(outW),
          1.0f / static_cast<float>(outH),
          {0.0f, 0.0f}};
      ctx->UpdateSubresource(liveRes.blendCb.Get(), 0, nullptr, &cbData, 0, 0);

      ID3D11ShaderResourceView* blendSrvs[2] = {liveRes.backBufCopySrv.Get(), liveRes.aiOutSrv.Get()};
      ID3D11Buffer* cbPtr = liveRes.blendCb.Get();

      // If a screenshot was requested, render the EXACT final post-Clarity/post-Refiner/post-Strength
      // shader pass at full upscaled video resolution (outW x outH, zero black bars!) and read it back.
      if (g_captureRequested.exchange(false, std::memory_order_acq_rel)) {
        D3D11_TEXTURE2D_DESC capDesc = {};
        capDesc.Width = outW;
        capDesc.Height = outH;
        capDesc.MipLevels = 1;
        capDesc.ArraySize = 1;
        capDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        capDesc.SampleDesc = {1, 0};
        capDesc.Usage = D3D11_USAGE_DEFAULT;
        capDesc.BindFlags = D3D11_BIND_RENDER_TARGET;
        ComPtr<ID3D11Texture2D> capTex;
        ComPtr<ID3D11RenderTargetView> capRtv;
        bool capOk = false;
        if (SUCCEEDED(dev->CreateTexture2D(&capDesc, nullptr, &capTex)) &&
            SUCCEEDED(dev->CreateRenderTargetView(capTex.Get(), nullptr, &capRtv))) {
          capDesc.Usage = D3D11_USAGE_STAGING;
          capDesc.BindFlags = 0;
          capDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
          ComPtr<ID3D11Texture2D> capStage;
          if (SUCCEEDED(dev->CreateTexture2D(&capDesc, nullptr, &capStage))) {
            D3D11_VIEWPORT capVp = {0.0f, 0.0f, static_cast<float>(outW), static_cast<float>(outH), 0.0f, 1.0f};
            ID3D11RenderTargetView* cRtv = capRtv.Get();
            ctx->OMSetRenderTargets(1, &cRtv, nullptr);
            ctx->RSSetViewports(1, &capVp);
            ctx->PSSetShader(liveRes.psBlend.Get(), nullptr, 0);
            ctx->PSSetConstantBuffers(0, 1, &cbPtr);
            ctx->PSSetShaderResources(0, 2, blendSrvs);
            ctx->Draw(3, 0);
            ctx->PSSetShaderResources(0, 2, nullSrvs);
            ctx->CopyResource(capStage.Get(), capTex.Get());

            D3D11_MAPPED_SUBRESOURCE capMap = {};
            if (SUCCEEDED(ctx->Map(capStage.Get(), 0, D3D11_MAP_READ, 0, &capMap))) {
              std::lock_guard<std::mutex> clk(captureMutex);
              capturedW = static_cast<int>(outW);
              capturedH = static_cast<int>(outH);
              capturedBgra.resize(static_cast<size_t>(outW) * outH * 4);
              const uint8_t* sBase = static_cast<const uint8_t*>(capMap.pData);
              for (UINT y = 0; y < outH; ++y) {
                const uint8_t* sRow = sBase + y * capMap.RowPitch;
                uint8_t* dRow = capturedBgra.data() + static_cast<size_t>(y) * outW * 4;
                for (UINT x = 0; x < outW; ++x) {
                  dRow[x * 4 + 0] = sRow[x * 4 + 2];
                  dRow[x * 4 + 1] = sRow[x * 4 + 1];
                  dRow[x * 4 + 2] = sRow[x * 4 + 0];
                  dRow[x * 4 + 3] = 255;
                }
              }
              lastAiW = capturedW;
              lastAiH = capturedH;
              lastAiBgra = capturedBgra;
              captureDone = true;
              ctx->Unmap(capStage.Get(), 0);
              captureCv.notify_all();
              capOk = true;
            }
          }
        }
        if (!capOk) {
          std::lock_guard<std::mutex> clk(captureMutex);
          const size_t pxCount = static_cast<size_t>(outW) * outH;
          capturedW = static_cast<int>(outW);
          capturedH = static_cast<int>(outH);
          capturedBgra.resize(pxCount * 4);
          for (size_t i = 0; i < pxCount; ++i) {
            capturedBgra[i * 4 + 0] = outRgbaBuf[i * 4 + 2];
            capturedBgra[i * 4 + 1] = outRgbaBuf[i * 4 + 1];
            capturedBgra[i * 4 + 2] = outRgbaBuf[i * 4 + 0];
            capturedBgra[i * 4 + 3] = 255;
          }
          captureDone = true;
          captureCv.notify_all();
        }
      }

      ComPtr<ID3D11RenderTargetView> bbRtv;
      if (SUCCEEDED(dev->CreateRenderTargetView(backBuf.Get(), nullptr, &bbRtv))) {
        D3D11_VIEWPORT outVp = {
            static_cast<float>(activeX),
            static_cast<float>(activeY),
            static_cast<float>(activeW),
            static_cast<float>(activeH),
            0.0f,
            1.0f};
        ID3D11RenderTargetView* targetRtv = bbRtv.Get();

        ctx->OMSetRenderTargets(1, &targetRtv, nullptr);
        ctx->RSSetViewports(1, &outVp);
        ctx->PSSetShader(liveRes.psBlend.Get(), nullptr, 0);
        ctx->PSSetConstantBuffers(0, 1, &cbPtr);
        ctx->PSSetShaderResources(0, 2, blendSrvs);
        ctx->Draw(3, 0);
        ctx->PSSetShaderResources(0, 2, nullSrvs);
      }

      auto t1 = std::chrono::steady_clock::now();
      double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      double prev = liveInferMs.load(std::memory_order_relaxed);
      liveInferMs.store(prev <= 0.1 ? ms : (prev * 0.75 + ms * 0.25), std::memory_order_relaxed);
      framesProcessed.fetch_add(1, std::memory_order_relaxed);
    }

    // 5. Restore libmpv's exact D3D11 immediate context state
    ID3D11RenderTargetView* rRtv = prevRtv.Get();
    ctx->OMSetRenderTargets(1, &rRtv, prevDsv.Get());
    if (numVp > 0) ctx->RSSetViewports(numVp, &prevVp);
    ctx->RSSetState(prevRs.Get());
    ctx->OMSetBlendState(prevBlend.Get(), prevBlendFactor, prevSampleMask);
    ctx->IASetInputLayout(prevLayout.Get());
    ctx->IASetPrimitiveTopology(prevTopo);
    ctx->VSSetShader(prevVs.Get(), nullptr, 0);
    ctx->PSSetShader(prevPs.Get(), nullptr, 0);
    ctx->PSSetShaderResources(0, 2, prevSrvs);
    ID3D11SamplerState* rSamp = prevSamp.Get();
    ctx->PSSetSamplers(0, 1, &rSamp);
    ID3D11Buffer* rCb = prevCb.Get();
    ctx->PSSetConstantBuffers(0, 1, &rCb);
    if (prevSrvs[0]) prevSrvs[0]->Release();
    if (prevSrvs[1]) prevSrvs[1]->Release();
  }

  // Captures the exact final rendered swapchain backbuffer (post-upscaler, post-tonemap) as BGRA8!
  void captureBackBufferToBgra(IDXGISwapChain* sc) {
    if (!g_captureRequested.exchange(false, std::memory_order_acq_rel)) return;

    ComPtr<ID3D11Texture2D> backBuf;
    if (FAILED(sc->GetBuffer(0, IID_PPV_ARGS(&backBuf)))) return;
    ComPtr<ID3D11Device> dev;
    if (FAILED(sc->GetDevice(IID_PPV_ARGS(&dev)))) return;
    ComPtr<ID3D11DeviceContext> ctx;
    dev->GetImmediateContext(&ctx);
    if (!ctx) return;

    D3D11_TEXTURE2D_DESC bbDesc = {};
    backBuf->GetDesc(&bbDesc);
    if (bbDesc.Width == 0 || bbDesc.Height == 0) return;

    UINT activeX = 0, activeY = 0;
    UINT activeW = bbDesc.Width, activeH = bbDesc.Height;
    float uvX0 = 0.0f, uvY0 = 0.0f, uvScaleX = 1.0f, uvScaleY = 1.0f;
    computeActiveVideoRect(
        bbDesc.Width, bbDesc.Height,
        activeX, activeY, activeW, activeH,
        uvX0, uvY0, uvScaleX, uvScaleY);
    const UINT W = activeW;
    const UINT H = activeH;
    if (W == 0 || H == 0) return;

    // Normalize any swapchain format (BGRA8, RGBA8, R10G10B10A2, FP16) -> RGBA8 via our GPU shader
    if (!liveRes.ensureBase(dev.Get())) return;
    if (!liveRes.ensureBackBufCopy(dev.Get(), bbDesc)) return;

    D3D11_TEXTURE2D_DESC rtDesc = {};
    rtDesc.Width = W;
    rtDesc.Height = H;
    rtDesc.MipLevels = 1;
    rtDesc.ArraySize = 1;
    rtDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rtDesc.SampleDesc = {1, 0};
    rtDesc.Usage = D3D11_USAGE_DEFAULT;
    rtDesc.BindFlags = D3D11_BIND_RENDER_TARGET;
    ComPtr<ID3D11Texture2D> normTex;
    ComPtr<ID3D11RenderTargetView> normRtv;
    if (FAILED(dev->CreateTexture2D(&rtDesc, nullptr, &normTex))) return;
    if (FAILED(dev->CreateRenderTargetView(normTex.Get(), nullptr, &normRtv))) return;

    rtDesc.Usage = D3D11_USAGE_STAGING;
    rtDesc.BindFlags = 0;
    rtDesc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    ComPtr<ID3D11Texture2D> stageTex;
    if (FAILED(dev->CreateTexture2D(&rtDesc, nullptr, &stageTex))) return;

    // Save/restore D3D11 state cleanly
    ComPtr<ID3D11RenderTargetView> prevRtv;
    ComPtr<ID3D11DepthStencilView> prevDsv;
    ctx->OMGetRenderTargets(1, &prevRtv, &prevDsv);
    UINT numVp = 1;
    D3D11_VIEWPORT prevVp = {};
    ctx->RSGetViewports(&numVp, &prevVp);
    ComPtr<ID3D11VertexShader> prevVs;
    ComPtr<ID3D11PixelShader> prevPs;
    ctx->VSGetShader(&prevVs, nullptr, nullptr);
    ctx->PSGetShader(&prevPs, nullptr, nullptr);
    ID3D11ShaderResourceView* prevSrvs[1] = {nullptr};
    ctx->PSGetShaderResources(0, 1, prevSrvs);
    ComPtr<ID3D11SamplerState> prevSamp;
    ctx->PSGetSamplers(0, 1, &prevSamp);
    D3D11_PRIMITIVE_TOPOLOGY prevTopo = D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED;
    ctx->IAGetPrimitiveTopology(&prevTopo);
    ComPtr<ID3D11InputLayout> prevLayout;
    ctx->IAGetInputLayout(&prevLayout);
    ComPtr<ID3D11BlendState> prevBlend;
    FLOAT prevBlendFactor[4] = {};
    UINT prevSampleMask = 0xFFFFFFFFu;
    ctx->OMGetBlendState(&prevBlend, prevBlendFactor, &prevSampleMask);
    ComPtr<ID3D11RasterizerState> prevRs;
    ctx->RSGetState(&prevRs);

    ctx->CopyResource(liveRes.backBufCopy.Get(), backBuf.Get());
    CropCB fullCrop = {uvX0, uvY0, uvScaleX, uvScaleY};
    ctx->UpdateSubresource(liveRes.cropCb.Get(), 0, nullptr, &fullCrop, 0, 0);
    D3D11_VIEWPORT vp = {0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
    ID3D11RenderTargetView* rtv = normRtv.Get();
    ID3D11ShaderResourceView* srv = liveRes.backBufCopySrv.Get();
    ID3D11SamplerState* samp = liveRes.sampler.Get();
    ID3D11Buffer* fullCbPtr = liveRes.cropCb.Get();
    ComPtr<ID3D11Buffer> prevCapCb;
    ctx->PSGetConstantBuffers(0, 1, &prevCapCb);

    ctx->OMSetRenderTargets(1, &rtv, nullptr);
    ctx->RSSetViewports(1, &vp);
    ctx->RSSetState(liveRes.rsState.Get());
    ctx->OMSetBlendState(liveRes.blendState.Get(), nullptr, 0xFFFFFFFFu);
    ctx->IASetInputLayout(nullptr);
    ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ctx->VSSetShader(liveRes.vs.Get(), nullptr, 0);
    ctx->PSSetShader(liveRes.psCopy.Get(), nullptr, 0);
    ctx->PSSetConstantBuffers(0, 1, &fullCbPtr);
    ctx->PSSetShaderResources(0, 1, &srv);
    ctx->PSSetSamplers(0, 1, &samp);
    ctx->Draw(3, 0);

    ID3D11ShaderResourceView* nullSrv = nullptr;
    ctx->PSSetShaderResources(0, 1, &nullSrv);
    ctx->CopyResource(stageTex.Get(), normTex.Get());

    D3D11_MAPPED_SUBRESOURCE mapped = {};
    if (SUCCEEDED(ctx->Map(stageTex.Get(), 0, D3D11_MAP_READ, 0, &mapped))) {
      std::lock_guard<std::mutex> clk(captureMutex);
      capturedW = static_cast<int>(W);
      capturedH = static_cast<int>(H);
      capturedBgra.resize(static_cast<size_t>(W) * H * 4);
      const uint8_t* srcBase = static_cast<const uint8_t*>(mapped.pData);
      for (UINT y = 0; y < H; ++y) {
        const uint8_t* srcRow = srcBase + y * mapped.RowPitch;
        uint8_t* dstRow = capturedBgra.data() + static_cast<size_t>(y) * W * 4;
        for (UINT x = 0; x < W; ++x) {
          // Convert RGBA -> BGRA for Electron nativeImage.createFromBitmap
          dstRow[x * 4 + 0] = srcRow[x * 4 + 2];
          dstRow[x * 4 + 1] = srcRow[x * 4 + 1];
          dstRow[x * 4 + 2] = srcRow[x * 4 + 0];
          dstRow[x * 4 + 3] = 255;
        }
      }
      captureDone = true;
      ctx->Unmap(stageTex.Get(), 0);
      captureCv.notify_all();
    }

    ID3D11RenderTargetView* rRtv = prevRtv.Get();
    ctx->OMSetRenderTargets(1, &rRtv, prevDsv.Get());
    if (numVp > 0) ctx->RSSetViewports(numVp, &prevVp);
    ctx->RSSetState(prevRs.Get());
    ctx->OMSetBlendState(prevBlend.Get(), prevBlendFactor, prevSampleMask);
    ctx->IASetInputLayout(prevLayout.Get());
    ctx->IASetPrimitiveTopology(prevTopo);
    ctx->VSSetShader(prevVs.Get(), nullptr, 0);
    ctx->PSSetShader(prevPs.Get(), nullptr, 0);
    ctx->PSSetShaderResources(0, 1, prevSrvs);
    ID3D11SamplerState* rSamp = prevSamp.Get();
    ctx->PSSetSamplers(0, 1, &rSamp);
    ID3D11Buffer* rCapCb = prevCapCb.Get();
    ctx->PSSetConstantBuffers(0, 1, &rCapCb);
    if (prevSrvs[0]) prevSrvs[0]->Release();
  }
};

// Active UpscalerStage::Impl instance for the DXGI Present hook
static UpscalerStage::Impl* g_activeImpl = nullptr;

static bool isTargetSwapChain(IDXGISwapChain* sc) {
  if (!g_targetHwnd) return false;
  DXGI_SWAP_CHAIN_DESC desc = {};
  if (SUCCEEDED(sc->GetDesc(&desc))) {
    // Composition swapchains (used by libplacebo on Win10/11) have OutputWindow == nullptr.
    // Inside Electron's main process, libmpv is the only D3D11 swapchain presenter.
    if (desc.OutputWindow == nullptr || desc.OutputWindow == g_targetHwnd || GetParent(desc.OutputWindow) == g_targetHwnd) {
      return true;
    }
    return false;
  }
  return true; // Composition swapchains may fail GetDesc; allow in main process
}

static void runPresentHookBody(IDXGISwapChain* sc) {
  const bool doAi = g_liveAiEnabled.load(std::memory_order_relaxed);
  const bool doCap = g_captureRequested.load(std::memory_order_relaxed);
  if (!doAi && !doCap) return;
  if (!g_activeImpl || !isTargetSwapChain(sc)) return;
  t_inPresentHook = true;
  if (doAi) g_activeImpl->processSwapChainFrame(sc);
  if (doCap) g_activeImpl->captureBackBufferToBgra(sc);
  t_inPresentHook = false;
}

static HRESULT STDMETHODCALLTYPE HookedPresent(IDXGISwapChain* sc, UINT syncInterval, UINT flags) {
  if (!t_inPresentHook) runPresentHookBody(sc);
  return g_origPresent(sc, syncInterval, flags);
}

static HRESULT STDMETHODCALLTYPE HookedPresent1(
    IDXGISwapChain1* sc,
    UINT syncInterval,
    UINT flags,
    const DXGI_PRESENT_PARAMETERS* params) {
  if (!t_inPresentHook) runPresentHookBody(sc);
  return g_origPresent1(sc, syncInterval, flags, params);
}

static HRESULT STDMETHODCALLTYPE HookedCompPresent(IDXGISwapChain* sc, UINT syncInterval, UINT flags) {
  if (!t_inPresentHook) runPresentHookBody(sc);
  return g_origCompPresent(sc, syncInterval, flags);
}

static HRESULT STDMETHODCALLTYPE HookedCompPresent1(
    IDXGISwapChain1* sc,
    UINT syncInterval,
    UINT flags,
    const DXGI_PRESENT_PARAMETERS* params) {
  if (!t_inPresentHook) runPresentHookBody(sc);
  return g_origCompPresent1(sc, syncInterval, flags, params);
}

UpscalerStage::UpscalerStage() : impl_(new Impl()) {
  g_activeImpl = impl_;
}

UpscalerStage::~UpscalerStage() {
  g_liveAiEnabled.store(false);
  g_activeImpl = nullptr;
  delete impl_;
  impl_ = nullptr;
}

void UpscalerStage::installSwapChainHook(HWND targetHwnd) {
  g_targetHwnd = targetHwnd;
  if (g_hookInstalled.load()) return;

  // Create a temporary dummy D3D11 device + IDXGISwapChain1 to locate the real dxgi.dll vtable
  WNDCLASSEXW wc = {};
  wc.cbSize = sizeof(WNDCLASSEXW);
  wc.lpfnWndProc = DefWindowProcW;
  wc.hInstance = GetModuleHandleW(nullptr);
  wc.lpszClassName = L"LumaDxgiProbeWnd";
  RegisterClassExW(&wc);

  HWND dummyHwnd = CreateWindowExW(
      0, L"LumaDxgiProbeWnd", L"", WS_OVERLAPPEDWINDOW,
      0, 0, 64, 64, nullptr, nullptr, GetModuleHandleW(nullptr), nullptr);
  if (!dummyHwnd) return;

  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
  if (SUCCEEDED(D3D11CreateDevice(
          nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0,
          &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx))) {
    ComPtr<IDXGIDevice> dxgiDev;
    ComPtr<IDXGIAdapter> adapter;
    ComPtr<IDXGIFactory2> factory;
    if (SUCCEEDED(dev.As(&dxgiDev)) &&
        SUCCEEDED(dxgiDev->GetAdapter(&adapter)) &&
        SUCCEEDED(adapter->GetParent(IID_PPV_ARGS(&factory)))) {
      DXGI_SWAP_CHAIN_DESC1 scd = {};
      scd.Width = 64;
      scd.Height = 64;
      scd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
      scd.SampleDesc = {1, 0};
      scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
      scd.BufferCount = 2;
      scd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;

      ComPtr<IDXGISwapChain1> sc1;
      if (SUCCEEDED(factory->CreateSwapChainForHwnd(dev.Get(), dummyHwnd, &scd, nullptr, nullptr, &sc1))) {
        void** vtbl = *reinterpret_cast<void***>(sc1.Get());
        if (vtbl) {
          DWORD oldProt = 0;
          if (VirtualProtect(&vtbl[8], sizeof(void*) * 16, PAGE_EXECUTE_READWRITE, &oldProt)) {
            g_swapChainVtbl = vtbl;
            g_origPresent = reinterpret_cast<fn_Present>(vtbl[8]);
            g_origPresent1 = reinterpret_cast<fn_Present1>(vtbl[22]);
            vtbl[8] = reinterpret_cast<void*>(&HookedPresent);
            vtbl[22] = reinterpret_cast<void*>(&HookedPresent1);
            VirtualProtect(&vtbl[8], sizeof(void*) * 16, oldProt, &oldProt);
            g_hookInstalled.store(true);
          }
        }
      }

      // Also hook DirectComposition swapchain vtable if dxgi.dll uses a separate class
      ComPtr<IDXGISwapChain1> scComp;
      scd.AlphaMode = DXGI_ALPHA_MODE_IGNORE;
      if (SUCCEEDED(factory->CreateSwapChainForComposition(dev.Get(), &scd, nullptr, &scComp))) {
        void** compVtbl = *reinterpret_cast<void***>(scComp.Get());
        if (compVtbl && compVtbl != g_swapChainVtbl) {
          DWORD oldProt = 0;
          if (VirtualProtect(&compVtbl[8], sizeof(void*) * 16, PAGE_EXECUTE_READWRITE, &oldProt)) {
            g_swapChainCompVtbl = compVtbl;
            g_origCompPresent = reinterpret_cast<fn_Present>(compVtbl[8]);
            g_origCompPresent1 = reinterpret_cast<fn_Present1>(compVtbl[22]);
            compVtbl[8] = reinterpret_cast<void*>(&HookedCompPresent);
            compVtbl[22] = reinterpret_cast<void*>(&HookedCompPresent1);
            VirtualProtect(&compVtbl[8], sizeof(void*) * 16, oldProt, &oldProt);
            g_hookInstalled.store(true);
          }
        }
      }
    }
  }

  DestroyWindow(dummyHwnd);
}

UpscalerRuntimeInfo UpscalerStage::probeRuntime(const std::wstring& ortDir, const std::wstring& trtDir) {
  std::lock_guard<std::mutex> lock(mutex_);

  bool isNvidia = false;
  queryDxgiAdapterInfo(
      impl_->dxgiAdapter,
      impl_->runtime.gpuName,
      impl_->runtime.driverVersion,
      impl_->runtime.vramTotalMb,
      impl_->runtime.vramUsedMb,
      isNvidia,
      impl_->runtime.hdrDisplayDetected,
      impl_->runtime.hdrDisplayMaxNits);
  impl_->runtime.rtxVsrAvailable = isNvidia;
  impl_->telemetry.vramTotalMb = impl_->runtime.vramTotalMb;
  impl_->telemetry.vramUsedMb = impl_->runtime.vramUsedMb;

  if (!impl_->ortApi) {
    namespace fs = std::filesystem;
    std::wstring dmlPath = ortDir.empty() ? L"DirectML.dll" : (fs::path(ortDir) / L"DirectML.dll").wstring();
    std::wstring ortPath = ortDir.empty() ? L"onnxruntime.dll" : (fs::path(ortDir) / L"onnxruntime.dll").wstring();

    if (!impl_->dmlDll && fs::exists(dmlPath)) impl_->dmlDll = LoadLibraryW(dmlPath.c_str());
    if (!impl_->ortDll && fs::exists(ortPath)) impl_->ortDll = LoadLibraryW(ortPath.c_str());
    if (!impl_->ortDll) impl_->ortDll = LoadLibraryW(L"onnxruntime.dll");

    if (impl_->ortDll) {
      auto getApiBase = reinterpret_cast<fn_OrtGetApiBase>(GetProcAddress(impl_->ortDll, "OrtGetApiBase"));
      if (getApiBase) {
        const OrtApiBase* base = getApiBase();
        if (base) {
          impl_->ortApi = base->GetApi(ORT_API_VERSION);
          if (impl_->ortApi) {
            const void* dmlRaw = nullptr;
            OrtStatus* st = impl_->ortApi->GetExecutionProviderApi("DML", ORT_API_VERSION, &dmlRaw);
            if (!st && dmlRaw) impl_->dmlApi = static_cast<const OrtDmlApi*>(dmlRaw);
            if (st) impl_->ortApi->ReleaseStatus(st);
          }
        }
      }
    }
  }
  impl_->runtime.onnxDirectMlAvailable = (impl_->ortApi != nullptr && impl_->dmlApi != nullptr);

  if (!impl_->nvinferDll) {
    namespace fs = std::filesystem;
    if (!trtDir.empty() && fs::exists(trtDir) && !impl_->trtDllCookie) {
      impl_->trtDllCookie = AddDllDirectory(trtDir.c_str());
    }
    const wchar_t* trtNames[] = {L"nvinfer_10.dll", L"nvinfer_lean_10.dll", L"nvinfer.dll"};
    for (const wchar_t* name : trtNames) {
      if (!trtDir.empty()) {
        fs::path p = fs::path(trtDir) / name;
        if (fs::exists(p)) {
          impl_->nvinferDll = LoadLibraryExW(p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
          if (impl_->nvinferDll) break;
        }
      }
      impl_->nvinferDll = LoadLibraryW(name);
      if (impl_->nvinferDll) break;
    }
  }
  if (!impl_->cudartDll) {
    namespace fs = std::filesystem;
    const wchar_t* cudaNames[] = {L"cudart64_12.dll", L"cudart64_110.dll"};
    for (const wchar_t* name : cudaNames) {
      if (!trtDir.empty()) {
        fs::path p = fs::path(trtDir) / name;
        if (fs::exists(p)) {
          impl_->cudartDll = LoadLibraryExW(p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
          if (impl_->cudartDll) break;
        }
      }
      impl_->cudartDll = LoadLibraryW(name);
      if (impl_->cudartDll) break;
    }
    if (impl_->cudartDll) {
      impl_->pCudaStreamCreate = reinterpret_cast<fn_cudaStreamCreate>(GetProcAddress(impl_->cudartDll, "cudaStreamCreate"));
      impl_->pCudaStreamDestroy = reinterpret_cast<fn_cudaStreamDestroy>(GetProcAddress(impl_->cudartDll, "cudaStreamDestroy"));
      impl_->pCudaStreamSynchronize = reinterpret_cast<fn_cudaStreamSynchronize>(GetProcAddress(impl_->cudartDll, "cudaStreamSynchronize"));
      impl_->pCudaMemGetInfo = reinterpret_cast<fn_cudaMemGetInfo>(GetProcAddress(impl_->cudartDll, "cudaMemGetInfo"));
      impl_->pCudaGraphicsD3D11RegisterResource = reinterpret_cast<fn_cudaGraphicsD3D11RegisterResource>(GetProcAddress(impl_->cudartDll, "cudaGraphicsD3D11RegisterResource"));
      impl_->pCudaGraphicsUnregisterResource = reinterpret_cast<fn_cudaGraphicsUnregisterResource>(GetProcAddress(impl_->cudartDll, "cudaGraphicsUnregisterResource"));
      impl_->pCudaGraphicsMapResources = reinterpret_cast<fn_cudaGraphicsMapResources>(GetProcAddress(impl_->cudartDll, "cudaGraphicsMapResources"));
      impl_->pCudaGraphicsUnmapResources = reinterpret_cast<fn_cudaGraphicsUnmapResources>(GetProcAddress(impl_->cudartDll, "cudaGraphicsUnmapResources"));
    }
  }
  // Load ONNX Runtime GPU (TensorrtExecutionProvider) from ~/.luma-player/tensorrt/ if installed.
  // Load via onnxruntime_trt.dll (copy of ort-gpu's onnxruntime.dll) so Windows' DLL loader
  // does NOT collide with the already-loaded DirectML onnxruntime.dll!
  if (!impl_->trtOrtApi && !trtDir.empty()) {
    namespace fs = std::filesystem;
    fs::path trtOrtOrig = fs::path(trtDir) / L"onnxruntime.dll";
    fs::path trtOrtAlias = fs::path(trtDir) / L"onnxruntime_trt.dll";
    fs::path trtEpPath = fs::path(trtDir) / L"onnxruntime_providers_tensorrt.dll";
    if (fs::exists(trtOrtOrig) && fs::exists(trtEpPath)) {
      if (!fs::exists(trtOrtAlias)) {
        std::error_code ec;
        fs::copy_file(trtOrtOrig, trtOrtAlias, fs::copy_options::overwrite_existing, ec);
      }
      // SetDllDirectoryW so internal LoadLibraryW("onnxruntime_providers_tensorrt.dll") finds TRT + CUDA DLLs
      SetDllDirectoryW(trtDir.c_str());
      fs::path toLoad = fs::exists(trtOrtAlias) ? trtOrtAlias : trtOrtOrig;
      impl_->trtOrtDll = LoadLibraryW(toLoad.c_str());
      if (impl_->trtOrtDll) {
        auto getApiBase = reinterpret_cast<fn_OrtGetApiBase>(GetProcAddress(impl_->trtOrtDll, "OrtGetApiBase"));
        if (getApiBase) {
          const OrtApiBase* base = getApiBase();
          if (base) impl_->trtOrtApi = base->GetApi(ORT_API_VERSION);
        }
      }
    }
  }
  impl_->runtime.tensorRtAvailable = (impl_->nvinferDll != nullptr && impl_->cudartDll != nullptr && impl_->trtOrtApi != nullptr);
  impl_->runtime.trtexecPath = findTrtexec(trtDir);
  impl_->runtime.trtexecAvailable = !impl_->runtime.trtexecPath.empty();

  return impl_->runtime;
}

UpscalerTelemetry UpscalerStage::loadModel(
    const std::string& modelPathUtf8,
    int sourceWidth,
    int sourceHeight,
    double sourceFps,
    int maxInputHeight,
    const std::string& trtCacheDirUtf8) {
  namespace fs = std::filesystem;
  uint64_t myGen = 0;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    myGen = impl_->loadGen.fetch_add(1) + 1;
    impl_->unloadSession();
    impl_->telemetry.engine = "local-ai";
    impl_->maxInputHeight.store(maxInputHeight);
    if (sourceWidth > 0 && sourceHeight > 0) {
      impl_->videoSrcW.store(sourceWidth, std::memory_order_relaxed);
      impl_->videoSrcH.store(sourceHeight, std::memory_order_relaxed);
    }

    fs::path modelPath(utf8ToWide(modelPathUtf8));
    if (!fs::exists(modelPath)) {
      impl_->isLoadingModel.store(false);
      impl_->telemetry.status = "error";
      impl_->telemetry.statusDetail = "Model file not found.";
      impl_->refreshVram();
      return impl_->telemetry;
    }

    std::string ext = toLower(wideToUtf8(modelPath.extension().wstring()));
    std::string stem = wideToUtf8(modelPath.stem().wstring());
    impl_->telemetry.modelName = stem;
    impl_->telemetry.scaleFactor = inferScaleFromFilename(stem);
    impl_->telemetry.precision = (toLower(stem).find("fp32") != std::string::npos) ? "FP32" : "FP16";

    if (ext != ".onnx") {
      // .engine -> optional TensorRT FP16 dynamic runtime
      impl_->isLoadingModel.store(false);
      impl_->telemetry.backend = "TensorRT FP16";
      if (!impl_->runtime.tensorRtAvailable) {
        impl_->telemetry.status = "missing-runtime";
        impl_->telemetry.statusDetail =
            "TensorRT runtime DLLs (nvinfer_10.dll / cudart64_12.dll) not found. "
            "Select an .onnx model to run live on GPU via bundled DirectML, or enable TensorRT Accelerator.";
        impl_->refreshVram();
        return impl_->telemetry;
      }
      std::ifstream ifs(modelPath, std::ios::binary | std::ios::ate);
      if (!ifs.is_open() || ifs.tellg() < 64) {
        impl_->telemetry.status = "error";
        impl_->telemetry.statusDetail = "Invalid or empty TensorRT .engine file.";
        impl_->refreshVram();
        return impl_->telemetry;
      }
      if (impl_->pCudaStreamCreate) impl_->pCudaStreamCreate(&impl_->cudaStream);
      impl_->loadedModelPath = modelPathUtf8;
      impl_->refreshVram();
      impl_->updateBudgetState(sourceWidth, sourceHeight, sourceFps, maxInputHeight);
      return impl_->telemetry;
    }

    // For .onnx: kick off session creation + TensorRT engine build/warmup on a background thread
    // so Electron's UI thread and libmpv's render thread NEVER freeze!
    impl_->isLoadingModel.store(true);
    impl_->telemetry.status = "compiling";
    impl_->telemetry.backend = (impl_->runtime.tensorRtAvailable && impl_->trtOrtApi)
                                   ? "TensorRT FP16 (Building...)"
                                   : "ONNX DirectML (Loading...)";
    impl_->telemetry.statusDetail = (impl_->runtime.tensorRtAvailable && impl_->trtOrtApi)
                                        ? "Building/loading cached TensorRT FP16 engine in background..."
                                        : "Loading DirectML GPU session...";
    impl_->refreshVram();
  }

  // Detach any previous loader thread cleanly (myGen invalidates its result if still running)
  if (impl_->loaderThread.joinable()) {
    impl_->loaderThread.detach();
  }

  impl_->loaderThread = std::thread([this, myGen, modelPathUtf8, sourceWidth, sourceHeight, sourceFps, maxInputHeight, trtCacheDirUtf8]() {
    namespace fs = std::filesystem;
    fs::path modelPath(utf8ToWide(modelPathUtf8));

    OrtSession* newSession = nullptr;
    const OrtApi* chosenApi = nullptr;
    OrtMemoryInfo* chosenMem = nullptr;
    std::string chosenBackend;
    std::string errMsg;

    // 1. Prefer Classic TensorrtExecutionProvider (FP16 + dynamic shape profile + version-keyed engine cache)
    if (impl_->runtime.tensorRtAvailable && impl_->trtOrtApi) {
      const OrtApi* tapi = impl_->trtOrtApi;
      if (!impl_->trtOrtEnv) {
        OrtStatus* st = tapi->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "LumaUpscalerTRT", &impl_->trtOrtEnv);
        if (st) tapi->ReleaseStatus(st);
      }
      if (impl_->trtOrtEnv && !impl_->trtCpuMemInfo) {
        OrtStatus* sm = tapi->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &impl_->trtCpuMemInfo);
        if (sm) tapi->ReleaseStatus(sm);
      }
      if (impl_->trtOrtEnv) {
        OrtSessionOptions* opts = nullptr;
        OrtTensorRTProviderOptionsV2* trtOpts = nullptr;
        OrtStatus* st = tapi->CreateSessionOptions(&opts);
        if (!st) st = tapi->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
        if (!st) st = tapi->CreateTensorRTProviderOptions(&trtOpts);
        if (!st && trtOpts) {
          // Use 540x960 maxShapes for 4x models (matches 480x480 tiler & prevents 8 GB VRAM OOM),
          // and 1080x1920 maxShapes for 2x models (covers full native 1080p in 1 pass).
          const bool is4x = (impl_->telemetry.scaleFactor >= 4);
          std::vector<const char*> keys = {
              "trt_fp16_enable",
              "trt_max_workspace_size",
              "trt_profile_min_shapes",
              "trt_profile_opt_shapes",
              "trt_profile_max_shapes",
          };
          std::vector<const char*> vals = {
              "1",
              "2147483648",
              is4x ? "input:1x3x64x64" : "input:1x3x180x320",
              is4x ? "input:1x3x480x480" : "input:1x3x540x960",
              is4x ? "input:1x3x540x960" : "input:1x3x1080x1920",
          };
          if (!trtCacheDirUtf8.empty()) {
            std::error_code ec;
            fs::create_directories(fs::path(utf8ToWide(trtCacheDirUtf8)), ec);
            keys.push_back("trt_engine_cache_enable");
            vals.push_back("1");
            keys.push_back("trt_engine_cache_path");
            vals.push_back(trtCacheDirUtf8.c_str());
          }
          st = tapi->UpdateTensorRTProviderOptions(trtOpts, keys.data(), vals.data(), keys.size());
          if (!st) st = tapi->SessionOptionsAppendExecutionProvider_TensorRT_V2(opts, trtOpts);
        }
        if (!st) {
          st = tapi->CreateSession(impl_->trtOrtEnv, modelPath.c_str(), opts, &newSession);
        }
        if (trtOpts) tapi->ReleaseTensorRTProviderOptions(trtOpts);
        if (opts) tapi->ReleaseSessionOptions(opts);

        if (!st && newSession) {
          chosenApi = tapi;
          chosenMem = impl_->trtCpuMemInfo;
          chosenBackend = "TensorRT FP16 (Live)";
        } else {
          if (st) {
            errMsg = tapi->GetErrorMessage(st);
            tapi->ReleaseStatus(st);
          }
          if (newSession) {
            tapi->ReleaseSession(newSession);
            newSession = nullptr;
          }
        }
      }
    }

    // 2. Automatic fallback to bundled DirectML GPU if TensorRT is not installed or failed
    if (!newSession && impl_->runtime.onnxDirectMlAvailable && impl_->ortApi && impl_->dmlApi) {
      const OrtApi* api = impl_->ortApi;
      if (!impl_->ortEnv) {
        OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "LumaUpscaler", &impl_->ortEnv);
        if (st) api->ReleaseStatus(st);
      }
      if (impl_->ortEnv && !impl_->cpuMemInfo) {
        OrtStatus* sm = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &impl_->cpuMemInfo);
        if (sm) api->ReleaseStatus(sm);
      }
      if (impl_->ortEnv) {
        OrtSessionOptions* opts = nullptr;
        OrtStatus* st = api->CreateSessionOptions(&opts);
        if (!st) st = api->DisableMemPattern(opts);
        if (!st) st = api->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
        if (!st) st = api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
        if (!st) st = impl_->dmlApi->SessionOptionsAppendExecutionProvider_DML(opts, 0);
        if (!st) st = api->CreateSession(impl_->ortEnv, modelPath.c_str(), opts, &newSession);
        if (opts) api->ReleaseSessionOptions(opts);
        if (!st && newSession) {
          chosenApi = api;
          chosenMem = impl_->cpuMemInfo;
          chosenBackend = "ONNX DirectML (Live)";
        } else {
          if (st) {
            errMsg = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
          }
          if (newSession) {
            api->ReleaseSession(newSession);
            newSession = nullptr;
          }
        }
      }
    }

    // Query input/output names & run 1 warmup pass OFF the render thread so TRT finishes engine build!
    std::string inNameStr, outNameStr;
    ONNXTensorElementDataType inType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if (newSession && chosenApi && chosenMem) {
      OrtAllocator* allocator = nullptr;
      chosenApi->GetAllocatorWithDefaultOptions(&allocator);
      char* inName = nullptr;
      char* outName = nullptr;
      if (allocator) {
        if (OrtStatus* s1 = chosenApi->SessionGetInputName(newSession, 0, allocator, &inName)) {
          chosenApi->ReleaseStatus(s1);
        } else if (inName) {
          inNameStr = inName;
          chosenApi->AllocatorFree(allocator, inName);
        }
        if (OrtStatus* s2 = chosenApi->SessionGetOutputName(newSession, 0, allocator, &outName)) {
          chosenApi->ReleaseStatus(s2);
        } else if (outName) {
          outNameStr = outName;
          chosenApi->AllocatorFree(allocator, outName);
        }
      }
      OrtTypeInfo* inTypeInfo = nullptr;
      if (OrtStatus* s3 = chosenApi->SessionGetInputTypeInfo(newSession, 0, &inTypeInfo)) {
        chosenApi->ReleaseStatus(s3);
      } else if (inTypeInfo) {
        const OrtTensorTypeAndShapeInfo* tensorInfo = nullptr;
        if (OrtStatus* s4 = chosenApi->CastTypeInfoToTensorInfo(inTypeInfo, &tensorInfo)) {
          chosenApi->ReleaseStatus(s4);
        } else if (tensorInfo) {
          chosenApi->GetTensorElementType(tensorInfo, &inType);
        }
        chosenApi->ReleaseTypeInfo(inTypeInfo);
      }

      // 1-frame warmup pass at 320x180 (inside dynamic profile) to pre-build/load TRT engine off-thread!
      if (!inNameStr.empty() && !outNameStr.empty()) {
        const int64_t wShape[4] = {1, 3, 180, 320};
        const size_t cnt = 1ULL * 3 * 180 * 320;
        OrtValue* wIn = nullptr;
        std::vector<uint16_t> wFp16;
        std::vector<float> wFp32;
        if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
          wFp16.assign(cnt, 0x3800);
          OrtStatus* sw = chosenApi->CreateTensorWithDataAsOrtValue(
              chosenMem, wFp16.data(), wFp16.size() * sizeof(uint16_t),
              wShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &wIn);
          if (sw) chosenApi->ReleaseStatus(sw);
        } else {
          wFp32.assign(cnt, 0.5f);
          OrtStatus* sw = chosenApi->CreateTensorWithDataAsOrtValue(
              chosenMem, wFp32.data(), wFp32.size() * sizeof(float),
              wShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &wIn);
          if (sw) chosenApi->ReleaseStatus(sw);
        }
        if (wIn) {
          const char* ins[] = {inNameStr.c_str()};
          const char* outs[] = {outNameStr.c_str()};
          OrtValue* wOut = nullptr;
          OrtStatus* sr = chosenApi->Run(newSession, nullptr, ins, &wIn, 1, outs, 1, &wOut);
          if (sr) chosenApi->ReleaseStatus(sr);
          if (wOut) chosenApi->ReleaseValue(wOut);
          chosenApi->ReleaseValue(wIn);
        }
      }
    }

    // Commit the loaded session only if no newer load/unload happened while we were building
    std::lock_guard<std::mutex> lock(mutex_);
    if (impl_->loadGen.load() != myGen) {
      if (newSession && chosenApi) chosenApi->ReleaseSession(newSession);
      return;
    }

    impl_->isLoadingModel.store(false);
    if (!newSession || !chosenApi) {
      impl_->telemetry.status = "error";
      impl_->telemetry.statusDetail = errMsg.empty() ? "Failed to initialize AI model." : errMsg;
      impl_->refreshVram();
      return;
    }

    {
      std::lock_guard<std::mutex> ilock(impl_->inferMutex);
      impl_->ortSession = newSession;
      impl_->activeApi = chosenApi;
      impl_->activeMemInfo = chosenMem;
      impl_->ortInputName = inNameStr;
      impl_->ortOutputName = outNameStr;
      impl_->ortInputType = inType;
    }
    impl_->telemetry.backend = chosenBackend;
    impl_->telemetry.precision = (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) ? "FP16" : "FP32";
    impl_->loadedModelPath = modelPathUtf8;
    g_liveAiEnabled.store(true, std::memory_order_release);
    impl_->refreshVram();
    impl_->updateBudgetState(sourceWidth, sourceHeight, sourceFps, maxInputHeight);
  });

  std::lock_guard<std::mutex> lock(mutex_);
  return impl_->telemetry;
}

void UpscalerStage::unloadModel() {
  std::lock_guard<std::mutex> lock(mutex_);
  impl_->loadGen.fetch_add(1);
  impl_->isLoadingModel.store(false);
  impl_->unloadSession();
  impl_->telemetry.modelName.clear();
  impl_->telemetry.inferMs = 0.0;
  impl_->telemetry.framesProcessed = 0;
  impl_->telemetry.exceedsBudget = false;
  impl_->telemetry.exceedsMaxShape = false;
  impl_->telemetry.status = (impl_->telemetry.engine == "local-ai") ? "idle" : "ready";
  impl_->telemetry.statusDetail.clear();
  impl_->refreshVram();
}

void UpscalerStage::unloadRefinerModel() {
  std::lock_guard<std::mutex> lock(mutex_);
  impl_->unloadRefiner();
}

void UpscalerStage::loadRefinerModel(const std::string& refinerPathUtf8, const std::string& trtCacheDirUtf8) {
  namespace fs = std::filesystem;
  uint64_t myGen = 0;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (refinerPathUtf8.empty() || !fs::exists(fs::path(utf8ToWide(refinerPathUtf8)))) {
      impl_->unloadRefiner();
      return;
    }
    if (impl_->loadedRefinerPath == refinerPathUtf8 && impl_->refinerSession) return;
    impl_->unloadRefiner();
    myGen = impl_->refinerLoadGen.fetch_add(1) + 1;
  }

  if (impl_->refinerLoaderThread.joinable()) impl_->refinerLoaderThread.detach();

  impl_->refinerLoaderThread = std::thread([this, myGen, refinerPathUtf8, trtCacheDirUtf8]() {
    namespace fs = std::filesystem;
    fs::path modelPath(utf8ToWide(refinerPathUtf8));

    OrtSession* newSess = nullptr;
    const OrtApi* chosenApi = nullptr;
    OrtMemoryInfo* chosenMem = nullptr;

    // 1. Prefer TensorRT FP16 (min=64x64, opt=960x540, max=1920x1080) with version-keyed cache
    if (impl_->runtime.tensorRtAvailable && impl_->trtOrtApi) {
      const OrtApi* tapi = impl_->trtOrtApi;
      if (!impl_->trtOrtEnv) {
        OrtStatus* st = tapi->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "LumaUpscalerTRT", &impl_->trtOrtEnv);
        if (st) tapi->ReleaseStatus(st);
      }
      if (impl_->trtOrtEnv && !impl_->trtCpuMemInfo) {
        OrtStatus* sm = tapi->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &impl_->trtCpuMemInfo);
        if (sm) tapi->ReleaseStatus(sm);
      }
      if (impl_->trtOrtEnv) {
        OrtSessionOptions* opts = nullptr;
        OrtTensorRTProviderOptionsV2* trtOpts = nullptr;
        OrtStatus* st = tapi->CreateSessionOptions(&opts);
        if (!st) st = tapi->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
        if (!st) st = tapi->CreateTensorRTProviderOptions(&trtOpts);
        if (!st && trtOpts) {
          std::vector<const char*> keys = {
              "trt_fp16_enable",
              "trt_max_workspace_size",
              "trt_profile_min_shapes",
              "trt_profile_opt_shapes",
              "trt_profile_max_shapes",
          };
          std::vector<const char*> vals = {
              "1",
              "1073741824",
              "input:1x3x64x64",
              "input:1x3x540x960",
              "input:1x3x1080x1920",
          };
          if (!trtCacheDirUtf8.empty()) {
            std::error_code ec;
            fs::create_directories(fs::path(utf8ToWide(trtCacheDirUtf8)), ec);
            keys.push_back("trt_engine_cache_enable");
            vals.push_back("1");
            keys.push_back("trt_engine_cache_path");
            vals.push_back(trtCacheDirUtf8.c_str());
          }
          st = tapi->UpdateTensorRTProviderOptions(trtOpts, keys.data(), vals.data(), keys.size());
          if (!st) st = tapi->SessionOptionsAppendExecutionProvider_TensorRT_V2(opts, trtOpts);
        }
        if (!st) st = tapi->CreateSession(impl_->trtOrtEnv, modelPath.c_str(), opts, &newSess);
        if (trtOpts) tapi->ReleaseTensorRTProviderOptions(trtOpts);
        if (opts) tapi->ReleaseSessionOptions(opts);
        if (!st && newSess) {
          chosenApi = tapi;
          chosenMem = impl_->trtCpuMemInfo;
        } else {
          if (st) tapi->ReleaseStatus(st);
          if (newSess) { tapi->ReleaseSession(newSess); newSess = nullptr; }
        }
      }
    }

    // 2. Fallback to bundled DirectML GPU
    if (!newSess && impl_->runtime.onnxDirectMlAvailable && impl_->ortApi && impl_->dmlApi) {
      const OrtApi* api = impl_->ortApi;
      if (!impl_->ortEnv) {
        OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "LumaUpscaler", &impl_->ortEnv);
        if (st) api->ReleaseStatus(st);
      }
      if (impl_->ortEnv && !impl_->cpuMemInfo) {
        OrtStatus* sm = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &impl_->cpuMemInfo);
        if (sm) api->ReleaseStatus(sm);
      }
      if (impl_->ortEnv) {
        OrtSessionOptions* opts = nullptr;
        OrtStatus* st = api->CreateSessionOptions(&opts);
        if (!st) st = api->DisableMemPattern(opts);
        if (!st) st = api->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
        if (!st) st = impl_->dmlApi->SessionOptionsAppendExecutionProvider_DML(opts, 0);
        if (!st) st = api->CreateSession(impl_->ortEnv, modelPath.c_str(), opts, &newSess);
        if (opts) api->ReleaseSessionOptions(opts);
        if (!st && newSess) {
          chosenApi = api;
          chosenMem = impl_->cpuMemInfo;
        } else {
          if (st) api->ReleaseStatus(st);
          if (newSess) { api->ReleaseSession(newSess); newSess = nullptr; }
        }
      }
    }

    std::string inNameStr, outNameStr;
    ONNXTensorElementDataType inType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    if (newSess && chosenApi && chosenMem) {
      OrtAllocator* allocator = nullptr;
      chosenApi->GetAllocatorWithDefaultOptions(&allocator);
      char* inName = nullptr;
      char* outName = nullptr;
      if (allocator) {
        if (OrtStatus* s1 = chosenApi->SessionGetInputName(newSess, 0, allocator, &inName)) chosenApi->ReleaseStatus(s1);
        else if (inName) { inNameStr = inName; chosenApi->AllocatorFree(allocator, inName); }
        if (OrtStatus* s2 = chosenApi->SessionGetOutputName(newSess, 0, allocator, &outName)) chosenApi->ReleaseStatus(s2);
        else if (outName) { outNameStr = outName; chosenApi->AllocatorFree(allocator, outName); }
      }
      OrtTypeInfo* inTypeInfo = nullptr;
      if (OrtStatus* s3 = chosenApi->SessionGetInputTypeInfo(newSess, 0, &inTypeInfo)) chosenApi->ReleaseStatus(s3);
      else if (inTypeInfo) {
        const OrtTensorTypeAndShapeInfo* ti = nullptr;
        if (OrtStatus* s4 = chosenApi->CastTypeInfoToTensorInfo(inTypeInfo, &ti)) chosenApi->ReleaseStatus(s4);
        else if (ti) chosenApi->GetTensorElementType(ti, &inType);
        chosenApi->ReleaseTypeInfo(inTypeInfo);
      }

      // Warmup pass off-thread
      if (!inNameStr.empty() && !outNameStr.empty()) {
        const int64_t wShape[4] = {1, 3, 180, 320};
        const size_t cnt = 1ULL * 3 * 180 * 320;
        OrtValue* wIn = nullptr;
        std::vector<uint16_t> wFp16;
        std::vector<float> wFp32;
        if (inType == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
          wFp16.assign(cnt, 0x3800);
          OrtStatus* sw = chosenApi->CreateTensorWithDataAsOrtValue(
              chosenMem, wFp16.data(), wFp16.size() * sizeof(uint16_t),
              wShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16, &wIn);
          if (sw) chosenApi->ReleaseStatus(sw);
        } else {
          wFp32.assign(cnt, 0.5f);
          OrtStatus* sw = chosenApi->CreateTensorWithDataAsOrtValue(
              chosenMem, wFp32.data(), wFp32.size() * sizeof(float),
              wShape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT, &wIn);
          if (sw) chosenApi->ReleaseStatus(sw);
        }
        if (wIn) {
          const char* ins[] = {inNameStr.c_str()};
          const char* outs[] = {outNameStr.c_str()};
          OrtValue* wOut = nullptr;
          OrtStatus* sr = chosenApi->Run(newSess, nullptr, ins, &wIn, 1, outs, 1, &wOut);
          if (sr) chosenApi->ReleaseStatus(sr);
          if (wOut) chosenApi->ReleaseValue(wOut);
          chosenApi->ReleaseValue(wIn);
        }
      }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (impl_->refinerLoadGen.load() != myGen || !newSess || !chosenApi) {
      if (newSess && chosenApi) chosenApi->ReleaseSession(newSess);
      return;
    }
    std::lock_guard<std::mutex> ilock(impl_->inferMutex);
    impl_->refinerSession = newSess;
    impl_->refinerApi = chosenApi;
    impl_->refinerMemInfo = chosenMem;
    impl_->refinerInputName = inNameStr;
    impl_->refinerOutputName = outNameStr;
    impl_->refinerInputType = inType;
    impl_->loadedRefinerPath = refinerPathUtf8;
  });
}

void UpscalerStage::setEngineMode(
    const std::string& engine,
    float blendStrength,
    int maxInputHeight,
    float creativity,
    float dynamicClarity,
    float sharpen) {
  std::lock_guard<std::mutex> lock(mutex_);
  impl_->telemetry.engine = engine;
  impl_->blendStrength.store(std::clamp(blendStrength, 0.0f, 1.0f), std::memory_order_relaxed);
  impl_->creativity.store(std::clamp(creativity, 0.0f, 1.0f), std::memory_order_relaxed);
  impl_->dynamicClarity.store(std::clamp(dynamicClarity, 0.0f, 1.0f), std::memory_order_relaxed);
  impl_->sharpen.store(std::clamp(sharpen, 0.0f, 1.0f), std::memory_order_relaxed);
  impl_->maxInputHeight.store(maxInputHeight, std::memory_order_relaxed);

  if (engine == "libplacebo") {
    impl_->unloadSession();
    impl_->telemetry.backend = "libplacebo";
    impl_->telemetry.modelName.clear();
    impl_->telemetry.scaleFactor = 1;
    impl_->telemetry.status = "ready";
    impl_->telemetry.statusDetail.clear();
  } else if (engine == "libplacebo-neural") {
    impl_->unloadSession();
    impl_->telemetry.backend = "libplacebo Neural GLSL";
    impl_->telemetry.modelName = "Luma Neural Detail Shader";
    impl_->telemetry.scaleFactor = 2;
    impl_->telemetry.precision = "FP16";
    impl_->telemetry.status = "ready";
    impl_->telemetry.statusDetail.clear();
  } else if (engine == "rtx-vsr") {
    impl_->unloadSession();
    impl_->telemetry.backend = "RTX VSR (D3D11VPP)";
    impl_->telemetry.modelName = "NVIDIA RTX Super Resolution";
    impl_->telemetry.scaleFactor = 2;
    impl_->telemetry.status = impl_->runtime.rtxVsrAvailable ? "ready" : "missing-runtime";
    impl_->telemetry.statusDetail = impl_->runtime.rtxVsrAvailable ? "" : "Requires an NVIDIA RTX GPU.";
  } else {
    if (impl_->loadedModelPath.empty()) {
      impl_->telemetry.status = "idle";
    }
  }
  impl_->refreshVram();
}

UpscalerTelemetry UpscalerStage::getTelemetry(
    int sourceWidth,
    int sourceHeight,
    double sourceFps,
    int maxInputHeight) {
  std::lock_guard<std::mutex> lock(mutex_);
  impl_->refreshVram();
  impl_->updateBudgetState(sourceWidth, sourceHeight, sourceFps, maxInputHeight);
  return impl_->telemetry;
}

void UpscalerStage::setVideoMargins(int osdW, int osdH, int ml, int mr, int mt, int mb) {
  impl_->osdDimW.store(osdW, std::memory_order_relaxed);
  impl_->osdDimH.store(osdH, std::memory_order_relaxed);
  impl_->osdMarginL.store(ml, std::memory_order_relaxed);
  impl_->osdMarginR.store(mr, std::memory_order_relaxed);
  impl_->osdMarginT.store(mt, std::memory_order_relaxed);
  impl_->osdMarginB.store(mb, std::memory_order_relaxed);
}

void UpscalerStage::armScreenshot(bool forceFresh) {
  std::lock_guard<std::mutex> clk(impl_->captureMutex);
  if (!forceFresh && g_liveAiEnabled.load(std::memory_order_relaxed) &&
      !impl_->lastAiBgra.empty() && impl_->lastAiW > 0 && impl_->lastAiH > 0) {
    impl_->capturedBgra = impl_->lastAiBgra;
    impl_->capturedW = impl_->lastAiW;
    impl_->capturedH = impl_->lastAiH;
    impl_->captureDone = true;
    g_captureRequested.store(false, std::memory_order_release);
    return;
  }
  impl_->captureDone = false;
  impl_->capturedBgra.clear();
  impl_->capturedW = 0;
  impl_->capturedH = 0;
  g_captureRequested.store(true, std::memory_order_release);
}

bool UpscalerStage::pollScreenshot(std::vector<uint8_t>& outBgra, int& outW, int& outH) {
  std::lock_guard<std::mutex> clk(impl_->captureMutex);
  if (!impl_->captureDone || impl_->capturedBgra.empty()) return false;
  outBgra = std::move(impl_->capturedBgra);
  outW = impl_->capturedW;
  outH = impl_->capturedH;
  impl_->captureDone = false;
  return true;
}

void UpscalerStage::shutdown() {
  std::lock_guard<std::mutex> lock(mutex_);
  impl_->loadGen.fetch_add(1);
  impl_->isLoadingModel.store(false);
  g_liveAiEnabled.store(false);
  if (impl_->loaderThread.joinable()) impl_->loaderThread.detach();
  if (impl_->refinerLoaderThread.joinable()) impl_->refinerLoaderThread.detach();
  impl_->unloadRefiner();

  // Restore DXGI SwapChain vtables if hooked
  if (g_hookInstalled.load()) {
    if (g_swapChainVtbl) {
      DWORD oldProt = 0;
      if (VirtualProtect(&g_swapChainVtbl[8], sizeof(void*) * 16, PAGE_EXECUTE_READWRITE, &oldProt)) {
        if (g_origPresent) g_swapChainVtbl[8] = reinterpret_cast<void*>(g_origPresent);
        if (g_origPresent1) g_swapChainVtbl[22] = reinterpret_cast<void*>(g_origPresent1);
        VirtualProtect(&g_swapChainVtbl[8], sizeof(void*) * 16, oldProt, &oldProt);
      }
      g_swapChainVtbl = nullptr;
    }
    if (g_swapChainCompVtbl) {
      DWORD oldProt = 0;
      if (VirtualProtect(&g_swapChainCompVtbl[8], sizeof(void*) * 16, PAGE_EXECUTE_READWRITE, &oldProt)) {
        if (g_origCompPresent) g_swapChainCompVtbl[8] = reinterpret_cast<void*>(g_origCompPresent);
        if (g_origCompPresent1) g_swapChainCompVtbl[22] = reinterpret_cast<void*>(g_origCompPresent1);
        VirtualProtect(&g_swapChainCompVtbl[8], sizeof(void*) * 16, oldProt, &oldProt);
      }
      g_swapChainCompVtbl = nullptr;
    }
    g_hookInstalled.store(false);
  }

  impl_->unloadSession();
  {
    std::lock_guard<std::mutex> ilock(impl_->inferMutex);
    impl_->liveRes.reset();
  }
  if (impl_->cpuMemInfo && impl_->ortApi) {
    impl_->ortApi->ReleaseMemoryInfo(impl_->cpuMemInfo);
    impl_->cpuMemInfo = nullptr;
  }
  if (impl_->ortEnv && impl_->ortApi) {
    impl_->ortApi->ReleaseEnv(impl_->ortEnv);
    impl_->ortEnv = nullptr;
  }
  impl_->dxgiAdapter.Reset();
  if (impl_->ortDll) { FreeLibrary(impl_->ortDll); impl_->ortDll = nullptr; }
  if (impl_->dmlDll) { FreeLibrary(impl_->dmlDll); impl_->dmlDll = nullptr; }
  if (impl_->nvinferDll) { FreeLibrary(impl_->nvinferDll); impl_->nvinferDll = nullptr; }
  if (impl_->cudartDll) { FreeLibrary(impl_->cudartDll); impl_->cudartDll = nullptr; }
}
