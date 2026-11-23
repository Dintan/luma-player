#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <delayimp.h>
#include <node_api.h>
#include <mpv/client.h>
#include "upscaler_stage.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Standard Windows Electron N-API delay-load hook:
// node_api.def imports from NODE.EXE, which doesn't exist when running inside
// Electron (electron.exe / Luma Player.exe). Redirect NODE.EXE imports to the
// current host executable via GetModuleHandle(NULL) so this addon loads cleanly
// in Node.js, Electron dev, and packaged Luma Player.exe alike.
static FARPROC WINAPI luma_delay_load_hook(unsigned int event, DelayLoadInfo* info) {
  if (event != dliNotePreLoadLibrary) return nullptr;
  if (_stricmp(info->szDll, "node.exe") != 0) return nullptr;
  return reinterpret_cast<FARPROC>(GetModuleHandle(NULL));
}
decltype(__pfnDliNotifyHook2) __pfnDliNotifyHook2 = luma_delay_load_hook;

// Dynamically loaded libmpv-2.dll function pointers (zero mpv.exe)
using fn_mpv_create = mpv_handle* (*)();
using fn_mpv_initialize = int (*)(mpv_handle*);
using fn_mpv_terminate_destroy = void (*)(mpv_handle*);
using fn_mpv_set_option = int (*)(mpv_handle*, const char*, mpv_format, void*);
using fn_mpv_set_option_string = int (*)(mpv_handle*, const char*, const char*);
using fn_mpv_command = int (*)(mpv_handle*, const char**);
using fn_mpv_set_property_string = int (*)(mpv_handle*, const char*, const char*);
using fn_mpv_get_property_string = char* (*)(mpv_handle*, const char*);
using fn_mpv_observe_property = int (*)(mpv_handle*, uint64_t, const char*, mpv_format);
using fn_mpv_wait_event = mpv_event* (*)(mpv_handle*, double);
using fn_mpv_free = void (*)(void*);
using fn_mpv_wakeup = void (*)(mpv_handle*);
using fn_mpv_error_string = const char* (*)(int);

struct MpvApi {
  HMODULE dll = nullptr;
  fn_mpv_create create = nullptr;
  fn_mpv_initialize initialize = nullptr;
  fn_mpv_terminate_destroy terminate_destroy = nullptr;
  fn_mpv_set_option set_option = nullptr;
  fn_mpv_set_option_string set_option_string = nullptr;
  fn_mpv_command command = nullptr;
  fn_mpv_set_property_string set_property_string = nullptr;
  fn_mpv_get_property_string get_property_string = nullptr;
  fn_mpv_observe_property observe_property = nullptr;
  fn_mpv_wait_event wait_event = nullptr;
  fn_mpv_free free = nullptr;
  fn_mpv_wakeup wakeup = nullptr;
  fn_mpv_error_string error_string = nullptr;

  bool load(const std::wstring& path) {
    if (dll) return true;
    // Ensure dependent DLLs next to libmpv-2.dll can also be resolved
    std::wstring dir = path;
    size_t slash = dir.find_last_of(L"\\/");
    if (slash != std::wstring::npos) {
      dir = dir.substr(0, slash);
      SetDllDirectoryW(dir.c_str());
    }
    dll = LoadLibraryW(path.c_str());
    if (!dll) return false;

    create = reinterpret_cast<fn_mpv_create>(GetProcAddress(dll, "mpv_create"));
    initialize = reinterpret_cast<fn_mpv_initialize>(GetProcAddress(dll, "mpv_initialize"));
    terminate_destroy = reinterpret_cast<fn_mpv_terminate_destroy>(GetProcAddress(dll, "mpv_terminate_destroy"));
    set_option = reinterpret_cast<fn_mpv_set_option>(GetProcAddress(dll, "mpv_set_option"));
    set_option_string = reinterpret_cast<fn_mpv_set_option_string>(GetProcAddress(dll, "mpv_set_option_string"));
    command = reinterpret_cast<fn_mpv_command>(GetProcAddress(dll, "mpv_command"));
    set_property_string = reinterpret_cast<fn_mpv_set_property_string>(GetProcAddress(dll, "mpv_set_property_string"));
    get_property_string = reinterpret_cast<fn_mpv_get_property_string>(GetProcAddress(dll, "mpv_get_property_string"));
    observe_property = reinterpret_cast<fn_mpv_observe_property>(GetProcAddress(dll, "mpv_observe_property"));
    wait_event = reinterpret_cast<fn_mpv_wait_event>(GetProcAddress(dll, "mpv_wait_event"));
    free = reinterpret_cast<fn_mpv_free>(GetProcAddress(dll, "mpv_free"));
    wakeup = reinterpret_cast<fn_mpv_wakeup>(GetProcAddress(dll, "mpv_wakeup"));
    error_string = reinterpret_cast<fn_mpv_error_string>(GetProcAddress(dll, "mpv_error_string"));

    return create && initialize && terminate_destroy && set_option && set_option_string &&
           command && set_property_string && get_property_string && observe_property &&
           wait_event && free && wakeup;
  }
};

struct NativeEventPayload {
  std::string type;   // "prop" | "file-loaded" | "eof"
  std::string name;
  std::string value;
  bool hasValue = false;
};

static MpvApi g_mpv;
static UpscalerStage g_upscaler;
static mpv_handle* g_ctx = nullptr;
static HWND g_parentHwnd = nullptr;
static HWND g_videoHwnd = nullptr;
static std::mutex g_ctxMutex;
static std::atomic<bool> g_running{false};
static std::thread g_eventThread;
static napi_threadsafe_function g_tsfn = nullptr;
static bool g_wndClassRegistered = false;

static LRESULT CALLBACK VideoHostWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
  if (msg == WM_ERASEBKGND) {
    HDC hdc = reinterpret_cast<HDC>(wp);
    RECT rc;
    GetClientRect(hwnd, &rc);
    FillRect(hdc, &rc, reinterpret_cast<HBRUSH>(GetStockObject(BLACK_BRUSH)));
    return 1;
  }
  return DefWindowProcW(hwnd, msg, wp, lp);
}

static std::wstring utf8ToWide(const std::string& s) {
  if (s.empty()) return L"";
  int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), nullptr, 0);
  std::wstring out(len, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.c_str(), static_cast<int>(s.size()), &out[0], len);
  return out;
}

static std::string getNapiString(napi_env env, napi_value val) {
  size_t len = 0;
  napi_get_value_string_utf8(env, val, nullptr, 0, &len);
  std::string out(len, '\0');
  napi_get_value_string_utf8(env, val, &out[0], len + 1, &len);
  return out;
}

static void callJsCallback(napi_env env, napi_value jsCb, void*, void* data) {
  auto* payload = static_cast<NativeEventPayload*>(data);
  if (!env || !jsCb) {
    delete payload;
    return;
  }

  napi_value obj;
  napi_create_object(env, &obj);

  napi_value vType;
  napi_create_string_utf8(env, payload->type.c_str(), payload->type.size(), &vType);
  napi_set_named_property(env, obj, "type", vType);

  if (!payload->name.empty()) {
    napi_value vName;
    napi_create_string_utf8(env, payload->name.c_str(), payload->name.size(), &vName);
    napi_set_named_property(env, obj, "name", vName);
  }

  if (payload->hasValue) {
    napi_value vVal;
    napi_create_string_utf8(env, payload->value.c_str(), payload->value.size(), &vVal);
    napi_set_named_property(env, obj, "value", vVal);
  }

  napi_value undef;
  napi_get_undefined(env, &undef);
  napi_call_function(env, undef, jsCb, 1, &obj, nullptr);
  delete payload;
}

static void eventLoop() {
  int curOsdW = 0, curOsdH = 0, curMl = 0, curMr = 0, curMt = 0, curMb = 0;
  while (g_running.load()) {
    mpv_handle* ctx = nullptr;
    {
      std::lock_guard<std::mutex> lock(g_ctxMutex);
      ctx = g_ctx;
    }
    if (!ctx) break;

    mpv_event* ev = g_mpv.wait_event(ctx, 0.25);
    if (!ev || ev->event_id == MPV_EVENT_NONE) continue;

    if (ev->event_id == MPV_EVENT_SHUTDOWN) {
      break;
    }

    if (!g_tsfn) continue;

    if (ev->event_id == MPV_EVENT_PROPERTY_CHANGE) {
      auto* prop = static_cast<mpv_event_property*>(ev->data);
      if (!prop || !prop->name) continue;

      // Notify UpscalerStage whenever libmpv advances to a new decoded video frame
      if (std::strcmp(prop->name, "estimated-frame-number") == 0) {
        g_upscaler.notifyVideoFrame();
        continue;
      }

      // Keep UpscalerStage's active video rect in exact pixel sync with libmpv's black-bar margins
      if (std::strncmp(prop->name, "osd-dimensions/", 15) == 0) {
        int v = 0;
        if (prop->format == MPV_FORMAT_STRING && prop->data) {
          const char* s = *static_cast<char**>(prop->data);
          if (s) v = std::atoi(s);
        }
        const char* sub = prop->name + 15;
        if (std::strcmp(sub, "w") == 0) curOsdW = v;
        else if (std::strcmp(sub, "h") == 0) curOsdH = v;
        else if (std::strcmp(sub, "ml") == 0) curMl = v;
        else if (std::strcmp(sub, "mr") == 0) curMr = v;
        else if (std::strcmp(sub, "mt") == 0) curMt = v;
        else if (std::strcmp(sub, "mb") == 0) curMb = v;
        g_upscaler.setVideoMargins(curOsdW, curOsdH, curMl, curMr, curMt, curMb);
        continue;
      }

      auto* p = new NativeEventPayload();
      p->type = "prop";
      p->name = prop->name;
      if (prop->format == MPV_FORMAT_STRING && prop->data) {
        const char* str = *static_cast<char**>(prop->data);
        if (str) {
          p->value = str;
          p->hasValue = true;
        }
      } else {
        // For array/complex properties (track-list, chapter-list), query JSON string representation
        char* raw = g_mpv.get_property_string(ctx, prop->name);
        if (raw) {
          p->value = raw;
          p->hasValue = true;
          g_mpv.free(raw);
        }
      }
      if (napi_call_threadsafe_function(g_tsfn, p, napi_tsfn_nonblocking) != napi_ok) {
        delete p;
      }
    } else if (ev->event_id == MPV_EVENT_FILE_LOADED) {
      g_upscaler.notifyVideoFrame();
      auto* p = new NativeEventPayload();
      p->type = "file-loaded";
      if (napi_call_threadsafe_function(g_tsfn, p, napi_tsfn_nonblocking) != napi_ok) {
        delete p;
      }
    } else if (ev->event_id == MPV_EVENT_PLAYBACK_RESTART || ev->event_id == MPV_EVENT_SEEK) {
      g_upscaler.notifyVideoFrame();
    } else if (ev->event_id == MPV_EVENT_END_FILE) {
      auto* ef = static_cast<mpv_event_end_file*>(ev->data);
      auto* p = new NativeEventPayload();
      p->type = "eof";
      p->hasValue = true;
      p->value = (ef && ef->reason == MPV_END_FILE_REASON_EOF) ? "eof" : "stop";
      if (napi_call_threadsafe_function(g_tsfn, p, napi_tsfn_nonblocking) != napi_ok) {
        delete p;
      }
    }
  }
}

static void cleanupNative() {
  g_running.store(false);
  {
    std::lock_guard<std::mutex> lock(g_ctxMutex);
    if (g_ctx && g_mpv.wakeup) {
      g_mpv.wakeup(g_ctx);
    }
  }
  if (g_eventThread.joinable()) {
    g_eventThread.join();
  }
  {
    std::lock_guard<std::mutex> lock(g_ctxMutex);
    if (g_ctx && g_mpv.terminate_destroy) {
      g_mpv.terminate_destroy(g_ctx);
      g_ctx = nullptr;
    }
  }
  if (g_tsfn) {
    napi_release_threadsafe_function(g_tsfn, napi_tsfn_release);
    g_tsfn = nullptr;
  }
  if (g_videoHwnd) {
    DestroyWindow(g_videoHwnd);
    g_videoHwnd = nullptr;
  }
}

// init(dllPath: string, parentHwndBuffer: Buffer, onEvent: (ev) => void): boolean
static napi_value Init(napi_env env, napi_callback_info info) {
  size_t argc = 3;
  napi_value args[3];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  if (argc < 3) {
    napi_throw_error(env, nullptr, "Expected (dllPath, parentHwndBuffer, onEvent)");
    return nullptr;
  }

  cleanupNative();

  std::string dllPathUtf8 = getNapiString(env, args[0]);
  if (!g_mpv.load(utf8ToWide(dllPathUtf8))) {
    napi_throw_error(env, nullptr, "Failed to load libmpv-2.dll");
    return nullptr;
  }

  void* bufData = nullptr;
  size_t bufLen = 0;
  napi_get_buffer_info(env, args[1], &bufData, &bufLen);
  if (!bufData || bufLen < 4) {
    napi_throw_error(env, nullptr, "Invalid parent HWND buffer");
    return nullptr;
  }

  if (bufLen >= 8) {
    g_parentHwnd = reinterpret_cast<HWND>(*static_cast<int64_t*>(bufData));
  } else {
    g_parentHwnd = reinterpret_cast<HWND>(static_cast<intptr_t>(*static_cast<int32_t*>(bufData)));
  }

  if (!g_wndClassRegistered) {
    WNDCLASSEXW wc = {};
    wc.cbSize = sizeof(WNDCLASSEXW);
    wc.lpfnWndProc = VideoHostWndProc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.hbrBackground = reinterpret_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    wc.lpszClassName = L"LumaNativeVideoHost";
    RegisterClassExW(&wc);
    g_wndClassRegistered = true;
  }

  RECT rc = {0, 0, 1280, 720};
  GetClientRect(g_parentHwnd, &rc);
  g_videoHwnd = CreateWindowExW(
      0,
      L"LumaNativeVideoHost",
      L"",
      WS_CHILD | WS_CLIPSIBLINGS | WS_CLIPCHILDREN,
      0, 0, rc.right - rc.left, rc.bottom - rc.top,
      g_parentHwnd,
      nullptr,
      GetModuleHandleW(nullptr),
      nullptr);

  if (!g_videoHwnd) {
    napi_throw_error(env, nullptr, "Failed to create native child video HWND");
    return nullptr;
  }

  // Install DXGI SwapChain Present/Present1 hook scoped strictly to g_videoHwnd
  // so local ONNX DirectML models can upscale live frames in-place.
  g_upscaler.installSwapChainHook(g_videoHwnd);

  napi_value cbName;
  napi_create_string_utf8(env, "LumaMpvEvent", NAPI_AUTO_LENGTH, &cbName);
  napi_create_threadsafe_function(env, args[2], nullptr, cbName, 0, 1, nullptr, nullptr, nullptr, callJsCallback, &g_tsfn);

  g_ctx = g_mpv.create();
  if (!g_ctx) {
    cleanupNative();
    napi_throw_error(env, nullptr, "mpv_create failed");
    return nullptr;
  }

  // Configure true 10-bit -> 16-bit float libplacebo + D3D11VA + WASAPI pipeline
  g_mpv.set_option_string(g_ctx, "idle", "yes");
  g_mpv.set_option_string(g_ctx, "keep-open", "yes");
  g_mpv.set_option_string(g_ctx, "reset-on-next-file", "pause");
  g_mpv.set_option_string(g_ctx, "osc", "no");
  g_mpv.set_option_string(g_ctx, "osd-bar", "no");
  g_mpv.set_option_string(g_ctx, "osd-level", "0");
  g_mpv.set_option_string(g_ctx, "input-default-bindings", "no");
  g_mpv.set_option_string(g_ctx, "input-vo-keyboard", "no");
  g_mpv.set_option_string(g_ctx, "cursor-autohide", "no");

  g_mpv.set_option_string(g_ctx, "vo", "gpu-next");
  g_mpv.set_option_string(g_ctx, "gpu-api", "d3d11");
  g_mpv.set_option_string(g_ctx, "hwdec", "d3d11va");
  g_mpv.set_option_string(g_ctx, "d3d11-exclusive-fs", "no");
  g_mpv.set_option_string(g_ctx, "d3d11-sync-interval", "0");
  g_mpv.set_option_string(g_ctx, "video-sync", "audio");
  g_mpv.set_option_string(g_ctx, "initial-audio-sync", "yes");
  g_mpv.set_option_string(g_ctx, "hr-seek", "yes");
  g_mpv.set_option_string(g_ctx, "ao", "wasapi");

  // libplacebo HDR-to-SDR defaults (16-bit float linear light + dynamic peak + DoVi/HDR10+)
  g_mpv.set_option_string(g_ctx, "tone-mapping", "bt.2446a");
  g_mpv.set_option_string(g_ctx, "hdr-compute-peak", "yes");
  g_mpv.set_option_string(g_ctx, "target-peak", "230");
  g_mpv.set_option_string(g_ctx, "hdr-contrast-recovery", "0.20");
  g_mpv.set_option_string(g_ctx, "gamut-mapping-mode", "perceptual");
  g_mpv.set_option_string(g_ctx, "target-colorspace-hint", "no");

  // Native PGS / ASS / SRT subtitles & audio preferences
  g_mpv.set_option_string(g_ctx, "sub-auto", "fuzzy");
  g_mpv.set_option_string(g_ctx, "sub-font", "Segoe UI Semibold");
  g_mpv.set_option_string(g_ctx, "sub-font-size", "44");
  g_mpv.set_option_string(g_ctx, "sub-border-size", "2.5");
  g_mpv.set_option_string(g_ctx, "sub-shadow-offset", "1.5");
  g_mpv.set_option_string(g_ctx, "slang", "eng,en");
  g_mpv.set_option_string(g_ctx, "alang", "eng,en,jpn,ja");
  g_mpv.set_option_string(g_ctx, "audio-channels", "auto-safe");
  g_mpv.set_option_string(g_ctx, "volume-max", "150");

  int64_t widVal = reinterpret_cast<int64_t>(g_videoHwnd);
  g_mpv.set_option(g_ctx, "wid", MPV_FORMAT_INT64, &widVal);

  if (g_mpv.initialize(g_ctx) < 0) {
    cleanupNative();
    napi_throw_error(env, nullptr, "mpv_initialize failed");
    return nullptr;
  }

  const char* observed[] = {
    "pause", "time-pos", "duration", "volume", "mute", "speed",
    "sub-delay", "sub-scale", "sub-text", "track-list", "chapter-list",
    "eof-reached", "paused-for-cache", "video-codec", "audio-codec-name",
    "hwdec-current", "current-vo", "video-params/w", "video-params/h",
    "video-params/pixelformat", "video-params/primaries", "video-params/gamma",
    "video-params/colormatrix", "video-params/sig-peak",
    "video-out-params/w", "video-out-params/h", "video-out-params/primaries",
    "video-out-params/gamma", "video-out-params/sig-peak",
    "osd-dimensions/w", "osd-dimensions/h",
    "osd-dimensions/ml", "osd-dimensions/mr", "osd-dimensions/mt", "osd-dimensions/mb",
    "estimated-frame-number",
    "estimated-vf-fps",
    "frame-drop-count", "audio-params/channel-count", "aid", "sid"
  };

  for (size_t i = 0; i < sizeof(observed) / sizeof(observed[0]); i++) {
    // Use MPV_FORMAT_NONE for complex lists, MPV_FORMAT_STRING for scalar properties
    mpv_format fmt = (std::strcmp(observed[i], "track-list") == 0 || std::strcmp(observed[i], "chapter-list") == 0)
                         ? MPV_FORMAT_NONE
                         : MPV_FORMAT_STRING;
    g_mpv.observe_property(g_ctx, i + 1, observed[i], fmt);
  }

  g_running.store(true);
  g_eventThread = std::thread(eventLoop);

  napi_value ok;
  napi_get_boolean(env, true, &ok);
  return ok;
}

static napi_value SetBounds(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value args[4];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  if (g_videoHwnd && g_parentHwnd) {
    // Always use physical client pixels from Win32 GetClientRect (avoids HiDPI DIP mismatch)
    // and keep g_videoHwnd at HWND_TOP above Chromium's Intermediate D3D Window.
    RECT rc = {0, 0, 1280, 720};
    GetClientRect(g_parentHwnd, &rc);
    int w = rc.right - rc.left;
    int h = rc.bottom - rc.top;
    if (w > 0 && h > 0) {
      SetWindowPos(
          g_videoHwnd,
          HWND_TOP,
          0, 0, w, h,
          SWP_NOACTIVATE | SWP_NOCOPYBITS);
    }
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value SetVisible(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  if (argc >= 1 && g_videoHwnd) {
    bool vis = false;
    napi_get_value_bool(env, args[0], &vis);
    if (vis && g_parentHwnd) {
      RECT rc = {0, 0, 1280, 720};
      GetClientRect(g_parentHwnd, &rc);
      int w = rc.right - rc.left;
      int h = rc.bottom - rc.top;
      SetWindowPos(
          g_videoHwnd,
          HWND_TOP,
          0, 0, w, h,
          SWP_NOACTIVATE | SWP_SHOWWINDOW);
      UpdateWindow(g_videoHwnd);
    } else {
      ShowWindow(g_videoHwnd, SW_HIDE);
    }
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value Command(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  if (argc >= 1) {
    uint32_t len = 0;
    napi_get_array_length(env, args[0], &len);
    std::vector<std::string> strs;
    strs.reserve(len);
    for (uint32_t i = 0; i < len; i++) {
      napi_value item;
      napi_get_element(env, args[0], i, &item);
      napi_value strVal;
      napi_coerce_to_string(env, item, &strVal);
      strs.push_back(getNapiString(env, strVal));
    }
    std::vector<const char*> cstrs;
    cstrs.reserve(len + 1);
    for (const auto& s : strs) cstrs.push_back(s.c_str());
    cstrs.push_back(nullptr);

    std::lock_guard<std::mutex> lock(g_ctxMutex);
    if (g_ctx) {
      g_mpv.command(g_ctx, cstrs.data());
      g_upscaler.notifyVideoFrame();
    }
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value SetProperty(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value args[2];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  if (argc >= 2) {
    std::string name = getNapiString(env, args[0]);
    napi_value strVal;
    napi_coerce_to_string(env, args[1], &strVal);
    std::string val = getNapiString(env, strVal);
    std::lock_guard<std::mutex> lock(g_ctxMutex);
    if (g_ctx) {
      g_mpv.set_property_string(g_ctx, name.c_str(), val.c_str());
      g_upscaler.notifyVideoFrame();
    }
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value GetProperty(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  napi_value res;
  napi_get_null(env, &res);
  if (argc >= 1) {
    std::string name = getNapiString(env, args[0]);
    std::lock_guard<std::mutex> lock(g_ctxMutex);
    if (g_ctx) {
      char* raw = g_mpv.get_property_string(g_ctx, name.c_str());
      if (raw) {
        napi_create_string_utf8(env, raw, NAPI_AUTO_LENGTH, &res);
        g_mpv.free(raw);
      }
    }
  }
  return res;
}

static napi_value BeginWindowDrag(napi_env env, napi_callback_info) {
  if (g_parentHwnd) {
    ReleaseCapture();
    PostMessageW(g_parentHwnd, WM_NCLBUTTONDOWN, HTCAPTION, 0);
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value SyncOverlay(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  if (argc >= 1 && g_parentHwnd) {
    void* bufData = nullptr;
    size_t bufLen = 0;
    napi_get_buffer_info(env, args[0], &bufData, &bufLen);
    if (bufData && bufLen >= 4) {
      HWND overlayHwnd = (bufLen >= 8)
          ? reinterpret_cast<HWND>(*static_cast<int64_t*>(bufData))
          : reinterpret_cast<HWND>(static_cast<intptr_t>(*static_cast<int32_t*>(bufData)));
      if (overlayHwnd) {
        RECT rc = {0, 0, 0, 0};
        GetClientRect(g_parentHwnd, &rc);
        POINT pt = {0, 0};
        ClientToScreen(g_parentHwnd, &pt);
        int w = rc.right - rc.left;
        int h = rc.bottom - rc.top;
        if (w > 0 && h > 0) {
          SetWindowPos(overlayHwnd, nullptr, pt.x, pt.y, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
        }
      }
    }
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value buildTelemetryJsObj(napi_env env, const UpscalerTelemetry& t) {
  napi_value obj;
  napi_create_object(env, &obj);
  auto setStr = [&](const char* k, const std::string& v) {
    napi_value val;
    napi_create_string_utf8(env, v.c_str(), v.size(), &val);
    napi_set_named_property(env, obj, k, val);
  };
  auto setNum = [&](const char* k, double v) {
    napi_value val;
    napi_create_double(env, v, &val);
    napi_set_named_property(env, obj, k, val);
  };
  auto setBool = [&](const char* k, bool v) {
    napi_value val;
    napi_get_boolean(env, v, &val);
    napi_set_named_property(env, obj, k, val);
  };

  setStr("engine", t.engine);
  setStr("backend", t.backend);
  setStr("modelName", t.modelName);
  setNum("scaleFactor", static_cast<double>(t.scaleFactor));
  setStr("precision", t.precision);
  setNum("inferMs", t.inferMs);
  setNum("frameBudgetMs", t.frameBudgetMs);
  setBool("exceedsBudget", t.exceedsBudget);
  setBool("exceedsMaxShape", t.exceedsMaxShape);
  setNum("framesProcessed", static_cast<double>(t.framesProcessed));
  setNum("activeInputW", static_cast<double>(t.activeInputW));
  setNum("activeInputH", static_cast<double>(t.activeInputH));
  setNum("vramUsedMb", static_cast<double>(t.vramUsedMb));
  setNum("vramTotalMb", static_cast<double>(t.vramTotalMb));
  setStr("status", t.status);
  setStr("statusDetail", t.statusDetail);
  return obj;
}

static napi_value UpscalerProbe(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value args[2];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  std::wstring ortDir = (argc >= 1) ? utf8ToWide(getNapiString(env, args[0])) : L"";
  std::wstring trtDir = (argc >= 2) ? utf8ToWide(getNapiString(env, args[1])) : L"";

  UpscalerRuntimeInfo rt = g_upscaler.probeRuntime(ortDir, trtDir);
  napi_value obj;
  napi_create_object(env, &obj);

  napi_value v;
  napi_get_boolean(env, rt.onnxDirectMlAvailable, &v);
  napi_set_named_property(env, obj, "onnxDirectMlAvailable", v);
  napi_get_boolean(env, rt.tensorRtAvailable, &v);
  napi_set_named_property(env, obj, "tensorRtAvailable", v);
  napi_get_boolean(env, rt.trtexecAvailable, &v);
  napi_set_named_property(env, obj, "trtexecAvailable", v);
  napi_create_string_utf8(env, rt.trtexecPath.c_str(), rt.trtexecPath.size(), &v);
  napi_set_named_property(env, obj, "trtexecPath", v);
  napi_get_boolean(env, rt.rtxVsrAvailable, &v);
  napi_set_named_property(env, obj, "rtxVsrAvailable", v);
  napi_get_boolean(env, rt.hdrDisplayDetected, &v);
  napi_set_named_property(env, obj, "hdrDisplayDetected", v);
  napi_create_double(env, rt.hdrDisplayMaxNits, &v);
  napi_set_named_property(env, obj, "hdrDisplayMaxNits", v);
  napi_create_string_utf8(env, rt.gpuName.c_str(), rt.gpuName.size(), &v);
  napi_set_named_property(env, obj, "gpuName", v);
  napi_create_string_utf8(env, rt.driverVersion.c_str(), rt.driverVersion.size(), &v);
  napi_set_named_property(env, obj, "driverVersion", v);
  napi_create_double(env, static_cast<double>(rt.vramTotalMb), &v);
  napi_set_named_property(env, obj, "vramTotalMb", v);
  napi_create_double(env, static_cast<double>(rt.vramUsedMb), &v);
  napi_set_named_property(env, obj, "vramUsedMb", v);
  return obj;
}

static napi_value UpscalerSetEngine(napi_env env, napi_callback_info info) {
  size_t argc = 6;
  napi_value args[6];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  if (argc >= 1) {
    std::string engine = getNapiString(env, args[0]);
    double blend = 1.0, creativity = 0.0, dynamicClarity = 0.0, sharpen = 0.0;
    int32_t maxInputH = 270;
    if (argc >= 2) napi_get_value_double(env, args[1], &blend);
    if (argc >= 3) napi_get_value_int32(env, args[2], &maxInputH);
    if (argc >= 4) napi_get_value_double(env, args[3], &creativity);
    if (argc >= 5) napi_get_value_double(env, args[4], &dynamicClarity);
    if (argc >= 6) napi_get_value_double(env, args[5], &sharpen);
    g_upscaler.setEngineMode(
        engine,
        static_cast<float>(blend),
        maxInputH,
        static_cast<float>(creativity),
        static_cast<float>(dynamicClarity),
        static_cast<float>(sharpen));
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value UpscalerLoadModel(napi_env env, napi_callback_info info) {
  size_t argc = 6;
  napi_value args[6];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  std::string modelPath = (argc >= 1) ? getNapiString(env, args[0]) : "";
  int32_t w = 0, h = 0, maxInputH = 270;
  double fps = 23.976;
  std::string trtCacheDir;
  if (argc >= 2) napi_get_value_int32(env, args[1], &w);
  if (argc >= 3) napi_get_value_int32(env, args[2], &h);
  if (argc >= 4) napi_get_value_double(env, args[3], &fps);
  if (argc >= 5) napi_get_value_int32(env, args[4], &maxInputH);
  if (argc >= 6) trtCacheDir = getNapiString(env, args[5]);

  UpscalerTelemetry tel = g_upscaler.loadModel(modelPath, w, h, fps, maxInputH, trtCacheDir);
  return buildTelemetryJsObj(env, tel);
}

static napi_value UpscalerUnloadModel(napi_env env, napi_callback_info) {
  g_upscaler.unloadModel();
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value UpscalerLoadRefiner(napi_env env, napi_callback_info info) {
  size_t argc = 2;
  napi_value args[2];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  std::string path = (argc >= 1) ? getNapiString(env, args[0]) : "";
  std::string cacheDir = (argc >= 2) ? getNapiString(env, args[1]) : "";
  g_upscaler.loadRefinerModel(path, cacheDir);
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value UpscalerUnloadRefiner(napi_env env, napi_callback_info) {
  g_upscaler.unloadRefinerModel();
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value UpscalerGetTelemetry(napi_env env, napi_callback_info info) {
  size_t argc = 4;
  napi_value args[4];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  int32_t w = 0, h = 0, maxInputH = 270;
  double fps = 23.976;
  if (argc >= 1) napi_get_value_int32(env, args[0], &w);
  if (argc >= 2) napi_get_value_int32(env, args[1], &h);
  if (argc >= 3) napi_get_value_double(env, args[2], &fps);
  if (argc >= 4) napi_get_value_int32(env, args[3], &maxInputH);

  UpscalerTelemetry tel = g_upscaler.getTelemetry(w, h, fps, maxInputH);
  return buildTelemetryJsObj(env, tel);
}

static napi_value ArmScreenshot(napi_env env, napi_callback_info info) {
  size_t argc = 1;
  napi_value args[1];
  napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);
  bool forceFresh = false;
  if (argc >= 1) {
    napi_get_value_bool(env, args[0], &forceFresh);
  }
  g_upscaler.armScreenshot(forceFresh);
  if (g_videoHwnd) {
    InvalidateRect(g_videoHwnd, nullptr, FALSE);
  }
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value PollScreenshot(napi_env env, napi_callback_info) {
  std::vector<uint8_t> bgra;
  int w = 0, h = 0;
  if (!g_upscaler.pollScreenshot(bgra, w, h) || bgra.empty()) {
    napi_value nullVal;
    napi_get_null(env, &nullVal);
    return nullVal;
  }

  napi_value obj;
  napi_create_object(env, &obj);
  napi_value vw, vh, vbuf;
  napi_create_int32(env, w, &vw);
  napi_create_int32(env, h, &vh);
  void* dst = nullptr;
  napi_create_buffer_copy(env, bgra.size(), bgra.data(), &dst, &vbuf);
  napi_set_named_property(env, obj, "width", vw);
  napi_set_named_property(env, obj, "height", vh);
  napi_set_named_property(env, obj, "bgra", vbuf);
  return obj;
}

static napi_value Destroy(napi_env env, napi_callback_info) {
  g_upscaler.shutdown();
  cleanupNative();
  napi_value undef;
  napi_get_undefined(env, &undef);
  return undef;
}

static napi_value InitModule(napi_env env, napi_value exports) {
  napi_property_descriptor desc[] = {
    {"init", nullptr, Init, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"setBounds", nullptr, SetBounds, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"setVisible", nullptr, SetVisible, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"command", nullptr, Command, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"setProperty", nullptr, SetProperty, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"getProperty", nullptr, GetProperty, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"beginWindowDrag", nullptr, BeginWindowDrag, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"syncOverlay", nullptr, SyncOverlay, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"upscalerProbe", nullptr, UpscalerProbe, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"upscalerSetEngine", nullptr, UpscalerSetEngine, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"upscalerLoadModel", nullptr, UpscalerLoadModel, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"upscalerUnloadModel", nullptr, UpscalerUnloadModel, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"upscalerLoadRefiner", nullptr, UpscalerLoadRefiner, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"upscalerUnloadRefiner", nullptr, UpscalerUnloadRefiner, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"upscalerGetTelemetry", nullptr, UpscalerGetTelemetry, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"armScreenshot", nullptr, ArmScreenshot, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"pollScreenshot", nullptr, PollScreenshot, nullptr, nullptr, nullptr, napi_default, nullptr},
    {"destroy", nullptr, Destroy, nullptr, nullptr, nullptr, napi_default, nullptr},
  };
  napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
  return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, InitModule)
