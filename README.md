# ONNX4Delphi (`Yutani.ONNX`) — v0.1

Zero-dependency, thread-safe Win64 Delphi wrapper for **ONNX Runtime** (`onnxruntime.dll`), including **DirectML GPU acceleration** (AMD Radeon / Intel / NVIDIA) and a **Universal ONNX Model Inspector & Tester** VCL demo.
            
[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/LaMitaOne/ONNX4Delphi)    
      
<img width="1327" height="669" alt="ONNX" src="https://github.com/user-attachments/assets/4f191af6-63bd-444a-9ca7-f79fa88e30c0" />



> ⚠️ **Early Release Notice (v0.1):**  
> This is an initial v0.1 release. Depending on the specific `.onnx` model architecture, dynamic input shapes, custom operators, or execution provider quirks (especially with DirectML on certain control-flow nodes like `If`/`Loop`), some models may fail or require CPU fallback (`UseGPU = False`). Expect rough edges!

---

## ✨ Features

### Core Wrapper (`Yutani.ONNX.pas`)
- **Zero External Dependencies:** Uses only standard Delphi RTL/WinAPI units (`System.SysUtils`, `System.Classes`, `System.Math`, `Winapi.Windows`).
- **Dynamic DLL Loading (`LoadLibraryExW`):** Searches the executable directory, a local `.\onnx\` subfolder, and standard system paths. Never crashes if `onnxruntime.dll` or a model file is missing (`Available = False` + descriptive `LastError`).
- **Versioned C API Binding (`ORT_API_VERSION = 16`):** Compatible with `onnxruntime.dll` v1.16.0 through v1.20+ (including the runtime DLLs shipped with Sherpa-ONNX).
- **DirectML GPU Acceleration + Automatic CPU Fallback:** Probes `OrtSessionOptionsAppendExecutionProvider_DML` dynamically when `UseGPU = True`. If DirectML is not present in the DLL or rejects a model graph, it silently falls back to CPU execution without failing session creation.
- **Full Tensor Metadata Inspection (`InputInfos` / `OutputInfos`):** Automatically reads input/output names, element data types, and tensor shapes (including dynamic `-1` dimensions) on model load.
- **Single- & Multi-Tensor Inference:**
  - `RunFloat(...)` for straightforward single-input / single-output float models (e.g., *Depth Anything*, *Selfie Segmentation*).
  - `RunMulti(...)` for named multi-input / multi-output models supporting `Float32`, `Int64`, and `Uint8` tensors (e.g., *Silero VAD*, *MiniLM*, *YuNet*).
- **Delphi-Safe Native Execution:** Wraps every native C API call in `SetExceptionMask(exAllArithmeticExceptions)` to prevent Delphi FPU exceptions inside native math kernels, protected by `TRTLCriticalSection`.

### Universal Model Tester Demo (`OnnxUniversalDemo`)
- **Model Inspector Tree:** Load any `.onnx` file to immediately inspect all inputs, outputs, data types, and tensor dimensions, plus active backend (`GPU DirectML` vs `CPU Fallback`) and load time.
- **Tab 1 — Universal Dummy / Benchmark Runner:** Automatically allocates matching test tensors (`Float32`, `Int64`, `Uint8`) with configurable dynamic dimension (`-1`) sizes, runs a warmup pass + N timed passes (`TStopwatch`), and reports Min / Avg / Max latency, throughput (runs/s), and output values.
- **Tab 2 — Vision / Image Test:** Loads PNG/JPG/BMP images, resizes them to the model's expected `H × W` input with selectable normalization (`0..1`, `-1..1`, `0..255`) and layout (`NCHW` / `NHWC`), and renders spatial float outputs (such as depth maps or segmentation masks) directly as a normalized grayscale preview.
- **Tab 3 — Audio / Signal Chunk Test:** Feeds generated test signals or 16 kHz mono WAV files chunk-by-chunk through streaming audio models, automatically feeding matching recurrent `state` tensors back into subsequent chunks (e.g., for *Silero VAD*).

---


## 🧪 Tested Models (v0.1)

- **Depth Anything V2 Small (`depth_anything_v2_vits.onnx`)** — Working on GPU (DirectML) & CPU (`NCHW`, `0..1` normalization, renders clean 518×518 depth maps).  
https://huggingface.co/kanwei/Env_GPU/blob/main/depth_anything_v2_vits.onnx
- **Silero VAD (`silero_vad.onnx`)** — Tensor inspection & multi-input state/sample-rate handling supported (CPU recommended due to DirectML `If`-node limitations in Silero v5).  
https://huggingface.co/onnx-community/silero-vad/blob/main/onnx/model.onnx

