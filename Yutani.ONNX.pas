unit Yutani.ONNX;
(*==============================================================================*
 *  Yutani.ONNX - ONNX Runtime inference via onnxruntime.dll
 *------------------------------------------------------------------------------
 *  Version: 0.1
 *  Author : Lara Miriam Tamy Reschke / LamitaOne
 *
 *  Self-contained ONNX Runtime wrapper for the Yutani avatar project. Loads
 *  'onnxruntime.dll' dynamically (LoadLibraryExW / GetProcAddress) and binds
 *  the versioned C API table (OrtGetApiBase -> OrtApi) with a clean fallback
 *  if the DLL or the model file is missing, so the host application never
 *  crashes on machines without a model installed.
 *
 *  C API versioning:
 *  - ORT_API_VERSION selects the OrtApi table requested via
 *    OrtApiBase.GetApi(). ONNX Runtime 1.16.x defines ORT_API_VERSION 16,
 *    and newer runtimes (1.17 ... 1.20+) keep serving the version-16 table
 *    on request, so this unit works with every onnxruntime.dll from 1.16.0
 *    upward - the range shipped with sherpa-onnx. Run a runtime older than
 *    1.16 returns nil and the session simply reports Available = False.
 *  - The TOrtApi record below maps the table sequentially up to the last
 *    function this unit binds (ReleaseSessionOptions, field 101 of the
 *    version-16 layout). Field order was verified against the official
 *    onnxruntime_c_api.h (tags v1.16.3 and v1.20.1, identical prefix).
 *    Never append trailing fields - the record ends deliberately.
 *
 *  GPU acceleration (DirectML for AMD Radeon Vega / iGPUs / any DX12 GPU):
 *  - When UseGPU = True the loader probes the optional export
 *    'OrtSessionOptionsAppendExecutionProvider_DML' of the loaded DLL
 *    (present in DirectML builds of onnxruntime.dll, exactly what
 *    sherpa-onnx calls). As required by DirectML the memory pattern is
 *    disabled and sequential execution is forced before the provider is
 *    appended with device_id = 0.
 *  - If the export is missing or returns an error status, or if session
 *    creation with DML attached fails, everything silently falls back to
 *    CPU execution (UsingGPU stays False) without failing session creation.
 *
 *  Threading model:
 *  - RunFloat / RunMulti are synchronous and run on the caller's thread.
 *    The instance is protected by a critical section, so they may be called
 *    from any thread, but only one inference runs at a time.
 *  - The class-level DLL binding (module handle + OrtApi table pointer) is
 *    shared by all instances, guarded by its own critical section, resolved
 *    once and kept until process shutdown.
 *
 *  Error handling:
 *  - Missing DLL / missing model / failed session creation NEVER raise.
 *    The object is created inactive (Available = False) and LastError
 *    carries a human readable reason. Runtime inference failures return
 *    False and refresh LastError; the session stays usable.
 *  - Every call into onnxruntime.dll is wrapped in
 *    SetExceptionMask(exAllArithmeticExceptions) so the Delphi FPU
 *    exception machinery cannot fire inside the native math kernels.
 *  - EOnnxError is raised only for programming errors (wrong usage of the
 *    wrapper itself). Missing runtime files are NOT raised - see
 *    TYutaniOnnxSession.Available.
 *
 *  Uses only: System.SysUtils, System.Classes, System.Math, Winapi.Windows.
 *  Target: Win64, Delphi 12 / 13.
 *==============================================================================*)

interface

uses
  System.SysUtils, System.Classes, System.Math, Winapi.Windows;

const
  ONNX_LIB = 'onnxruntime.dll';
  // Subfolder (relative to the EXE) searched in addition to the EXE folder.
  ONNX_SUBFOLDER = 'onnx';

  // Version of the OrtApi table requested from OrtApiBase.GetApi().
  // ONNX Runtime 1.16.x = API 16; newer DLLs serve the same version-16
  // table, older ones return nil (reported via LastError, never raised).
  ORT_API_VERSION = 16;

  // OrtLoggingLevel (CreateEnv)
  ORT_LOGGING_LEVEL_VERBOSE = 0;
  ORT_LOGGING_LEVEL_INFO = 1;
  ORT_LOGGING_LEVEL_WARNING = 2;
  ORT_LOGGING_LEVEL_ERROR = 3;
  ORT_LOGGING_LEVEL_FATAL = 4;

  // GraphOptimizationLevel (SetSessionGraphOptimizationLevel)
  ORT_DISABLE_ALL = 0;
  ORT_ENABLE_BASIC = 1;
  ORT_ENABLE_EXTENDED = 2;
  ORT_ENABLE_ALL = 99;

  // ExecutionMode (SetSessionExecutionMode)
  ORT_SEQUENTIAL = 0;
  ORT_PARALLEL = 1;

  // OrtAllocatorType / OrtMemType subset used by CreateCpuMemoryInfo
  OrtArenaAllocator = 1;
  OrtMemTypeDefault = 0;

  // ONNXTensorElementDataType subset this unit materializes
  ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT = 1;
  ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8 = 2;
  ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 = 7;

  // ONNXType values (GetOnnxTypeFromTypeInfo); only plain tensors carry a
  // materializable tensor element type.
  ONNX_TYPE_TENSOR = 1;

type
  // Opaque handles (we use Pointer exactly like the Vosk wrapper does)
  POrtEnv = Pointer;
  POrtStatus = Pointer;
  POrtSession = Pointer;
  POrtSessionOptions = Pointer;
  POrtRunOptions = Pointer;
  POrtMemoryInfo = Pointer;
  POrtTensorTypeAndShapeInfo = Pointer;
  POrtTypeInfo = Pointer;
  POrtValue = Pointer;
  POrtAllocator = Pointer;
  POrtCustomOpDomain = Pointer;
  POrtCustomOp = Pointer;
  POrtKernelInfo = Pointer;
  POrtKernelContext = Pointer;
  // Pointer-to-handle arrays (Run name / value arrays, string element lists)
  PPOrtValue = ^POrtValue;
  PPOrtName = ^PAnsiChar;

  // OrtLoggingFunction callback (CreateEnvWithCustomLogger signature)
  TOrtLoggingFunction = procedure(AParam: Pointer; ASeverity: Integer; ACategory: PAnsiChar; ALogId: PAnsiChar; ACodeLocation: PAnsiChar; AMessage: PAnsiChar); cdecl;

  // ---- OrtApi function pointer types (cdecl == stdcall on Win64) ----
  TOrtCreateStatusFunc = function(ACode: Integer; AMessage: PAnsiChar): POrtStatus; cdecl;
  TOrtGetErrorCodeFunc = function(AStatus: POrtStatus): Integer; cdecl;
  TOrtGetErrorMessageFunc = function(AStatus: POrtStatus): PAnsiChar; cdecl;

  TOrtCreateEnvFunc = function(ALogSeverityLevel: Integer; ALogId: PAnsiChar; out AOut: POrtEnv): POrtStatus; cdecl;
  TOrtCreateEnvWithCustomLoggerFunc = function(ALoggingFunction: TOrtLoggingFunction; ALoggerParam: Pointer; ALogSeverityLevel: Integer; ALogId: PAnsiChar; out AOut: POrtEnv): POrtStatus; cdecl;
  TOrtEnvStatusFunc = function(AEnv: POrtEnv): POrtStatus; cdecl;

  TOrtCreateSessionFunc = function(AEnv: POrtEnv; AModelPath: PWideChar; AOptions: POrtSessionOptions; out AOut: POrtSession): POrtStatus; cdecl;
  TOrtCreateSessionFromArrayFunc = function(AEnv: POrtEnv; AModelData: Pointer; AModelDataLength: NativeUInt; AOptions: POrtSessionOptions; out AOut: POrtSession): POrtStatus; cdecl;
  TOrtRunFunc = function(ASession: POrtSession; ARunOptions: POrtRunOptions; AInputNames: PPOrtName; AInputs: PPOrtValue; AInputLen: NativeUInt; AOutputNames: PPOrtName; AOutputNamesLen: NativeUInt; AOutputs: PPOrtValue): POrtStatus; cdecl;

  TOrtCreateSessionOptionsFunc = function(out AOptions: POrtSessionOptions): POrtStatus; cdecl;
  TOrtSetOptimizedModelFilePathFunc = function(AOptions: POrtSessionOptions; AFilePath: PWideChar): POrtStatus; cdecl;
  TOrtCloneSessionOptionsFunc = function(AOptions: POrtSessionOptions; out AOut: POrtSessionOptions): POrtStatus; cdecl;
  TOrtSetSessionExecutionModeFunc = function(AOptions: POrtSessionOptions; AExecutionMode: Integer): POrtStatus; cdecl;
  TOrtEnableProfilingFunc = function(AOptions: POrtSessionOptions; AProfileFilePrefix: PWideChar): POrtStatus; cdecl;
  TOrtOptionsStatusFunc = function(AOptions: POrtSessionOptions): POrtStatus; cdecl;
  TOrtSetSessionLogIdFunc = function(AOptions: POrtSessionOptions; ALogId: PAnsiChar): POrtStatus; cdecl;
  TOrtOptionsIntStatusFunc = function(AOptions: POrtSessionOptions; AValue: Integer): POrtStatus; cdecl;

  TOrtCreateCustomOpDomainFunc = function(ADomain: PAnsiChar; out AOut: POrtCustomOpDomain): POrtStatus; cdecl;
  TOrtCustomOpDomainAddFunc = function(ADomain: POrtCustomOpDomain; AOp: POrtCustomOp): POrtStatus; cdecl;
  TOrtAddCustomOpDomainFunc = function(AOptions: POrtSessionOptions; ADomain: POrtCustomOpDomain): POrtStatus; cdecl;
  TOrtRegisterCustomOpsLibraryFunc = function(AOptions: POrtSessionOptions; ALibraryPath: PAnsiChar; out ALibraryHandle: Pointer): POrtStatus; cdecl;

  TOrtSessionCountFunc = function(ASession: POrtSession; out ACount: NativeUInt): POrtStatus; cdecl;
  TOrtSessionTypeInfoFunc = function(ASession: POrtSession; AIndex: NativeUInt; out ATypeInfo: POrtTypeInfo): POrtStatus; cdecl;
  TOrtSessionNameFunc = function(ASession: POrtSession; AIndex: NativeUInt; AAllocator: POrtAllocator; out AValue: PAnsiChar): POrtStatus; cdecl;

  TOrtCreateRunOptionsFunc = function(out AOptions: POrtRunOptions): POrtStatus; cdecl;
  TOrtRunOptionsIntFunc = function(AOptions: POrtRunOptions; AValue: Integer): POrtStatus; cdecl;
  TOrtRunOptionsTagFunc = function(AOptions: POrtRunOptions; ATag: PAnsiChar): POrtStatus; cdecl;
  TOrtRunOptionsGetIntFunc = function(AOptions: POrtRunOptions; out AValue: Integer): POrtStatus; cdecl;
  TOrtRunOptionsGetTagFunc = function(AOptions: POrtRunOptions; out ATag: PAnsiChar): POrtStatus; cdecl;
  TOrtRunOptionsStatusFunc = function(AOptions: POrtRunOptions): POrtStatus; cdecl;

  TOrtCreateTensorAsOrtValueFunc = function(AAllocator: POrtAllocator; AShape: PInt64; AShapeLen: NativeUInt; AElementType: Integer; out AValue: POrtValue): POrtStatus; cdecl;
  TOrtCreateTensorWithDataAsOrtValueFunc = function(AInfo: POrtMemoryInfo; APData: Pointer; APDataLen: NativeUInt; AShape: PInt64; AShapeLen: NativeUInt; AElementType: Integer; out AValue: POrtValue): POrtStatus; cdecl;
  TOrtIsTensorFunc = function(AValue: POrtValue; out AIsTensor: Integer): POrtStatus; cdecl;
  TOrtGetTensorMutableDataFunc = function(AValue: POrtValue; out AData: Pointer): POrtStatus; cdecl;
  TOrtFillStringTensorFunc = function(AValue: POrtValue; AStrings: PPOrtName; ALen: NativeUInt): POrtStatus; cdecl;
  TOrtGetStringTensorDataLengthFunc = function(AValue: POrtValue; out ALen: NativeUInt): POrtStatus; cdecl;
  TOrtGetStringTensorContentFunc = function(AValue: POrtValue; ABuf: Pointer; ABufLen: NativeUInt; AOffsets: PNativeUInt; AOffsetsLen: NativeUInt): POrtStatus; cdecl;

  TOrtCastTypeInfoToTensorInfoFunc = function(ATypeInfo: POrtTypeInfo; out AOut: POrtTensorTypeAndShapeInfo): POrtStatus; cdecl;
  TOrtGetOnnxTypeFromTypeInfoFunc = function(ATypeInfo: POrtTypeInfo; out AOut: Integer): POrtStatus; cdecl;
  TOrtCreateTensorTypeAndShapeInfoFunc = function(out AInfo: POrtTensorTypeAndShapeInfo): POrtStatus; cdecl;
  TOrtSetTensorElementTypeFunc = function(AInfo: POrtTensorTypeAndShapeInfo; AElementType: Integer): POrtStatus; cdecl;
  TOrtSetDimensionsFunc = function(AInfo: POrtTensorTypeAndShapeInfo; ADimValues: PInt64; ADimCount: NativeUInt): POrtStatus; cdecl;
  TOrtGetTensorElementTypeFunc = function(AInfo: POrtTensorTypeAndShapeInfo; out AElementType: Integer): POrtStatus; cdecl;
  TOrtGetDimensionsCountFunc = function(AInfo: POrtTensorTypeAndShapeInfo; out ACount: NativeUInt): POrtStatus; cdecl;
  TOrtGetDimensionsFunc = function(AInfo: POrtTensorTypeAndShapeInfo; ADimValues: PInt64; ADimValuesLength: NativeUInt): POrtStatus; cdecl;
  TOrtGetSymbolicDimensionsFunc = function(AInfo: POrtTensorTypeAndShapeInfo; ADimParams: PPOrtName; ADimParamsLength: NativeUInt): POrtStatus; cdecl;
  TOrtGetTensorShapeElementCountFunc = function(AInfo: POrtTensorTypeAndShapeInfo; out ACount: NativeUInt): POrtStatus; cdecl;
  TOrtGetTensorTypeAndShapeFunc = function(AValue: POrtValue; out AInfo: POrtTensorTypeAndShapeInfo): POrtStatus; cdecl;
  TOrtGetTypeInfoFunc = function(AValue: POrtValue; out ATypeInfo: POrtTypeInfo): POrtStatus; cdecl;
  TOrtGetValueTypeFunc = function(AValue: POrtValue; out AOut: Integer): POrtStatus; cdecl;

  TOrtCreateMemoryInfoFunc = function(AName: PAnsiChar; AType: Integer; AId: Integer; AMemType: Integer; out AInfo: POrtMemoryInfo): POrtStatus; cdecl;
  TOrtCreateCpuMemoryInfoFunc = function(AType: Integer; AMemType: Integer; out AInfo: POrtMemoryInfo): POrtStatus; cdecl;
  TOrtCompareMemoryInfoFunc = function(AInfo1: POrtMemoryInfo; AInfo2: POrtMemoryInfo; out AResult: Integer): POrtStatus; cdecl;
  TOrtMemoryInfoGetNameFunc = function(AInfo: POrtMemoryInfo; out AName: PAnsiChar): POrtStatus; cdecl;
  TOrtMemoryInfoGetIdFunc = function(AInfo: POrtMemoryInfo; out AId: Integer): POrtStatus; cdecl;
  TOrtMemoryInfoGetMemTypeFunc = function(AInfo: POrtMemoryInfo; out AMemType: Integer): POrtStatus; cdecl;
  TOrtMemoryInfoGetTypeFunc = function(AInfo: POrtMemoryInfo; out AType: Integer): POrtStatus; cdecl;

  TOrtAllocatorAllocFunc = function(AAllocator: POrtAllocator; ASize: NativeUInt; out AData: Pointer): POrtStatus; cdecl;
  TOrtAllocatorFreeFunc = function(AAllocator: POrtAllocator; AData: Pointer): POrtStatus; cdecl;
  TOrtAllocatorGetInfoFunc = function(AAllocator: POrtAllocator; out AInfo: POrtMemoryInfo): POrtStatus; cdecl;
  TOrtGetAllocatorWithDefaultOptionsFunc = function(out AAllocator: POrtAllocator): POrtStatus; cdecl;

  TOrtAddFreeDimensionOverrideFunc = function(AOptions: POrtSessionOptions; ADimDenotation: PAnsiChar; ADimValue: Int64): POrtStatus; cdecl;
  TOrtGetValueFunc = function(AValue: POrtValue; AIndex: Integer; AAllocator: POrtAllocator; out AOut: POrtValue): POrtStatus; cdecl;
  TOrtGetValueCountFunc = function(AValue: POrtValue; out ACount: NativeUInt): POrtStatus; cdecl;
  TOrtCreateValueFunc = function(AValues: PPOrtValue; ANumValues: NativeUInt; AValueType: Integer; out AOut: POrtValue): POrtStatus; cdecl;
  TOrtCreateOpaqueValueFunc = function(ADomainName: PAnsiChar; ATypeName: PAnsiChar; ADataContainer: Pointer; ADataContainerSize: NativeUInt; out AOut: POrtValue): POrtStatus; cdecl;
  TOrtGetOpaqueValueFunc = function(ADomainName: PAnsiChar; ATypeName: PAnsiChar; AIn: POrtValue; ADataContainer: Pointer; ADataContainerSize: NativeUInt): POrtStatus; cdecl;

  TOrtKernelInfoGetAttributeFloatFunc = function(AInfo: POrtKernelInfo; AName: PAnsiChar; out AValue: Single): POrtStatus; cdecl;
  TOrtKernelInfoGetAttributeInt64Func = function(AInfo: POrtKernelInfo; AName: PAnsiChar; out AValue: Int64): POrtStatus; cdecl;
  TOrtKernelInfoGetAttributeStringFunc = function(AInfo: POrtKernelInfo; AName: PAnsiChar; AValue: PAnsiChar; var ASize: NativeUInt): POrtStatus; cdecl;
  TOrtKernelContextCountFunc = function(AContext: POrtKernelContext; out ACount: NativeUInt): POrtStatus; cdecl;
  TOrtKernelContextGetInputFunc = function(AContext: POrtKernelContext; AIndex: NativeUInt; out AValue: POrtValue): POrtStatus; cdecl;
  TOrtKernelContextGetOutputFunc = function(AContext: POrtKernelContext; AIndex: NativeUInt; ADimValues: PInt64; ADimCount: NativeUInt; out AValue: POrtValue): POrtStatus; cdecl;

  TOrtReleaseEnvFunc = procedure(AEnv: POrtEnv); cdecl;
  TOrtReleaseStatusFunc = procedure(AStatus: POrtStatus); cdecl;
  TOrtReleaseMemoryInfoFunc = procedure(AInfo: POrtMemoryInfo); cdecl;
  TOrtReleaseSessionFunc = procedure(ASession: POrtSession); cdecl;
  TOrtReleaseValueFunc = procedure(AValue: POrtValue); cdecl;
  TOrtReleaseRunOptionsFunc = procedure(AOptions: POrtRunOptions); cdecl;
  TOrtReleaseTypeInfoFunc = procedure(ATypeInfo: POrtTypeInfo); cdecl;
  TOrtReleaseTensorTypeAndShapeInfoFunc = procedure(AInfo: POrtTensorTypeAndShapeInfo); cdecl;
  TOrtReleaseSessionOptionsFunc = procedure(AOptions: POrtSessionOptions); cdecl;

  POrtApi = ^TOrtApi;
  { Version-16 OrtApi table. Fields are declared sequentially in the exact
      order of onnxruntime_c_api.h (ORT_API_VERSION 16) up to the last
      function bound by this unit (ReleaseSessionOptions, field 101) - the
      record deliberately ends there, no trailing fields are guessed. }
  TOrtApi = record
    CreateStatus: TOrtCreateStatusFunc;                                // 1
    GetErrorCode: TOrtGetErrorCodeFunc;                                // 2
    GetErrorMessage: TOrtGetErrorMessageFunc;                          // 3
    CreateEnv: TOrtCreateEnvFunc;                                      // 4
    CreateEnvWithCustomLogger: TOrtCreateEnvWithCustomLoggerFunc;      // 5
    EnableTelemetryEvents: TOrtEnvStatusFunc;                          // 6
    DisableTelemetryEvents: TOrtEnvStatusFunc;                         // 7
    CreateSession: TOrtCreateSessionFunc;                              // 8
    CreateSessionFromArray: TOrtCreateSessionFromArrayFunc;            // 9
    Run: TOrtRunFunc;                                                  // 10
    CreateSessionOptions: TOrtCreateSessionOptionsFunc;                // 11
    SetOptimizedModelFilePath: TOrtSetOptimizedModelFilePathFunc;      // 12
    CloneSessionOptions: TOrtCloneSessionOptionsFunc;                  // 13
    SetSessionExecutionMode: TOrtSetSessionExecutionModeFunc;          // 14
    EnableProfiling: TOrtEnableProfilingFunc;                          // 15
    DisableProfiling: TOrtOptionsStatusFunc;                           // 16
    EnableMemPattern: TOrtOptionsStatusFunc;                           // 17
    DisableMemPattern: TOrtOptionsStatusFunc;                          // 18
    EnableCpuMemArena: TOrtOptionsStatusFunc;                          // 19
    DisableCpuMemArena: TOrtOptionsStatusFunc;                         // 20
    SetSessionLogId: TOrtSetSessionLogIdFunc;                          // 21
    SetSessionLogVerbosityLevel: TOrtOptionsIntStatusFunc;             // 22
    SetSessionLogSeverityLevel: TOrtOptionsIntStatusFunc;              // 23
    SetSessionGraphOptimizationLevel: TOrtOptionsIntStatusFunc;        // 24
    SetIntraOpNumThreads: TOrtOptionsIntStatusFunc;                    // 25
    SetInterOpNumThreads: TOrtOptionsIntStatusFunc;                    // 26
    CreateCustomOpDomain: TOrtCreateCustomOpDomainFunc;                // 27
    CustomOpDomain_Add: TOrtCustomOpDomainAddFunc;                     // 28
    AddCustomOpDomain: TOrtAddCustomOpDomainFunc;                      // 29
    RegisterCustomOpsLibrary: TOrtRegisterCustomOpsLibraryFunc;        // 30
    SessionGetInputCount: TOrtSessionCountFunc;                        // 31
    SessionGetOutputCount: TOrtSessionCountFunc;                       // 32
    SessionGetOverridableInitializerCount: TOrtSessionCountFunc;       // 33
    SessionGetInputTypeInfo: TOrtSessionTypeInfoFunc;                  // 34
    SessionGetOutputTypeInfo: TOrtSessionTypeInfoFunc;                 // 35
    SessionGetOverridableInitializerTypeInfo: TOrtSessionTypeInfoFunc; // 36
    SessionGetInputName: TOrtSessionNameFunc;                          // 37
    SessionGetOutputName: TOrtSessionNameFunc;                         // 38
    SessionGetOverridableInitializerName: TOrtSessionNameFunc;         // 39
    CreateRunOptions: TOrtCreateRunOptionsFunc;                        // 40
    RunOptionsSetRunLogVerbosityLevel: TOrtRunOptionsIntFunc;          // 41
    RunOptionsSetRunLogSeverityLevel: TOrtRunOptionsIntFunc;           // 42
    RunOptionsSetRunTag: TOrtRunOptionsTagFunc;                        // 43
    RunOptionsGetRunLogVerbosityLevel: TOrtRunOptionsGetIntFunc;       // 44
    RunOptionsGetRunLogSeverityLevel: TOrtRunOptionsGetIntFunc;        // 45
    RunOptionsGetRunTag: TOrtRunOptionsGetTagFunc;                     // 46
    RunOptionsSetTerminate: TOrtRunOptionsStatusFunc;                  // 47
    RunOptionsUnsetTerminate: TOrtRunOptionsStatusFunc;                // 48
    CreateTensorAsOrtValue: TOrtCreateTensorAsOrtValueFunc;            // 49
    CreateTensorWithDataAsOrtValue: TOrtCreateTensorWithDataAsOrtValueFunc; // 50
    IsTensor: TOrtIsTensorFunc;                                        // 51
    GetTensorMutableData: TOrtGetTensorMutableDataFunc;                // 52
    FillStringTensor: TOrtFillStringTensorFunc;                        // 53
    GetStringTensorDataLength: TOrtGetStringTensorDataLengthFunc;      // 54
    GetStringTensorContent: TOrtGetStringTensorContentFunc;            // 55
    CastTypeInfoToTensorInfo: TOrtCastTypeInfoToTensorInfoFunc;        // 56
    GetOnnxTypeFromTypeInfo: TOrtGetOnnxTypeFromTypeInfoFunc;          // 57
    CreateTensorTypeAndShapeInfo: TOrtCreateTensorTypeAndShapeInfoFunc; // 58
    SetTensorElementType: TOrtSetTensorElementTypeFunc;                // 59
    SetDimensions: TOrtSetDimensionsFunc;                              // 60
    GetTensorElementType: TOrtGetTensorElementTypeFunc;                // 61
    GetDimensionsCount: TOrtGetDimensionsCountFunc;                    // 62
    GetDimensions: TOrtGetDimensionsFunc;                              // 63
    GetSymbolicDimensions: TOrtGetSymbolicDimensionsFunc;              // 64
    GetTensorShapeElementCount: TOrtGetTensorShapeElementCountFunc;    // 65
    GetTensorTypeAndShape: TOrtGetTensorTypeAndShapeFunc;              // 66
    GetTypeInfo: TOrtGetTypeInfoFunc;                                  // 67
    GetValueType: TOrtGetValueTypeFunc;                                // 68
    CreateMemoryInfo: TOrtCreateMemoryInfoFunc;                        // 69
    CreateCpuMemoryInfo: TOrtCreateCpuMemoryInfoFunc;                  // 70
    CompareMemoryInfo: TOrtCompareMemoryInfoFunc;                      // 71
    MemoryInfoGetName: TOrtMemoryInfoGetNameFunc;                      // 72
    MemoryInfoGetId: TOrtMemoryInfoGetIdFunc;                          // 73
    MemoryInfoGetMemType: TOrtMemoryInfoGetMemTypeFunc;                // 74
    MemoryInfoGetType: TOrtMemoryInfoGetTypeFunc;                      // 75
    AllocatorAlloc: TOrtAllocatorAllocFunc;                            // 76
    AllocatorFree: TOrtAllocatorFreeFunc;                              // 77
    AllocatorGetInfo: TOrtAllocatorGetInfoFunc;                        // 78
    GetAllocatorWithDefaultOptions: TOrtGetAllocatorWithDefaultOptionsFunc; // 79
    AddFreeDimensionOverride: TOrtAddFreeDimensionOverrideFunc;        // 80
    GetValue: TOrtGetValueFunc;                                        // 81
    GetValueCount: TOrtGetValueCountFunc;                              // 82
    CreateValue: TOrtCreateValueFunc;                                  // 83
    CreateOpaqueValue: TOrtCreateOpaqueValueFunc;                      // 84
    GetOpaqueValue: TOrtGetOpaqueValueFunc;                            // 85
    KernelInfoGetAttribute_float: TOrtKernelInfoGetAttributeFloatFunc;  // 86
    KernelInfoGetAttribute_int64: TOrtKernelInfoGetAttributeInt64Func;  // 87
    KernelInfoGetAttribute_string: TOrtKernelInfoGetAttributeStringFunc; // 88
    KernelContext_GetInputCount: TOrtKernelContextCountFunc;           // 89
    KernelContext_GetOutputCount: TOrtKernelContextCountFunc;          // 90
    KernelContext_GetInput: TOrtKernelContextGetInputFunc;             // 91
    KernelContext_GetOutput: TOrtKernelContextGetOutputFunc;           // 92
    ReleaseEnv: TOrtReleaseEnvFunc;                                    // 93
    ReleaseStatus: TOrtReleaseStatusFunc;                              // 94
    ReleaseMemoryInfo: TOrtReleaseMemoryInfoFunc;                      // 95
    ReleaseSession: TOrtReleaseSessionFunc;                            // 96
    ReleaseValue: TOrtReleaseValueFunc;                                // 97
    ReleaseRunOptions: TOrtReleaseRunOptionsFunc;                      // 98
    ReleaseTypeInfo: TOrtReleaseTypeInfoFunc;                          // 99
    ReleaseTensorTypeAndShapeInfo: TOrtReleaseTensorTypeAndShapeInfoFunc; // 100
    ReleaseSessionOptions: TOrtReleaseSessionOptionsFunc;              // 101
  end;

  POrtApiBase = ^TOrtApiBase;
  TOrtApiBase = record
    GetApi: function(AVersion: Integer): POrtApi; cdecl;
    GetVersionString: function: PAnsiChar; cdecl;
  end;

  // Optional export of DirectML-enabled onnxruntime.dll builds. NOT part of
  // the versioned OrtApi table - probed with GetProcAddress at load time.
  TOrtAppendDmlFunc = function(AOptions: POrtSessionOptions; ADeviceId: Integer): POrtStatus; cdecl;

  // Element data kinds this wrapper materializes (subset of
  // ONNXTensorElementDataType; float covers most vision / embedding models,
  // int64 covers tokenizer ids, uint8 covers NHWC image preprocessing).
  TOnnxTensorKind = (otkFloat, otkInt64, otkUint8);

  { Static input/output tensor metadata as reported by the session's type
      info (index-aligned with InputNames / OutputNames). Shape holds the raw
      ONNX dims; dynamic dims appear as -1 (or 0). For plain tensors
      ElementType is the raw ONNXTensorElementDataType value and Kind maps it
      to the kinds RunMulti can fill (IsSupportedKind = True). For non-tensor
      IO (map / sequence) ElementType is 0 and IsSupportedKind is False. }
  TOnnxTensorInfo = record
    Name: string;
    Shape: TArray<Int64>;
    ElementType: Integer;
    Kind: TOnnxTensorKind;
    IsSupportedKind: Boolean;
  end;

  // Named input tensor description for RunMulti. Exactly one of the three
  // data arrays must be filled, matching Kind.
  TOnnxTensorInput = record
    Name: string;               // session input name; '' = use slot order
    Shape: TArray<Int64>;       // ONNX dims, row-major (dynamic dims may be 0/-1, use real size)
    Kind: TOnnxTensorKind;
    FloatData: TArray<Single>;  // valid when Kind = otkFloat
    Int64Data: TArray<Int64>;   // valid when Kind = otkInt64
    Uint8Data: TArray<Byte>;    // valid when Kind = otkUint8
  end;

  // One output tensor returned by RunMulti / RunFloat.
  TOnnxTensorOutput = record
    Name: string;
    Shape: TArray<Int64>;
    Kind: TOnnxTensorKind;
    FloatData: TArray<Single>;
    Int64Data: TArray<Int64>;
    Uint8Data: TArray<Byte>;
  end;
  { Exception raised only for programming errors (wrong usage of the
      wrapper: empty input list, unknown or duplicate input names, data that
      does not match the declared shape). Missing DLL / missing model are
      NOT raised - see TYutaniOnnxSession.Available. }
  EOnnxError = class(Exception);
  { TYutaniOnnxSession - ONNX model inference session built on
      onnxruntime.dll. If the DLL or the model file is missing, the object is
      created inactive (Available = False) instead of raising, so the avatar
      can run without the model. }

  TYutaniOnnxSession = class(TObject)
  private
    // ---- class-level DLL management (shared by all instances) ----
    class var
      FModule: THandle;
    class var
      FModuleLoaded: Boolean;   // load attempted (success or not)
    class var
      FModuleStatus: string;    // '' = ok, otherwise reason
    class var
      FModuleLock: TRTLCriticalSection;

    class var
      _OrtGetApiBase: function: POrtApiBase; cdecl;
    class var
      FApi: POrtApi;          // resolved version-16 OrtApi table
    class var
      FApiVersion: Integer;   // table version actually served by the DLL
    class var
      _OrtAppendDml: TOrtAppendDmlFunc;  // optional DirectML export

    class constructor Create;
    class destructor Destroy;

    class procedure EnsureModuleLoaded; static;
  private
    // ---- instance state ----
    FEnv: POrtEnv;
    FSession: POrtSession;
    FMemoryInfo: POrtMemoryInfo;   // CPU (arena) memory info for input tensors
    FAllocator: POrtAllocator;     // default allocator (owned by ORT, not released)
    FLock: TRTLCriticalSection;
    FActive: Boolean;
    FUsingGPU: Boolean;            // True when DirectML actually attached
    FModelPath: string;
    FLastError: string;
    FInputCount: Integer;
    FOutputCount: Integer;
    FInputNames: TArray<string>;
    FOutputNames: TArray<string>;
    FInputNamesUtf8: TArray<UTF8String>;   // alive for the whole session lifetime
    FOutputNamesUtf8: TArray<UTF8String>;
    FInputInfos: TArray<TOnnxTensorInfo>;  // per-slot element type / shape metadata
    FOutputInfos: TArray<TOnnxTensorInfo>;

    function GetAvailable: Boolean;
    procedure SetInactive(const AReason: string);
    procedure SetLastError(const AMsg: string);

    { Returns the error message of AStatus and releases it. AStatus must be
      a non-nil status owned by the caller. }
    class function TakeStatus(AStatus: POrtStatus): string; static;

    { Reads input/output counts, names and tensor metadata from the session:
      names are cached as Delphi strings and as UTF-8 buffers for the Run
      name arrays, element type and shape per slot go into InputInfos /
      OutputInfos. }
    function LoadTensorNames: Boolean;

    { Creates a CPU-backed OrtValue for one TOnnxTensorInput record. Raises
      EOnnxError on data/shape mismatches (programming error). }
    function CreateInputValue(const AInput: TOnnxTensorInput; out AValue: POrtValue): Boolean;

    { Copies one native output tensor into a managed TOnnxTensorOutput. }
    function ExtractTensor(AValue: POrtValue; const AName: string; out AOutput: TOnnxTensorOutput): Boolean;

    { Creates fresh session options and applies the thread count and the
      graph optimization level; optionally attaches the DirectML provider
      (FUsingGPU becomes True only when it actually attached). Returns False
      on failure with LastError set. }
    function BuildSessionOptions(out AOptions: POrtSessionOptions; AIntraOpThreads: Integer; AEnableDml: Boolean): Boolean;

    procedure GetTensorNames(const ANames: TArray<string>; AList: TStrings);
  public
    { AModelPath: full path to the .onnx model file (NOT a directory).
      AUseGPU: probe the DirectML execution provider; silently falls back to
        CPU when the export or the GPU is unavailable.
      AIntraOpThreads: intra-op thread count (0 = ONNX Runtime default).
      Does NOT raise when DLL/model are missing -> check Available. }
    constructor Create(const AModelPath: string; AUseGPU: Boolean = True; AIntraOpThreads: Integer = 2); reintroduce;
    destructor Destroy; override;

    { Single-input / single-output float inference (Depth Anything, Selfie
      Segmentation, ...). Uses the first session input and output by name.
      Returns False on failure; AOutputData / AOutputShape are nil then and
      LastError carries the reason. }
    function RunFloat(const AInputData: TArray<Single>; const AInputShape: TArray<Int64>; out AOutputData: TArray<Single>; out AOutputShape: TArray<Int64>): Boolean;

    { Multi-input / multi-output inference with named tensors (Silero VAD
      'input' + 'state' + 'sr', MiniLM 'input_ids' + 'attention_mask', ...).
      Every session input must be covered exactly once: entries with
      Name = '' fill the remaining slots in order, entries with a name are
      matched by that name. Raises EOnnxError for mapping mistakes, returns
      False for runtime failures. }
    function RunMulti(const AInputs: TArray<TOnnxTensorInput>; out AOutputs: TArray<TOnnxTensorOutput>): Boolean;

    { Convenience copies of the cached tensor names (for UI / logging). }
    procedure GetInputNames(AList: TStrings);
    procedure GetOutputNames(AList: TStrings);

    { True when model + session were created successfully. }
    property Active: Boolean read FActive;
    { True when Active and the onnxruntime.dll binding is usable. }
    property Available: Boolean read GetAvailable;
    { True when the DirectML execution provider was actually attached. }
    property UsingGPU: Boolean read FUsingGPU;
    property ModelPath: string read FModelPath;
    property InputCount: Integer read FInputCount;
    property OutputCount: Integer read FOutputCount;
    { Cached input names (UTF-8 decoded), index-aligned with InputCount. }
    property InputNames: TArray<string> read FInputNames;
    { Cached output names (UTF-8 decoded), index-aligned with OutputCount. }
    property OutputNames: TArray<string> read FOutputNames;
    { Cached input tensor metadata (element type, shape, supported flag),
      index-aligned with InputNames. Read from the session's type info at
      load time; non-tensor IO and unsupported element types carry
      IsSupportedKind = False. }
    property InputInfos: TArray<TOnnxTensorInfo> read FInputInfos;
    { Cached output tensor metadata, index-aligned with OutputNames. }
    property OutputInfos: TArray<TOnnxTensorInfo> read FOutputInfos;
    { Last fatal setup or inference failure reason ('' when fine). }
    property LastError: string read FLastError;
  end;
{ True if 'onnxruntime.dll' was found, the OrtApi table could be resolved
  and every required table function is present. Safe to call before creating
  any TYutaniOnnxSession instance. }

function OnnxLibraryAvailable: Boolean;
{ Human readable reason when OnnxLibraryAvailable is False ('' when fine). }

function OnnxLibraryStatus: string;
{ Version string reported by the loaded onnxruntime.dll via
  OrtApiBase.GetVersionString() (e.g. '1.16.3'), '' when unavailable. }

function OnnxLibraryVersion: string;
{ Converts a UTF-8 null-terminated C string (PAnsiChar) to a Delphi string.
  ONNX Runtime returns UTF-8 encoded names and messages, so plain
  string(PAnsiChar) would corrupt non-ASCII characters. }

function OnnxUtf8ToStr(const P: PAnsiChar): string;

implementation
// =============================================================================
// Library management
// =============================================================================

const
  // Sanity cap for SessionGetInputCount / SessionGetOutputCount results
  // (protects against a corrupted table pointing at garbage).
  MAX_TENSOR_IO = 4096;
  // Sanity cap for GetDimensionsCount results (real tensors have few dims).
  MAX_TENSOR_RANK = 64;

class constructor TYutaniOnnxSession.Create;
begin
  InitializeCriticalSection(FModuleLock);
end;

class destructor TYutaniOnnxSession.Destroy;
begin
  if FModule <> 0 then
    FreeLibrary(FModule);
  DeleteCriticalSection(FModuleLock);
end;


class procedure TYutaniOnnxSession.EnsureModuleLoaded;
var
  Missing: string;
  ExeDir, SubDir: string;
  ApiBase: POrtApiBase;
  VersionStr: string;
  SavedExMask: TArithmeticExceptionMask;

  procedure AddMissing(const AName: string);
  begin
    if Missing <> '' then
      Missing := Missing + ', ';
    Missing := Missing + AName;
  end;

begin
  if FModuleLoaded then
    Exit;
  EnterCriticalSection(FModuleLock);
  try
    if FModuleLoaded then   // re-check inside the lock
      Exit;

    FModuleStatus := '';
    ExeDir := ExtractFilePath(ParamStr(0));
    SubDir := IncludeTrailingPathDelimiter(ExeDir + ONNX_SUBFOLDER);

    // Search order: the EXE folder first (LOAD_WITH_ALTERED_SEARCH_PATH so
    // dependent DLLs like DirectML.dll resolve next to onnxruntime.dll),
    // then the onnx\ subfolder via SetDllDirectoryW, then the bare DLL
    // name via the standard search order.
    SetDllDirectoryW(PChar(SubDir));
    try
      FModule := LoadLibraryExW(PChar(ExeDir + ONNX_LIB), 0, LOAD_WITH_ALTERED_SEARCH_PATH);
      if FModule = 0 then
        FModule := LoadLibraryExW(PChar(SubDir + ONNX_LIB), 0, LOAD_WITH_ALTERED_SEARCH_PATH);
      if FModule = 0 then
        FModule := LoadLibraryExW(ONNX_LIB, 0, 0);
    finally
      SetDllDirectoryW(nil);
    end;
    if FModule = 0 then
    begin
      FModuleStatus := Format('%s not found (Win32 error %d) - searched the EXE folder, the %s subfolder and the standard DLL search paths', [ONNX_LIB, GetLastError, ONNX_SUBFOLDER]);
      FModuleLoaded := True;
      Exit;
    end;

    _OrtGetApiBase := GetProcAddress(FModule, 'OrtGetApiBase');
    if not Assigned(_OrtGetApiBase) then
    begin
      FreeLibrary(FModule);
      FModule := 0;
      FModuleStatus := Format('%s is missing the OrtGetApiBase export - not a genuine ONNX Runtime build', [ONNX_LIB]);
      FModuleLoaded := True;
      Exit;
    end;

    SavedExMask := SetExceptionMask(exAllArithmeticExceptions);
    try
      ApiBase := _OrtGetApiBase();
      if ApiBase = nil then
      begin
        FreeLibrary(FModule);
        FModule := 0;
        FModuleStatus := Format('%s: OrtGetApiBase returned nil', [ONNX_LIB]);
        FModuleLoaded := True;
        Exit;
      end;
      VersionStr := OnnxUtf8ToStr(ApiBase^.GetVersionString());
      FApi := ApiBase^.GetApi(ORT_API_VERSION);
      FApiVersion := ORT_API_VERSION;
      if FApi = nil then
      begin
        // The runtime is older than the pinned table version. Older tables
        // have a different layout, so they are NOT probed - report and
        // degrade gracefully instead.
        FreeLibrary(FModule);
        FModule := 0;
        FApi := nil;
        FModuleStatus := Format('%s does not provide C API version %d (onnxruntime.dll 1.16.0 or newer required, found: %s)', [ONNX_LIB, ORT_API_VERSION, VersionStr]);
        FModuleLoaded := True;
        Exit;
      end;
    finally
      SetExceptionMask(SavedExMask);
    end;

    // Verify every table function this unit actually calls. The table is a
    // plain struct of function pointers, so a foreign DLL could pass the
    // GetApi check while lacking entries.
    Missing := '';
    with FApi^ do
    begin
      if not Assigned(CreateStatus) then
        AddMissing('CreateStatus');
      if not Assigned(GetErrorCode) then
        AddMissing('GetErrorCode');
      if not Assigned(GetErrorMessage) then
        AddMissing('GetErrorMessage');
      if not Assigned(CreateEnv) then
        AddMissing('CreateEnv');
      if not Assigned(CreateSession) then
        AddMissing('CreateSession');
      if not Assigned(Run) then
        AddMissing('Run');
      if not Assigned(CreateSessionOptions) then
        AddMissing('CreateSessionOptions');
      if not Assigned(SetIntraOpNumThreads) then
        AddMissing('SetIntraOpNumThreads');
      if not Assigned(SetSessionGraphOptimizationLevel) then
        AddMissing('SetSessionGraphOptimizationLevel');
      if not Assigned(DisableMemPattern) then
        AddMissing('DisableMemPattern');
      if not Assigned(SetSessionExecutionMode) then
        AddMissing('SetSessionExecutionMode');
      if not Assigned(CreateCpuMemoryInfo) then
        AddMissing('CreateCpuMemoryInfo');
      if not Assigned(CreateTensorWithDataAsOrtValue) then
        AddMissing('CreateTensorWithDataAsOrtValue');
      if not Assigned(IsTensor) then
        AddMissing('IsTensor');
      if not Assigned(GetTensorMutableData) then
        AddMissing('GetTensorMutableData');
      if not Assigned(GetTensorTypeAndShape) then
        AddMissing('GetTensorTypeAndShape');
      if not Assigned(GetTensorElementType) then
        AddMissing('GetTensorElementType');
      if not Assigned(GetDimensionsCount) then
        AddMissing('GetDimensionsCount');
      if not Assigned(GetDimensions) then
        AddMissing('GetDimensions');
      if not Assigned(GetTensorShapeElementCount) then
        AddMissing('GetTensorShapeElementCount');
      if not Assigned(ReleaseTensorTypeAndShapeInfo) then
        AddMissing('ReleaseTensorTypeAndShapeInfo');
      if not Assigned(SessionGetInputCount) then
        AddMissing('SessionGetInputCount');
      if not Assigned(SessionGetOutputCount) then
        AddMissing('SessionGetOutputCount');
      if not Assigned(SessionGetInputName) then
        AddMissing('SessionGetInputName');
      if not Assigned(SessionGetOutputName) then
        AddMissing('SessionGetOutputName');
      if not Assigned(SessionGetInputTypeInfo) then
        AddMissing('SessionGetInputTypeInfo');
      if not Assigned(SessionGetOutputTypeInfo) then
        AddMissing('SessionGetOutputTypeInfo');
      if not Assigned(CastTypeInfoToTensorInfo) then
        AddMissing('CastTypeInfoToTensorInfo');
      if not Assigned(GetOnnxTypeFromTypeInfo) then
        AddMissing('GetOnnxTypeFromTypeInfo');
      if not Assigned(ReleaseTypeInfo) then
        AddMissing('ReleaseTypeInfo');
      if not Assigned(GetAllocatorWithDefaultOptions) then
        AddMissing('GetAllocatorWithDefaultOptions');
      if not Assigned(AllocatorFree) then
        AddMissing('AllocatorFree');
      if not Assigned(ReleaseStatus) then
        AddMissing('ReleaseStatus');
      if not Assigned(ReleaseEnv) then
        AddMissing('ReleaseEnv');
      if not Assigned(ReleaseMemoryInfo) then
        AddMissing('ReleaseMemoryInfo');
      if not Assigned(ReleaseSession) then
        AddMissing('ReleaseSession');
      if not Assigned(ReleaseValue) then
        AddMissing('ReleaseValue');
      if not Assigned(ReleaseSessionOptions) then
        AddMissing('ReleaseSessionOptions');
    end;
    if Missing <> '' then
    begin
      FreeLibrary(FModule);
      FModule := 0;
      FApi := nil;
      FModuleStatus := Format('%s OrtApi table is missing required functions: %s', [ONNX_LIB, Missing]);
      FModuleLoaded := True;
      Exit;
    end;

    // Optional: DirectML execution provider (only exported by DML builds).
    // Probed once here so session creation does not pay for GetProcAddress.
    // Missing export is not an error - CPU execution is the fallback.
    _OrtAppendDml := GetProcAddress(FModule, 'OrtSessionOptionsAppendExecutionProvider_DML');

    FModuleLoaded := True;
  finally
    LeaveCriticalSection(FModuleLock);
  end;
end;


function OnnxLibraryAvailable: Boolean;
begin
  Result := TYutaniOnnxSession.FModule <> 0;
  if not Result then
  begin
    // cheap enough: only attempts once, afterwards cached in FModuleLoaded
    TYutaniOnnxSession.EnsureModuleLoaded;
    Result := TYutaniOnnxSession.FModule <> 0;
  end;
end;

function OnnxLibraryStatus: string;
begin
  if not OnnxLibraryAvailable then
    Result := TYutaniOnnxSession.FModuleStatus
  else
    Result := '';
end;

function OnnxLibraryVersion: string;
var
  ApiBase: POrtApiBase;
  SavedExMask: TArithmeticExceptionMask;
begin
  Result := '';
  if not OnnxLibraryAvailable then
    Exit;
  SavedExMask := SetExceptionMask(exAllArithmeticExceptions);
  try
    ApiBase := TYutaniOnnxSession._OrtGetApiBase();
    if (ApiBase <> nil) and Assigned(ApiBase^.GetVersionString) then
      Result := OnnxUtf8ToStr(ApiBase^.GetVersionString());
  finally
    SetExceptionMask(SavedExMask);
  end;
end;

function OnnxUtf8ToStr(const P: PAnsiChar): string;
var
  Len: Integer;
  Bytes: TBytes;
begin
  Result := '';
  if P = nil then
    Exit;
  Len := 0;
  while P[Len] <> #0 do    // strlen for PAnsiChar without extra units
    Inc(Len);
  if Len = 0 then
    Exit;
  SetLength(Bytes, Len);
  Move(P^, Bytes[0], Len);
  Result := TEncoding.UTF8.GetString(Bytes);
end;
// =============================================================================
// TYutaniOnnxSession - class-level helpers
// =============================================================================

class function TYutaniOnnxSession.TakeStatus(AStatus: POrtStatus): string;
var
  Msg: PAnsiChar;
  SavedExMask: TArithmeticExceptionMask;
begin
  Result := 'unknown error';
  if AStatus = nil then
    Exit('');
  SavedExMask := SetExceptionMask(exAllArithmeticExceptions);
  try
    if Assigned(FApi) and Assigned(FApi^.GetErrorMessage) then
    begin
      Msg := FApi^.GetErrorMessage(AStatus);
      Result := OnnxUtf8ToStr(Msg);
      if Result = '' then
        Result := 'empty error message';
    end;
    if Assigned(FApi) and Assigned(FApi^.ReleaseStatus) then
      FApi^.ReleaseStatus(AStatus);
  finally
    SetExceptionMask(SavedExMask);
  end;
end;
// =============================================================================
// TYutaniOnnxSession
// =============================================================================

constructor TYutaniOnnxSession.Create(const AModelPath: string; AUseGPU: Boolean; AIntraOpThreads: Integer);
var
  Options: POrtSessionOptions;
  Status: POrtStatus;
  SavedExMask: TArithmeticExceptionMask;
begin
  inherited Create;
  InitializeCriticalSection(FLock);
  FModelPath := AModelPath;
  FInputCount := 0;
  FOutputCount := 0;
  FUsingGPU := False;
  if not OnnxLibraryAvailable then
  begin
    SetInactive(OnnxLibraryStatus);
    Exit;
  end;
  if not FileExists(AModelPath) then
  begin
    SetInactive(Format('ONNX model file not found: %s', [AModelPath]));
    Exit;
  end;

  SavedExMask := SetExceptionMask(exAllArithmeticExceptions);
  try
    Status := FApi^.CreateEnv(ORT_LOGGING_LEVEL_ERROR, 'yutani-onnx', FEnv);
    if Status <> nil then
    begin
      SetInactive(Format('CreateEnv failed: %s', [TakeStatus(Status)]));
      Exit;
    end;
    if not BuildSessionOptions(Options, AIntraOpThreads, AUseGPU) then
    begin
      SetInactive(FLastError);
      Exit;
    end;
    Status := FApi^.CreateSession(FEnv, PChar(AModelPath), Options, FSession);
    if (Status <> nil) and FUsingGPU then
    begin
      // DirectML refused this model or device (unsupported graph, device
      // reset, ...) - retry once on CPU instead of failing the session.
      TakeStatus(Status);
      Status := nil;
      FUsingGPU := False;
      FApi^.ReleaseSessionOptions(Options);
      Options := nil;
      if not BuildSessionOptions(Options, AIntraOpThreads, False) then
      begin
        SetInactive(FLastError);
        Exit;
      end;
      Status := FApi^.CreateSession(FEnv, PChar(AModelPath), Options, FSession);
    end;
    if Status <> nil then
    begin
      SetInactive(Format('CreateSession failed for "%s": %s', [AModelPath, TakeStatus(Status)]));
      FApi^.ReleaseSessionOptions(Options);
      Exit;
    end;
    FApi^.ReleaseSessionOptions(Options);   // consumed by the session
    Options := nil;

    // CPU (arena) memory info used to wrap the caller's input buffers.
    Status := FApi^.CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, FMemoryInfo);
    if Status <> nil then
    begin
      SetInactive(Format('CreateCpuMemoryInfo failed: %s', [TakeStatus(Status)]));
      Exit;
    end;
    Status := FApi^.GetAllocatorWithDefaultOptions(FAllocator);
    if Status <> nil then
    begin
      SetInactive(Format('GetAllocatorWithDefaultOptions failed: %s', [TakeStatus(Status)]));
      Exit;
    end;
    if not LoadTensorNames then
    begin
      SetInactive(FLastError);
      Exit;
    end;
    FActive := True;
  finally
    SetExceptionMask(SavedExMask);
  end;
end;


destructor TYutaniOnnxSession.Destroy;
var
  SavedExMask: TArithmeticExceptionMask;
begin
  EnterCriticalSection(FLock);
  try
    SavedExMask := SetExceptionMask(exAllArithmeticExceptions);
    try
      // ReleaseSession must not run inside DllMain (the session owns a
      // thread pool) - restriction documented in onnxruntime_c_api.h.
      if Assigned(FApi) and Assigned(FApi^.ReleaseSession) and (FSession <> nil) then
      begin
        FApi^.ReleaseSession(FSession);
        FSession := nil;
      end;
      if Assigned(FApi) and Assigned(FApi^.ReleaseMemoryInfo) and (FMemoryInfo <> nil) then
      begin
        FApi^.ReleaseMemoryInfo(FMemoryInfo);
        FMemoryInfo := nil;
      end;
      // FAllocator is the ORT-owned default allocator and is deliberately
      // NOT released - it outlives every session in the process.
      if Assigned(FApi) and Assigned(FApi^.ReleaseEnv) and (FEnv <> nil) then
      begin
        FApi^.ReleaseEnv(FEnv);
        FEnv := nil;
      end;
    finally
      SetExceptionMask(SavedExMask);
    end;
  finally
    LeaveCriticalSection(FLock);
  end;
  DeleteCriticalSection(FLock);
  inherited Destroy;
end;


procedure TYutaniOnnxSession.SetInactive(const AReason: string);
begin
  FActive := False;
  FLastError := AReason;
end;

procedure TYutaniOnnxSession.SetLastError(const AMsg: string);
begin
  FLastError := AMsg;
end;

function TYutaniOnnxSession.GetAvailable: Boolean;
begin
  Result := FActive and (TYutaniOnnxSession.FModule <> 0);
end;


function TYutaniOnnxSession.BuildSessionOptions(out AOptions: POrtSessionOptions; AIntraOpThreads: Integer; AEnableDml: Boolean): Boolean;
var
  Status: POrtStatus;
begin
  Result := False;
  AOptions := nil;
  FUsingGPU := False;
  Status := FApi^.CreateSessionOptions(AOptions);
  if Status <> nil then
  begin
    SetLastError(Format('CreateSessionOptions failed: %s', [TakeStatus(Status)]));
    Exit;
  end;
  if AIntraOpThreads > 0 then
  begin
    Status := FApi^.SetIntraOpNumThreads(AOptions, AIntraOpThreads);
    if Status <> nil then
    begin
      SetLastError(Format('SetIntraOpNumThreads(%d) failed: %s', [AIntraOpThreads, TakeStatus(Status)]));
      FApi^.ReleaseSessionOptions(AOptions);
      AOptions := nil;
      Exit;
    end;
  end;
  Status := FApi^.SetSessionGraphOptimizationLevel(AOptions, ORT_ENABLE_ALL);
  if Status <> nil then
  begin
    SetLastError(Format('SetSessionGraphOptimizationLevel failed: %s', [TakeStatus(Status)]));
    FApi^.ReleaseSessionOptions(AOptions);
    AOptions := nil;
    Exit;
  end;
  // DirectML GPU path (the sherpa-onnx pattern): disable the memory pattern
  // and force sequential execution, then append the provider for device 0.
  // Any failure here silently keeps the plain CPU option set.
  if AEnableDml and Assigned(_OrtAppendDml) then
  begin
    Status := FApi^.DisableMemPattern(AOptions);
    if Status = nil then
      Status := FApi^.SetSessionExecutionMode(AOptions, ORT_SEQUENTIAL);
    if Status = nil then
      Status := _OrtAppendDml(AOptions, 0);
    if Status = nil then
      FUsingGPU := True
    else
      TakeStatus(Status);   // message discarded - silent CPU fallback
  end;
  Result := True;
end;


function TYutaniOnnxSession.LoadTensorNames: Boolean;
var
  Failed: Boolean;
  Status: POrtStatus;

  procedure ReadNames(AGetCount: TOrtSessionCountFunc; AGetName: TOrtSessionNameFunc; const AWhat: string; out ANames: TArray<string>; out ANamesUtf8: TArray<UTF8String>; out ACount: Integer);
  var
    C: NativeUInt;
    j: Integer;
    P: PAnsiChar;
  begin
    Status := AGetCount(FSession, C);
    if Status <> nil then
    begin
      Failed := True;
      SetLastError(Format('SessionGet%sCount failed: %s', [AWhat, TakeStatus(Status)]));
      Exit;
    end;
    if (C = 0) or (C > MAX_TENSOR_IO) then
    begin
      Failed := True;
      SetLastError(Format('SessionGet%sCount returned an implausible count %d', [AWhat, C]));
      Exit;
    end;
    ACount := Integer(C);
    SetLength(ANames, ACount);
    SetLength(ANamesUtf8, ACount);
    for j := 0 to ACount - 1 do
    begin
      Status := AGetName(FSession, NativeUInt(j), FAllocator, P);
      if Status <> nil then
      begin
        Failed := True;
        SetLastError(Format('SessionGet%sName(%d) failed: %s', [AWhat, j, TakeStatus(Status)]));
        Exit;
      end;
      ANames[j] := OnnxUtf8ToStr(P);
      ANamesUtf8[j] := UTF8String(ANames[j]);
      // The name buffer was allocated with (and must be freed with) the
      // session's default allocator - see onnxruntime_c_api.h.
      Status := FApi^.AllocatorFree(FAllocator, P);
      if Status <> nil then
        TakeStatus(Status);   // non-fatal: leaks one small string buffer
    end;
  end;

  { Reads the element type and shape of one IO direction from the session's
    type info. Non-tensor IO (map / sequence) and unsupported element types
    keep IsSupportedKind = False instead of failing the session; only API
    errors are fatal. }
  function ReadInfos(AGetTypeInfo: TOrtSessionTypeInfoFunc; const AWhat: string; const ANames: TArray<string>; out AInfos: TArray<TOnnxTensorInfo>): Boolean;
  var
    DimCount: NativeUInt;
    ElemType: Integer;
    i: Integer;
    OnnxType: Integer;
    Status: POrtStatus;
    TensorInfo: POrtTensorTypeAndShapeInfo;
    TypeInfo: POrtTypeInfo;
  begin
    Result := False;
    SetLength(AInfos, Length(ANames));
    for i := 0 to High(ANames) do
    begin
      AInfos[i] := Default(TOnnxTensorInfo);
      AInfos[i].Name := ANames[i];
      Status := AGetTypeInfo(FSession, NativeUInt(i), TypeInfo);
      if Status <> nil then
      begin
        SetLastError(Format('SessionGet%sTypeInfo(%d) failed: %s', [AWhat, i, TakeStatus(Status)]));
        Exit;
      end;
        Status := FApi^.GetOnnxTypeFromTypeInfo(TypeInfo, OnnxType);
        if Status <> nil then
        begin
          SetLastError(Format('GetOnnxTypeFromTypeInfo("%s") failed: %s', [ANames[i], TakeStatus(Status)]));
          Exit;
        end;
        // Only plain tensors expose a tensor element type and dims; maps and
        // sequences are reported as unsupported instead of failing.
        if OnnxType <> ONNX_TYPE_TENSOR then
        begin
          AInfos[i].ElementType := 0;
          AInfos[i].IsSupportedKind := False;
        end
        else
        begin
          Status := FApi^.CastTypeInfoToTensorInfo(TypeInfo, TensorInfo);
          if Status <> nil then
          begin
            SetLastError(Format('CastTypeInfoToTensorInfo("%s") failed: %s', [ANames[i], TakeStatus(Status)]));
            Exit;
          end;
          if TensorInfo = nil then
            AInfos[i].IsSupportedKind := False
          else
          try
            Status := FApi^.GetTensorElementType(TensorInfo, ElemType);
            if Status <> nil then
            begin
              SetLastError(Format('GetTensorElementType("%s") failed: %s', [ANames[i], TakeStatus(Status)]));
              Exit;
            end;
            AInfos[i].ElementType := ElemType;
            Status := FApi^.GetDimensionsCount(TensorInfo, DimCount);
            if Status <> nil then
            begin
              SetLastError(Format('GetDimensionsCount("%s") failed: %s', [ANames[i], TakeStatus(Status)]));
              Exit;
            end;
            if DimCount > MAX_TENSOR_RANK then
            begin
              SetLastError(Format('"%s" reports an implausible dimension count %d', [ANames[i], DimCount]));
              Exit;
            end;
            SetLength(AInfos[i].Shape, Integer(DimCount));
            if DimCount > 0 then
            begin
              Status := FApi^.GetDimensions(TensorInfo, @AInfos[i].Shape[0], DimCount);
              if Status <> nil then
              begin
                SetLastError(Format('GetDimensions("%s") failed: %s', [ANames[i], TakeStatus(Status)]));
                Exit;
              end;
            end;
            case ElemType of
              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
                begin
                  AInfos[i].Kind := otkFloat;
                  AInfos[i].IsSupportedKind := True;
                end;
              ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
                begin
                  AInfos[i].Kind := otkInt64;
                  AInfos[i].IsSupportedKind := True;
                end;
              ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
                begin
                  AInfos[i].Kind := otkUint8;
                  AInfos[i].IsSupportedKind := True;
                end;
            else
              AInfos[i].IsSupportedKind := False;   // kind reported, but RunMulti cannot fill it
            end;
          finally
            FApi^.ReleaseTensorTypeAndShapeInfo(TensorInfo);
          end;
        end;
    end;
    Result := True;
  end;

begin
  Result := False;
  Failed := False;
  ReadNames(FApi^.SessionGetInputCount, FApi^.SessionGetInputName, 'Input', FInputNames, FInputNamesUtf8, FInputCount);
  if Failed then
    Exit;
  ReadNames(FApi^.SessionGetOutputCount, FApi^.SessionGetOutputName, 'Output', FOutputNames, FOutputNamesUtf8, FOutputCount);
  if Failed then
    Exit;
  if not ReadInfos(FApi^.SessionGetInputTypeInfo, 'Input', FInputNames, FInputInfos) then
    Exit;
  if not ReadInfos(FApi^.SessionGetOutputTypeInfo, 'Output', FOutputNames, FOutputInfos) then
    Exit;
  Result := True;
end;


function TYutaniOnnxSession.CreateInputValue(const AInput: TOnnxTensorInput; out AValue: POrtValue): Boolean;
var
  Data: Pointer;
  DataLen: NativeUInt;
  ElemCount: Int64;
  ElemType: Integer;
  i: Integer;
  ShapeLen: Integer;
  ShapePtr: PInt64;
  Status: POrtStatus;
begin
  Result := False;
  AValue := nil;

  ShapeLen := Length(AInput.Shape);
  ElemCount := 1;
  for i := 0 to ShapeLen - 1 do
    ElemCount := ElemCount * AInput.Shape[i];   // empty shape = scalar tensor
  if ElemCount < 0 then
    raise EOnnxError.CreateFmt('input "%s": shape contains a negative dimension - dynamic dims (-1) must be resolved to the real size before calling', [AInput.Name]);
  if ElemCount > MaxInt then
    raise EOnnxError.CreateFmt('input "%s": shape element count %d is too large', [AInput.Name, ElemCount]);
  if ShapeLen > 0 then
    ShapePtr := @AInput.Shape[0]
  else
    ShapePtr := nil;

  Data := nil;
  DataLen := 0;
  ElemType := 0;
  case AInput.Kind of
    otkFloat:
      begin
        if Length(AInput.FloatData) <> ElemCount then
          raise EOnnxError.CreateFmt('input "%s": %d float values do not match the shape element count %d', [AInput.Name, Length(AInput.FloatData), ElemCount]);
        ElemType := ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        if ElemCount > 0 then
          Data := @AInput.FloatData[0];
        DataLen := NativeUInt(ElemCount) * SizeOf(Single);
      end;
    otkInt64:
      begin
        if Length(AInput.Int64Data) <> ElemCount then
          raise EOnnxError.CreateFmt('input "%s": %d int64 values do not match the shape element count %d', [AInput.Name, Length(AInput.Int64Data), ElemCount]);
        ElemType := ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
        if ElemCount > 0 then
          Data := @AInput.Int64Data[0];
        DataLen := NativeUInt(ElemCount) * SizeOf(Int64);
      end;
    otkUint8:
      begin
        if Length(AInput.Uint8Data) <> ElemCount then
          raise EOnnxError.CreateFmt('input "%s": %d uint8 values do not match the shape element count %d', [AInput.Name, Length(AInput.Uint8Data), ElemCount]);
        ElemType := ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
        if ElemCount > 0 then
          Data := @AInput.Uint8Data[0];
        DataLen := NativeUInt(ElemCount) * SizeOf(Byte);
      end;
  else
    raise EOnnxError.Create('unknown tensor kind');
  end;

  // The OrtValue wraps (does not copy) the caller's buffer, so the data
  // arrays must stay alive until RunMulti has finished - they are method
  // parameters / record fields of the caller, which they are by contract.
  Status := FApi^.CreateTensorWithDataAsOrtValue(FMemoryInfo, Data, DataLen, ShapePtr, NativeUInt(ShapeLen), ElemType, AValue);
  if Status <> nil then
  begin
    SetLastError(Format('CreateTensorWithDataAsOrtValue failed for input "%s": %s', [AInput.Name, TakeStatus(Status)]));
    Exit;
  end;
  Result := True;
end;


function TYutaniOnnxSession.ExtractTensor(AValue: POrtValue; const AName: string; out AOutput: TOnnxTensorOutput): Boolean;
var
  CopyCount: Integer;
  Data: Pointer;
  DimCount: NativeUInt;
  ElemCount: NativeUInt;
  ElemType: Integer;
  Info: POrtTensorTypeAndShapeInfo;
  IsT: Integer;
  Status: POrtStatus;
begin
  Result := False;
  AOutput := Default(TOnnxTensorOutput);
  AOutput.Name := AName;

  // Only plain tensors are materialized (map / sequence outputs are
  // rejected with a message instead of crashing).
  Status := FApi^.IsTensor(AValue, IsT);
  if Status <> nil then
  begin
    SetLastError(Format('IsTensor failed: %s', [TakeStatus(Status)]));
    Exit;
  end;
  if IsT = 0 then
  begin
    SetLastError(Format('output "%s" is not a plain tensor (map / sequence / tuple) and cannot be materialized by this wrapper', [AName]));
    Exit;
  end;

  Status := FApi^.GetTensorTypeAndShape(AValue, Info);
  if Status <> nil then
  begin
    SetLastError(Format('GetTensorTypeAndShape failed: %s', [TakeStatus(Status)]));
    Exit;
  end;
  try
    Status := FApi^.GetTensorElementType(Info, ElemType);
    if Status <> nil then
    begin
      SetLastError(Format('GetTensorElementType failed: %s', [TakeStatus(Status)]));
      Exit;
    end;
    Status := FApi^.GetDimensionsCount(Info, DimCount);
    if Status <> nil then
    begin
      SetLastError(Format('GetDimensionsCount failed: %s', [TakeStatus(Status)]));
      Exit;
    end;
    SetLength(AOutput.Shape, Integer(DimCount));
    if DimCount > 0 then
    begin
      Status := FApi^.GetDimensions(Info, @AOutput.Shape[0], DimCount);
      if Status <> nil then
      begin
        SetLastError(Format('GetDimensions failed: %s', [TakeStatus(Status)]));
        Exit;
      end;
    end;
    Status := FApi^.GetTensorShapeElementCount(Info, ElemCount);
    if Status <> nil then
    begin
      SetLastError(Format('GetTensorShapeElementCount failed: %s', [TakeStatus(Status)]));
      Exit;
    end;
    if ElemCount > MaxInt then
    begin
      SetLastError(Format('output "%s" has %d elements - too large for a managed array', [AName, ElemCount]));
      Exit;
    end;
    CopyCount := Integer(ElemCount);
    Status := FApi^.GetTensorMutableData(AValue, Data);
    if Status <> nil then
    begin
      SetLastError(Format('GetTensorMutableData failed: %s', [TakeStatus(Status)]));
      Exit;
    end;
    case ElemType of
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
        begin
          AOutput.Kind := otkFloat;
          SetLength(AOutput.FloatData, CopyCount);
          if CopyCount > 0 then
            Move(Data^, AOutput.FloatData[0], NativeUInt(CopyCount) * SizeOf(Single));
        end;
      ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
        begin
          AOutput.Kind := otkInt64;
          SetLength(AOutput.Int64Data, CopyCount);
          if CopyCount > 0 then
            Move(Data^, AOutput.Int64Data[0], NativeUInt(CopyCount) * SizeOf(Int64));
        end;
      ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
        begin
          AOutput.Kind := otkUint8;
          SetLength(AOutput.Uint8Data, CopyCount);
          if CopyCount > 0 then
            Move(Data^, AOutput.Uint8Data[0], NativeUInt(CopyCount) * SizeOf(Byte));
        end;
    else
      SetLastError(Format('output "%s" has unsupported element type %d (only float, int64 and uint8 tensors are materialized)', [AName, ElemType]));
      Exit;
    end;
    Result := True;
  finally
    FApi^.ReleaseTensorTypeAndShapeInfo(Info);
  end;
end;


function TYutaniOnnxSession.RunFloat(const AInputData: TArray<Single>; const AInputShape: TArray<Int64>; out AOutputData: TArray<Single>; out AOutputShape: TArray<Int64>): Boolean;
var
  Input: TOnnxTensorInput;
  Outputs: TArray<TOnnxTensorOutput>;
begin
  Result := False;
  AOutputData := nil;
  AOutputShape := nil;
  if not GetAvailable then
    Exit;   // LastError already carries the setup reason
  if FInputCount <> 1 then
  begin
    SetLastError(Format('the model has %d inputs - use RunMulti (inputs: %s)', [FInputCount, string.Join(', ', FInputNames)]));
    Exit;
  end;
  if FOutputCount <> 1 then
  begin
    SetLastError(Format('the model has %d outputs - use RunMulti (outputs: %s)', [FOutputCount, string.Join(', ', FOutputNames)]));
    Exit;
  end;
  Input.Name := '';
  Input.Kind := otkFloat;
  Input.Shape := AInputShape;
  Input.FloatData := AInputData;
  Input.Int64Data := nil;
  Input.Uint8Data := nil;
  if not RunMulti([Input], Outputs) then
    Exit;
  if (Length(Outputs) <> 1) or (Outputs[0].Kind <> otkFloat) then
  begin
    if Length(Outputs) = 1 then
      SetLastError(Format('output "%s" is not a float tensor', [Outputs[0].Name]));
    Exit;
  end;
  AOutputData := Outputs[0].FloatData;
  AOutputShape := Outputs[0].Shape;
  Result := True;
end;


function TYutaniOnnxSession.RunMulti(const AInputs: TArray<TOnnxTensorInput>; out AOutputs: TArray<TOnnxTensorOutput>): Boolean;
var
  InNames: TArray<PAnsiChar>;
  InValues: TArray<POrtValue>;
  OutNames: TArray<PAnsiChar>;
  OutValues: TArray<POrtValue>;
  SlotOf: TArray<Integer>;
  Used: TArray<Boolean>;
  SavedExMask: TArithmeticExceptionMask;
  i, j, Idx: Integer;
  Status: POrtStatus;
begin
  Result := False;
  AOutputs := nil;
  if Length(AInputs) = 0 then
    raise EOnnxError.Create('RunMulti called with an empty input list');
  if not GetAvailable then
    Exit;   // LastError already carries the setup reason
  if Length(AInputs) > FInputCount then
    raise EOnnxError.CreateFmt('RunMulti received %d inputs but the model has %d inputs (%s)', [Length(AInputs), FInputCount, string.Join(', ', FInputNames)]);

  // Map inputs to session slots BEFORE taking the lock: unknown / duplicate
  // names and shape mismatches are programming errors and must not happen
  // under the critical section.
  SetLength(Used, FInputCount);
  SetLength(InNames, FInputCount);
  SetLength(InValues, FInputCount);
  SetLength(SlotOf, Length(AInputs));
  for i := 0 to FInputCount - 1 do
  begin
    Used[i] := False;
    InNames[i] := PAnsiChar(FInputNamesUtf8[i]);
    InValues[i] := nil;
  end;
  for j := 0 to High(AInputs) do
  begin
    if AInputs[j].Name = '' then
    begin
      // positional entry: fill the first slot that is still free
      Idx := 0;
      while (Idx < FInputCount) and Used[Idx] do
        Inc(Idx);
      if Idx >= FInputCount then
        raise EOnnxError.CreateFmt('more inputs supplied than the model has (model inputs: %s)', [string.Join(', ', FInputNames)]);
    end
    else
    begin
      Idx := -1;
      for i := 0 to FInputCount - 1 do
        if FInputNames[i] = AInputs[j].Name then
        begin
          Idx := i;
          Break;
        end;
      if Idx < 0 then
        raise EOnnxError.CreateFmt('unknown ONNX input name "%s" - the session expects: %s', [AInputs[j].Name, string.Join(', ', FInputNames)]);
    end;
    if Used[Idx] then
      raise EOnnxError.CreateFmt('input "%s" is supplied more than once', [FInputNames[Idx]]);
    Used[Idx] := True;
    SlotOf[j] := Idx;
  end;
  for i := 0 to FInputCount - 1 do
    if not Used[i] then
      raise EOnnxError.CreateFmt('missing value for input "%s" - every session input must be supplied (use Name = '''' for positional entries)', [FInputNames[i]]);

  EnterCriticalSection(FLock);
  try
    if (FSession = nil) or not Assigned(FApi) then
      Exit;
    SavedExMask := SetExceptionMask(exAllArithmeticExceptions);
    try
      SetLength(OutNames, FOutputCount);
      SetLength(OutValues, FOutputCount);
      for i := 0 to FOutputCount - 1 do
      begin
        OutNames[i] := PAnsiChar(FOutputNamesUtf8[i]);
        OutValues[i] := nil;   // nil slots: ORT allocates the outputs
      end;
      // CreateTensorWithDataAsOrtValue wraps (does not copy) the caller's
      // buffers, which stay alive because AInputs is held by the caller
      // for the duration of this call.
      for j := 0 to High(AInputs) do
        if not CreateInputValue(AInputs[j], InValues[SlotOf[j]]) then
          Exit;
      Status := FApi^.Run(FSession, nil, @InNames[0], @InValues[0], NativeUInt(FInputCount), @OutNames[0], NativeUInt(FOutputCount), @OutValues[0]);
      if Status <> nil then
      begin
        SetLastError(Format('Run failed: %s', [TakeStatus(Status)]));
        Exit;
      end;
      SetLength(AOutputs, FOutputCount);
      for i := 0 to FOutputCount - 1 do
        if not ExtractTensor(OutValues[i], FOutputNames[i], AOutputs[i]) then
        begin
          AOutputs := nil;
          Exit;
        end;
      Result := True;
    finally
      for i := 0 to High(InValues) do
        if InValues[i] <> nil then
        begin
          FApi^.ReleaseValue(InValues[i]);
          InValues[i] := nil;
        end;
      for i := 0 to High(OutValues) do
        if OutValues[i] <> nil then
        begin
          FApi^.ReleaseValue(OutValues[i]);
          OutValues[i] := nil;
        end;
      SetExceptionMask(SavedExMask);
    end;
  finally
    LeaveCriticalSection(FLock);
  end;
end;


procedure TYutaniOnnxSession.GetTensorNames(const ANames: TArray<string>; AList: TStrings);
var
  i: Integer;
begin
  if AList = nil then
    Exit;
  AList.BeginUpdate;
  try
    AList.Clear;
    for i := 0 to High(ANames) do
      AList.Add(ANames[i]);
  finally
    AList.EndUpdate;
  end;
end;

procedure TYutaniOnnxSession.GetInputNames(AList: TStrings);
begin
  GetTensorNames(FInputNames, AList);
end;

procedure TYutaniOnnxSession.GetOutputNames(AList: TStrings);
begin
  GetTensorNames(FOutputNames, AList);
end;

end.
