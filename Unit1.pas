unit Unit1;
(*==============================================================================*
 *  OnnxUniversalDemo - "Yutani ONNX Universal Model Tester"                     *
 *------------------------------------------------------------------------------*
 *  Self-contained VCL demo around Yutani.ONNX.pas. Load ANY .onnx model and
 *  inspect / benchmark / smoke-test it without writing code:
 *
 *    - Top bar  : model loading, DirectML toggle, intra-op threads, and a
 *                 status line (ONNX Runtime version, active backend, load
 *                 time).
 *    - Left     : model inspector tree with exact input / output names,
 *                 data types and shapes (dynamic dims shown as -1).
 *    - Tab 1    : universal dummy / benchmark run. Builds matching test
 *                 tensors for every model input (float / int64 / uint8),
 *                 replaces every dynamic dim (-1) with a configurable size,
 *                 runs a warmup pass plus N timed passes and reports
 *                 min / avg / max inference time plus output shapes and the
 *                 first output values.
 *    - Tab 2    : image test for vision models (Depth Anything, Selfie
 *                 Segmentation, YuNet, ...). Resizes a loaded PNG / JPG to
 *                 the model's H x W input, applies a selectable
 *                 normalization (0..1, -1..1, 0..255) and channel layout
 *                 (NCHW / NHWC), and renders spatial float outputs
 *                 (2D / 3D / 4D maps) as a grayscale preview bitmap.
 *    - Tab 3    : audio / signal test for chunked models (Silero VAD, ...).
 *                 Feeds a generated sine / noise signal or a loaded 16 kHz
 *                 mono WAV through the model chunk by chunk, feeds float
 *                 state tensors of matching shape back in (the Silero
 *                 pattern) and shows the scalar outputs per chunk.
 *
 *  Heuristics (documented where they apply):
 *    - dynamic dims (-1 / 0) are replaced by the configured size,
 *    - int64 scalar inputs receive the sample rate (Silero 'sr'),
 *    - float outputs whose shape matches a float state input of rank >= 2
 *      are fed back on the next audio chunk.
 *
 *  Zero dependencies beyond standard Delphi VCL units and Yutani.ONNX.pas.
 *==============================================================================*)

interface

{$POINTERMATH ON}


uses
  Winapi.Windows, Winapi.Messages, System.SysUtils, System.Variants,
  System.Classes, System.Diagnostics, System.Math,
  Vcl.Graphics, Vcl.Controls, Vcl.Forms, Vcl.Dialogs, Vcl.StdCtrls,
  Vcl.ExtCtrls, Vcl.ComCtrls, Vcl.Samples.Spin,
  Vcl.Imaging.pngimage, Vcl.Imaging.jpeg, Yutani.ONNX;

const
  // Allocation cap per generated benchmark tensor (protects against a
  // huge dynamic-dim size producing an out-of-memory allocation).
  MAX_TENSOR_BYTES = 256 * 1024 * 1024;
  // Number of output values shown per output tensor.
  PREVIEW_VALUES = 32;
  // Cap for the audio chunk loop (a long WAV at a small chunk size would
  // otherwise spin the UI for minutes).
  MAX_AUDIO_CHUNKS = 2000;
  AUDIO_SR_DEFAULT = 16000;

type
  TForm1 = class(TForm)
    pnlTop: TPanel;
    pnlTopBtns: TPanel;
    btnLoadModel: TButton;
    chkGPU: TCheckBox;
    lblThreads: TLabel;
    seThreads: TSpinEdit;
    lblStatus: TLabel;
    pnlLeft: TPanel;
    lblInspector: TLabel;
    tvModel: TTreeView;
    splMain: TSplitter;
    pnlRight: TPanel;
    pcTest: TPageControl;
    tsBench: TTabSheet;
    pnlBenchTop: TPanel;
    lblDyn: TLabel;
    seDyn: TSpinEdit;
    lblIter: TLabel;
    seIter: TSpinEdit;
    btnBenchmark: TButton;
    mmoBench: TMemo;
    tsImage: TTabSheet;
    pnlImgSrc: TPanel;
    btnLoadImage: TButton;
    lblInPreview: TLabel;
    imgPreview: TImage;
    splImg1: TSplitter;
    pnlImgBody: TPanel;
    pnlImgCtl: TPanel;
    rgNorm: TRadioGroup;
    rgLayout: TRadioGroup;
    pnlImgRun: TPanel;
    btnRunImage: TButton;
    lblImgInfo: TLabel;
    lblOutPreview: TLabel;
    imgOutput: TImage;
    splImg2: TSplitter;
    mmoImage: TMemo;
    tsAudio: TTabSheet;
    pnlAudioTop: TPanel;
    btnGenSignal: TButton;
    btnLoadWav: TButton;
    lblChunk: TLabel;
    seChunk: TSpinEdit;
    btnRunAudio: TButton;
    lblAudioInfo: TLabel;
    mmoAudio: TMemo;
    dlgOpenModel: TOpenDialog;
    dlgOpenImage: TOpenDialog;
    dlgOpenWav: TOpenDialog;
    procedure FormCreate(Sender: TObject);
    procedure FormDestroy(Sender: TObject);
    procedure btnLoadModelClick(Sender: TObject);
    procedure btnBenchmarkClick(Sender: TObject);
    procedure btnLoadImageClick(Sender: TObject);
    procedure btnRunImageClick(Sender: TObject);
    procedure btnGenSignalClick(Sender: TObject);
    procedure btnLoadWavClick(Sender: TObject);
    procedure btnRunAudioClick(Sender: TObject);
  private
    FSession: TYutaniOnnxSession;   // active model session (nil = none)
    FSourceImage: TBitmap;          // loaded picture as 32-bit bitmap
    FAudio: TArray<Single>;         // mono audio signal for the audio tab
    FSampleRate: Integer;           // sample rate of FAudio (Hz)

    function BackendText: string;
    procedure Busy(AOn: Boolean);
    function DescForInfo(const AInfo: TOnnxTensorInfo): string;
    function ElemCountOf(const AShape: TArray<Int64>): Int64;
    function ElemTypeToStr(AElemType: Integer): string;
    procedure FillModelTree;
    function FirstInputOfKind(AKind: TOnnxTensorKind; AMinRank, AMaxRank: Integer): Integer;
    function ImageToTensor(const AInfo: TOnnxTensorInfo; out AInput: TOnnxTensorInput; out AErr: string): Boolean;
    function KindToStr(AKind: TOnnxTensorKind): string;
    procedure LogOutputs(const AMemo: TMemo; const AOutputs: TArray<TOnnxTensorOutput>; AMaxValues: Integer);
    function MakeTestInput(const AInfo: TOnnxTensorInfo; const AResolved: TArray<Int64>; out AInput: TOnnxTensorInput): Boolean;
    function ModelReady: Boolean;
    procedure RenderImageOutputs(const AOutputs: TArray<TOnnxTensorOutput>);
    function RenderSpatialToGray(const AOut: TOnnxTensorOutput): TBitmap;
    function ResolveShape(const AShape: TArray<Int64>; ADynSize: Int64): TArray<Int64>;
    function ShapeToStr(const AShape: TArray<Int64>): string;
    procedure UpdateStatus(const AMsg: string; AIsError: Boolean = False);
  end;

var
  Form1: TForm1;

implementation

{$R *.dfm}

type
  // Minimal 'fmt ' chunk layout of a RIFF/WAVE file (PCM and IEEE float).
  TWavFmtHeader = packed record
    Tag: Word;         // 1 = PCM, 3 = IEEE float
    Channels: Word;
    Rate: Cardinal;
    AvgBytesPerSec: Cardinal;
    BlockAlign: Word;
    BitsPerSample: Word;
  end;

// =============================================================================
// Small helpers (status line, formatting, model tree)
// =============================================================================

procedure TForm1.UpdateStatus(const AMsg: string; AIsError: Boolean);
begin
  lblStatus.Caption := '  ' + AMsg;
  if AIsError then
    lblStatus.Font.Color := clRed
  else
    lblStatus.Font.Color := clWindowText;
end;

procedure TForm1.Busy(AOn: Boolean);
begin
  // Long operations run synchronously on the UI thread; the actions are
  // disabled so ProcessMessages in progress loops cannot re-enter them.
  if AOn then
    Screen.Cursor := crHourGlass
  else
    Screen.Cursor := crDefault;
  btnLoadModel.Enabled := not AOn;
  btnBenchmark.Enabled := not AOn;
  btnLoadImage.Enabled := not AOn;
  btnRunImage.Enabled := not AOn;
  btnGenSignal.Enabled := not AOn;
  btnLoadWav.Enabled := not AOn;
  btnRunAudio.Enabled := not AOn;
end;

function TForm1.ModelReady: Boolean;
begin
  Result := Assigned(FSession) and FSession.Available;
  if not Result then
    UpdateStatus('Load a working .onnx model first (top bar).', True);
end;

function TForm1.BackendText: string;
begin
  if Assigned(FSession) and FSession.UsingGPU then
    Result := 'GPU DirectML'
  else
    Result := 'CPU Fallback';
end;

function TForm1.KindToStr(AKind: TOnnxTensorKind): string;
begin
  case AKind of
    otkFloat: Result := 'Float32';
    otkInt64: Result := 'Int64';
  else
    Result := 'Uint8';
  end;
end;

function TForm1.ElemTypeToStr(AElemType: Integer): string;
begin
  // ONNXTensorElementDataType values (1 = Float32 ... 16 = BFloat16).
  case AElemType of
    1: Result := 'Float32';
    2: Result := 'Uint8';
    3: Result := 'Int8';
    4: Result := 'Uint16';
    5: Result := 'Int16';
    6: Result := 'Int32';
    7: Result := 'Int64';
    8: Result := 'String';
    9: Result := 'Bool';
    10: Result := 'Float16';
    11: Result := 'Float64';
    12: Result := 'Uint32';
    13: Result := 'Uint64';
    14: Result := 'Complex64';
    15: Result := 'Complex128';
    16: Result := 'BFloat16';
  else
    Result := Format('type %d', [AElemType]);
  end;
end;

function TForm1.DescForInfo(const AInfo: TOnnxTensorInfo): string;
begin
  if AInfo.ElementType = 0 then
    // non-tensor IO (map / sequence): Yutani.ONNX reports ElementType = 0
    Result := 'non-tensor'
  else
    Result := ElemTypeToStr(AInfo.ElementType);
  if not AInfo.IsSupportedKind then
    Result := Result + ' (not materialized)';
end;

function TForm1.ShapeToStr(const AShape: TArray<Int64>): string;
var
  i: Integer;
begin
  Result := '';
  for i := 0 to High(AShape) do
  begin
    if Result <> '' then
      Result := Result + ', ';
    Result := Result + IntToStr(AShape[i]);
  end;
  Result := '[' + Result + ']';
end;

function TForm1.ResolveShape(const AShape: TArray<Int64>; ADynSize: Int64): TArray<Int64>;
var
  i: Integer;
begin
  // Replace every dynamic dim (-1 / 0) with the requested size.
  Result := Copy(AShape, 0, Length(AShape));
  for i := 0 to High(Result) do
    if Result[i] <= 0 then
      Result[i] := ADynSize;
end;

function TForm1.ElemCountOf(const AShape: TArray<Int64>): Int64;
var
  i: Integer;
begin
  Result := 1;
  for i := 0 to High(AShape) do
    Result := Result * AShape[i];
  if Result < 0 then
    Result := 0;   // Int64 overflow wrap: treated as an invalid shape
end;

procedure TForm1.FillModelTree;
var
  i: Integer;
  NodeInputs, NodeOutputs: TTreeNode;
begin
  tvModel.Items.Clear;
  if FSession = nil then
    Exit;
  NodeInputs := tvModel.Items.Add(nil, Format('Inputs (%d)', [FSession.InputCount]));
  for i := 0 to FSession.InputCount - 1 do
    tvModel.Items.AddChild(NodeInputs, Format('%s : %s %s',
      [FSession.InputInfos[i].Name, DescForInfo(FSession.InputInfos[i]), ShapeToStr(FSession.InputInfos[i].Shape)]));
  NodeInputs.Expand(False);
  NodeOutputs := tvModel.Items.Add(nil, Format('Outputs (%d)', [FSession.OutputCount]));
  for i := 0 to FSession.OutputCount - 1 do
    tvModel.Items.AddChild(NodeOutputs, Format('%s : %s %s',
      [FSession.OutputInfos[i].Name, DescForInfo(FSession.OutputInfos[i]), ShapeToStr(FSession.OutputInfos[i].Shape)]));
  NodeOutputs.Expand(False);
end;

function TForm1.FirstInputOfKind(AKind: TOnnxTensorKind; AMinRank, AMaxRank: Integer): Integer;
var
  i: Integer;
begin
  // First session input of the requested kind and tensor rank (3 = CHW/HWC,
  // 4 = NCHW/NHWC, ...). -1 when nothing matches.
  Result := -1;
  if FSession = nil then
    Exit;
  for i := 0 to FSession.InputCount - 1 do
    if FSession.InputInfos[i].IsSupportedKind
      and (FSession.InputInfos[i].Kind = AKind)
      and (Length(FSession.InputInfos[i].Shape) >= AMinRank)
      and (Length(FSession.InputInfos[i].Shape) <= AMaxRank) then
      Exit(i);
end;

procedure TForm1.LogOutputs(const AMemo: TMemo; const AOutputs: TArray<TOnnxTensorOutput>; AMaxValues: Integer);
var
  i, j, N: Integer;
  S, V: string;
begin
  for i := 0 to High(AOutputs) do
  begin
    AMemo.Lines.Add(Format('output "%s": %s %s (%d values)',
      [AOutputs[i].Name, KindToStr(AOutputs[i].Kind), ShapeToStr(AOutputs[i].Shape), ElemCountOf(AOutputs[i].Shape)]));
    N := AMaxValues;
    case AOutputs[i].Kind of
      otkFloat: N := Min(N, Length(AOutputs[i].FloatData));
      otkInt64: N := Min(N, Length(AOutputs[i].Int64Data));
      otkUint8: N := Min(N, Length(AOutputs[i].Uint8Data));
    end;
    S := '';
    for j := 0 to N - 1 do
    begin
      case AOutputs[i].Kind of
        otkFloat: V := Format('%g', [AOutputs[i].FloatData[j]]);
        otkInt64: V := IntToStr(AOutputs[i].Int64Data[j]);
      else
        V := IntToStr(AOutputs[i].Uint8Data[j]);
      end;
      if S <> '' then
        S := S + ', ';
      S := S + V;
    end;
    if S = '' then
      S := '(none)';
    AMemo.Lines.Add('  first values: ' + S);
  end;
end;

// =============================================================================
// Test tensor generation (Tab 1) and output rendering (Tab 2)
// =============================================================================

function TForm1.MakeTestInput(const AInfo: TOnnxTensorInfo; const AResolved: TArray<Int64>; out AInput: TOnnxTensorInput): Boolean;
var
  Count: Int64;
  i: Integer;
  NumBytes: Int64;
begin
  // Fill one TOnnxTensorInput with small deterministic-ish test values that
  // match the model input's element kind and (dynamic-resolved) shape.
  Result := False;
  AInput := Default(TOnnxTensorInput);
  AInput.Name := AInfo.Name;
  AInput.Kind := AInfo.Kind;
  AInput.Shape := Copy(AResolved, 0, Length(AResolved));
  Count := ElemCountOf(AResolved);
  if (Count <= 0) or (Count > MaxInt) then
  begin
    UpdateStatus(Format('Input "%s": invalid element count %d - reduce the dynamic dim size.', [AInfo.Name, Count]), True);
    Exit;
  end;
  case AInfo.Kind of
    otkFloat: NumBytes := Count * SizeOf(Single);
    otkInt64: NumBytes := Count * SizeOf(Int64);
  else
    NumBytes := Count * SizeOf(Byte);
  end;
  if NumBytes > MAX_TENSOR_BYTES then
  begin
    UpdateStatus(Format('Input "%s" would need %d MB - reduce the dynamic dim size.', [AInfo.Name, NumBytes div (1024 * 1024)]), True);
    Exit;
  end;
  case AInfo.Kind of
    otkFloat:
      begin
        SetLength(AInput.FloatData, Integer(Count));
        for i := 0 to Integer(Count) - 1 do
          AInput.FloatData[i] := (Random(2001) - 1000) * 0.001;   // ~[-1 .. 1]
      end;
    otkInt64:
      begin
        SetLength(AInput.Int64Data, Integer(Count));
        for i := 0 to Integer(Count) - 1 do
          AInput.Int64Data[i] := i mod 512;
      end;
    otkUint8:
      begin
        SetLength(AInput.Uint8Data, Integer(Count));
        for i := 0 to Integer(Count) - 1 do
          AInput.Uint8Data[i] := Byte(i mod 256);
      end;
  end;
  Result := True;
end;

function TForm1.RenderSpatialToGray(const AOut: TOnnxTensorOutput): TBitmap;
var
  C, H, N, W, x, y, cx, Ofs: Integer;
  MinV, MaxV, Range, Gray, Sum: Single;
  Plane: TArray<Single>;
  Row: PCardinal;
  Bmp: TBitmap;
  S: TArray<Int64>;
  LayoutNCHW: Boolean;
begin
  // Renders a float output whose shape looks spatial as a grayscale bitmap:
  //   rank 2        -> [H, W]
  //   rank 3        -> [C, H, W] when the first dim is small (<= 4),
  //                    otherwise [H, W, C]
  //   rank 4        -> [N, H, W, C] when the last dim is small (<= 4) and the
  //                    second dim is larger, otherwise [N, C, H, W]
  //                    (batch 0 is rendered)
  // Multi-channel maps are averaged per pixel; min / max normalization maps
  // the result to 0..255. Returns nil when the shape does not look spatial.
  Result := nil;
  if AOut.Kind <> otkFloat then
    Exit;
  S := AOut.Shape;
  N := 0;
  C := 1;
  H := 0;
  W := 0;
  LayoutNCHW := True;
  case Length(S) of
    2:
      begin
        H := S[0];
        W := S[1];
        C := 1;
        LayoutNCHW := True;
      end;
    3:
      if (S[0] > 0) and (S[0] <= 4) then
      begin
        C := S[0];
        H := S[1];
        W := S[2];
        LayoutNCHW := True;   // CHW
      end
      else
      begin
        H := S[0];
        W := S[1];
        C := S[2];
        LayoutNCHW := False;  // HWC
      end;
    4:
      if (S[3] > 0) and (S[3] <= 4) and (S[1] > S[3]) then
      begin
        N := S[0];
        H := S[1];
        W := S[2];
        C := S[3];
        LayoutNCHW := False;  // NHWC
      end
      else
      begin
        N := S[0];
        C := S[1];
        H := S[2];
        W := S[3];
        LayoutNCHW := True;   // NCHW
      end;
  else
    Exit;
  end;
  if (H <= 0) or (W <= 0) or (C <= 0) or (H > 32768) or (W > 32768) or (C > 1024) then
    Exit;
  if ElemCountOf(S) <> Int64(H) * Int64(W) * Int64(C) then
    Exit;
  if Int64(Length(AOut.FloatData)) < Int64(H) * Int64(W) * Int64(C) then
    Exit;
  // First pass: average the channels per pixel and find the min / max.
  SetLength(Plane, H * W);
  MinV := Single.MaxValue;
  MaxV := Single.MinValue;
  for y := 0 to H - 1 do
    for x := 0 to W - 1 do
    begin
      Sum := 0;
      for cx := 0 to C - 1 do
      begin
        if LayoutNCHW then
          Ofs := cx * H * W + y * W + x          // NCHW / CHW, batch 0
        else
          Ofs := (y * W + x) * C + cx;           // NHWC / HWC, batch 0
        Sum := Sum + AOut.FloatData[Ofs];
      end;
      Sum := Sum / C;
      Plane[y * W + x] := Sum;
      if Sum < MinV then
        MinV := Sum;
      if Sum > MaxV then
        MaxV := Sum;
    end;
  Range := MaxV - MinV;
  // Second pass: paint the normalized map as a grayscale bitmap.
  Bmp := TBitmap.Create;
  try
    Bmp.SetSize(W, H);
    Bmp.PixelFormat := pf32bit;
    for y := 0 to H - 1 do
    begin
      Row := Bmp.ScanLine[y];
      for x := 0 to W - 1 do
      begin
        if Range > 0 then
          Gray := (Plane[y * W + x] - MinV) / Range * 255
        else
          Gray := 128;
        if Gray < 0 then
          Gray := 0;
        if Gray > 255 then
          Gray := 255;
        Row[x] := Trunc(Gray) or (Trunc(Gray) shl 8) or (Trunc(Gray) shl 16);
      end;
    end;
    Result := TBitmap.Create;
    Result.Assign(Bmp);
  finally
    Bmp.Free;
  end;
end;

procedure TForm1.RenderImageOutputs(const AOutputs: TArray<TOnnxTensorOutput>);
var
  i: Integer;
  Bmp: TBitmap;
  Done: Boolean;
begin
  // Renders the first spatial float output as grayscale preview.
  Done := False;
  for i := 0 to High(AOutputs) do
  begin
    Bmp := RenderSpatialToGray(AOutputs[i]);
    if Bmp <> nil then
    begin
      imgOutput.Picture.Assign(Bmp);
      Bmp.Free;
      mmoImage.Lines.Add(Format('Rendered "%s" as grayscale preview (min/max normalized).', [AOutputs[i].Name]));
      Done := True;
      Break;
    end;
  end;
  if not Done then
    mmoImage.Lines.Add('(no spatial float output found for a grayscale preview - see the values above)');
end;

// =============================================================================
// Image -> float tensor conversion (Tab 2)
// =============================================================================

function TForm1.ImageToTensor(const AInfo: TOnnxTensorInfo; out AInput: TOnnxTensorInput; out AErr: string): Boolean;
var
  Bmp: TBitmap;
  x, y, cx, N, C, H, W, Ofs, Rank: Integer;
  R, G, B: Integer;
  RF, GF, BF, Gray, V, Chan0, Chan1, Chan2: Single;
  Row: PCardinal;
begin
  // Resizes FSourceImage to the model input's H x W and converts it to a
  // float tensor using the normalization and channel layout radio groups.
  // Dynamic dims (-1 / 0) fall back to the loaded image's own size.
  Result := False;
  AInput := Default(TOnnxTensorInput);
  AInput.Name := AInfo.Name;
  AInput.Kind := otkFloat;
  Rank := Length(AInfo.Shape);
  if rgLayout.ItemIndex = 0 then   // NCHW (or CHW for rank-3 inputs)
  begin
    if Rank = 4 then
    begin
      N := AInfo.Shape[0];
      C := AInfo.Shape[1];
      H := AInfo.Shape[2];
      W := AInfo.Shape[3];
    end
    else
    begin
      N := 1;
      C := AInfo.Shape[0];
      H := AInfo.Shape[1];
      W := AInfo.Shape[2];
    end;
  end
  else                             // NHWC (or HWC for rank-3 inputs)
  begin
    if Rank = 4 then
    begin
      N := AInfo.Shape[0];
      H := AInfo.Shape[1];
      W := AInfo.Shape[2];
      C := AInfo.Shape[3];
    end
    else
    begin
      N := 1;
      H := AInfo.Shape[0];
      W := AInfo.Shape[1];
      C := AInfo.Shape[2];
    end;
  end;
  if N <= 0 then
    N := 1;
  if C <= 0 then
    C := 3;
  if H <= 0 then
    H := FSourceImage.Height;
  if W <= 0 then
    W := FSourceImage.Width;
  if (H <= 0) or (W <= 0) or (H > 8192) or (W > 8192) or (C < 1) or (C > 16) then
  begin
    AErr := Format('implausible image input dims C=%d H=%d W=%d', [C, H, W]);
    Exit;
  end;
  // Smooth-resize the source image to the model's H x W, then read it back
  // scanline by scanline.
  Bmp := TBitmap.Create;
  try
    Bmp.SetSize(W, H);
    Bmp.PixelFormat := pf32bit;
    SetStretchBltMode(Bmp.Canvas.Handle, HALFTONE);
    SetBrushOrgEx(Bmp.Canvas.Handle, 0, 0, nil);
    Bmp.Canvas.StretchDraw(Rect(0, 0, W, H), FSourceImage);
    SetLength(AInput.FloatData, C * H * W);
    for y := 0 to H - 1 do
    begin
      Row := Bmp.ScanLine[y];
      for x := 0 to W - 1 do
      begin
        R := (Cardinal(Row[x]) shr 16) and $FF;   // 32-bit DIB: $00RRGGBB
        G := (Cardinal(Row[x]) shr 8) and $FF;
        B := Cardinal(Row[x]) and $FF;
        case rgNorm.ItemIndex of
          0:
            begin
              RF := R / 255.0;                    // 0..1
              GF := G / 255.0;
              BF := B / 255.0;
            end;
          1:
            begin
              RF := R / 127.5 - 1.0;              // -1..1
              GF := G / 127.5 - 1.0;
              BF := B / 127.5 - 1.0;
            end;
        else
          begin
            RF := R;                              // 0..255 raw
            GF := G;
            BF := B;
          end;
        end;
        if C >= 3 then
        begin
          Chan0 := RF;
          Chan1 := GF;
          Chan2 := BF;
        end
        else
        begin
          Gray := 0.299 * RF + 0.587 * GF + 0.114 * BF;   // 1-2 channels: luminance
          Chan0 := Gray;
          Chan1 := 0;
          Chan2 := 0;
        end;
        for cx := 0 to C - 1 do
        begin
          case cx of
            0: V := Chan0;
            1: V := Chan1;
            2: V := Chan2;
          else
            V := 0;   // extra channels (e.g. a 4th) stay zero
          end;
          if rgLayout.ItemIndex = 0 then
            Ofs := cx * H * W + y * W + x          // NCHW, batch 0
          else
            Ofs := (y * W + x) * C + cx;           // NHWC, batch 0
          AInput.FloatData[Ofs] := V;
        end;
      end;
    end;
  finally
    Bmp.Free;
  end;
  // Materialized tensor shape (batch resolved to 1)
  SetLength(AInput.Shape, Rank);
  if Rank = 4 then
  begin
    if rgLayout.ItemIndex = 0 then
    begin
      AInput.Shape[0] := 1;
      AInput.Shape[1] := C;
      AInput.Shape[2] := H;
      AInput.Shape[3] := W;
    end
    else
    begin
      AInput.Shape[0] := 1;
      AInput.Shape[1] := H;
      AInput.Shape[2] := W;
      AInput.Shape[3] := C;
    end;
  end
  else
  begin
    if rgLayout.ItemIndex = 0 then
    begin
      AInput.Shape[0] := C;
      AInput.Shape[1] := H;
      AInput.Shape[2] := W;
    end
    else
    begin
      AInput.Shape[0] := H;
      AInput.Shape[1] := W;
      AInput.Shape[2] := C;
    end;
  end;
  AErr := '';
  Result := True;
end;

// =============================================================================
// Form lifecycle
// =============================================================================

procedure TForm1.FormCreate(Sender: TObject);
begin
  Randomize;
  FSampleRate := AUDIO_SR_DEFAULT;
  lblAudioInfo.Caption := '-';
  lblImgInfo.Caption := ' Expected input: - (load a model)';
  if OnnxLibraryAvailable then
    UpdateStatus(Format('onnxruntime.dll %s ready - load a .onnx model to begin.', [OnnxLibraryVersion]))
  else
    UpdateStatus(Format('onnxruntime.dll not available: %s', [OnnxLibraryStatus]), True);
end;

procedure TForm1.FormDestroy(Sender: TObject);
begin
  FreeAndNil(FSession);
  FreeAndNil(FSourceImage);
end;

// =============================================================================
// Top bar: model loading
// =============================================================================

procedure TForm1.btnLoadModelClick(Sender: TObject);
var
  i: Integer;
  Sw: TStopwatch;
begin
  if not dlgOpenModel.Execute then
    Exit;
  Busy(True);
  try
    UpdateStatus(Format('Loading "%s" ...', [ExtractFileName(dlgOpenModel.FileName)]));
    Application.ProcessMessages;
    FreeAndNil(FSession);
    tvModel.Items.Clear;
    Sw := TStopwatch.StartNew;
    FSession := TYutaniOnnxSession.Create(dlgOpenModel.FileName, chkGPU.Checked, seThreads.Value);
    Sw.Stop;
    if not FSession.Available then
    begin
      UpdateStatus(Format('Load failed: %s', [FSession.LastError]), True);
      mmoBench.Lines.Clear;
      mmoBench.Lines.Add('Model load failed: ' + FSession.LastError);
    end
    else
    begin
      FillModelTree;
      lblImgInfo.Caption := ' Expected input: -';
      i := FirstInputOfKind(otkFloat, 3, 4);
      if i >= 0 then
        lblImgInfo.Caption := Format(' Expected input: %s %s',
          [FSession.InputInfos[i].Name, ShapeToStr(FSession.InputInfos[i].Shape)]);
      mmoBench.Lines.Clear;
      mmoBench.Lines.Add(Format('Model: %s', [FSession.ModelPath]));
      mmoBench.Lines.Add(Format('Inputs: %s', [string.Join(', ', FSession.InputNames)]));
      mmoBench.Lines.Add(Format('Outputs: %s', [string.Join(', ', FSession.OutputNames)]));
      UpdateStatus(Format('ONNX Runtime %s | %s | load %d ms | "%s" (%d in / %d out)',
        [OnnxLibraryVersion, BackendText, Sw.Elapsed.Milliseconds,
         ExtractFileName(FSession.ModelPath), FSession.InputCount, FSession.OutputCount]));
    end;
  finally
    Busy(False);
  end;
end;

// =============================================================================
// Tab 1: universal dummy / benchmark run
// =============================================================================

procedure TForm1.btnBenchmarkClick(Sender: TObject);
var
  i, N: Integer;
  Inputs: TArray<TOnnxTensorInput>;
  Outputs: TArray<TOnnxTensorOutput>;
  RShape: TArray<Int64>;
  Times: TArray<Double>;
  Sw: TStopwatch;
  TMin, TMax, TSum, TAvg: Double;
begin
  if not ModelReady then
    Exit;
  Busy(True);
  try
    mmoBench.Lines.Add(Format('=== Benchmark: %d iterations, dynamic dim = %d ===', [seIter.Value, seDyn.Value]));
    // Allocate matching test tensors for every session input.
    SetLength(Inputs, FSession.InputCount);
    for i := 0 to FSession.InputCount - 1 do
    begin
      if not FSession.InputInfos[i].IsSupportedKind then
      begin
        UpdateStatus(Format('Input "%s" cannot be materialized (%s) - the benchmark needs fillable tensors.',
          [FSession.InputInfos[i].Name, DescForInfo(FSession.InputInfos[i])]), True);
        Exit;
      end;
      RShape := ResolveShape(FSession.InputInfos[i].Shape, seDyn.Value);
      if not MakeTestInput(FSession.InputInfos[i], RShape, Inputs[i]) then
        Exit;
      mmoBench.Lines.Add(Format('input "%s": %s %s',
        [Inputs[i].Name, KindToStr(Inputs[i].Kind), ShapeToStr(Inputs[i].Shape)]));
    end;
    // Warmup pass (not timed) - triggers graph optimization / allocations.
    UpdateStatus('Warmup run ...');
    Application.ProcessMessages;
    if not FSession.RunMulti(Inputs, Outputs) then
    begin
      UpdateStatus(Format('Warmup failed: %s', [FSession.LastError]), True);
      mmoBench.Lines.Add('Warmup failed: ' + FSession.LastError);
      Exit;
    end;
    // Timed passes.
    N := seIter.Value;
    SetLength(Times, N);
    for i := 0 to N - 1 do
    begin
      Sw := TStopwatch.StartNew;
      if not FSession.RunMulti(Inputs, Outputs) then
      begin
        UpdateStatus(Format('Run %d failed: %s', [i + 1, FSession.LastError]), True);
        mmoBench.Lines.Add(Format('Run %d failed: %s', [i + 1, FSession.LastError]));
        Exit;
      end;
      Sw.Stop;
      Times[i] := Sw.Elapsed.TotalMilliseconds;
      UpdateStatus(Format('Iteration %d / %d (%s ms) ...', [i + 1, N, FormatFloat('0.000', Times[i])]));
      Application.ProcessMessages;
    end;
    TMin := Times[0];
    TMax := Times[0];
    TSum := 0;
    for i := 0 to N - 1 do
    begin
      if Times[i] < TMin then
        TMin := Times[i];
      if Times[i] > TMax then
        TMax := Times[i];
      TSum := TSum + Times[i];
    end;
    TAvg := TSum / N;
    mmoBench.Lines.Add(Format('Timing (ms): min %s | avg %s | max %s',
      [FormatFloat('0.000', TMin), FormatFloat('0.000', TAvg), FormatFloat('0.000', TMax)]));
    mmoBench.Lines.Add(Format('Throughput: %s runs/s', [FormatFloat('0.0', 1000.0 / TAvg)]));
    LogOutputs(mmoBench, Outputs, PREVIEW_VALUES);
    UpdateStatus(Format('%s | benchmark done: avg %s ms over %d runs',
      [BackendText, FormatFloat('0.000', TAvg), N]));
  finally
    Busy(False);
  end;
end;

// =============================================================================
// Tab 2: image input test
// =============================================================================

procedure TForm1.btnLoadImageClick(Sender: TObject);
var
  Pic: TPicture;
begin
  if not dlgOpenImage.Execute then
    Exit;
  Pic := TPicture.Create;
  try
    try
      Pic.LoadFromFile(dlgOpenImage.FileName);   // PNG / JPG / BMP via the registered TGraphic classes
    except
      on E: Exception do
      begin
        UpdateStatus('Image load failed: ' + E.Message, True);
        Exit;
      end;
    end;
    if FSourceImage = nil then
      FSourceImage := TBitmap.Create;
    FSourceImage.Assign(Pic.Graphic);
    FSourceImage.PixelFormat := pf32bit;
  finally
    Pic.Free;
  end;
  imgPreview.Picture.Assign(FSourceImage);
  lblInPreview.Caption := Format(' Input: %s (%d x %d px)',
    [ExtractFileName(dlgOpenImage.FileName), FSourceImage.Width, FSourceImage.Height]);
  UpdateStatus(Format('Image loaded: %d x %d px - "Run on Image" feeds it to the model.',
    [FSourceImage.Width, FSourceImage.Height]));
end;

procedure TForm1.btnRunImageClick(Sender: TObject);
var
  Idx: Integer;
  Inputs: TArray<TOnnxTensorInput>;
  Outputs: TArray<TOnnxTensorOutput>;
  Sw: TStopwatch;
  Err: string;
begin
  if not ModelReady then
    Exit;
  if FSourceImage = nil then
  begin
    UpdateStatus('Load an image first (button on the left).', True);
    Exit;
  end;
  Idx := FirstInputOfKind(otkFloat, 3, 4);   // CHW / HWC / NCHW / NHWC
  if Idx < 0 then
  begin
    UpdateStatus('The model has no float image input (rank 3/4 tensor) for the image test.', True);
    Exit;
  end;
  Busy(True);
  try
    SetLength(Inputs, 1);
    if not ImageToTensor(FSession.InputInfos[Idx], Inputs[0], Err) then
    begin
      UpdateStatus(Format('Image conversion failed: %s', [Err]), True);
      Exit;
    end;
    mmoImage.Lines.Add(Format('=== Image run: %d x %d px -> input "%s" %s ===',
      [FSourceImage.Width, FSourceImage.Height, Inputs[0].Name, ShapeToStr(Inputs[0].Shape)]));
    UpdateStatus('Running image inference ...');
    Application.ProcessMessages;
    Sw := TStopwatch.StartNew;
    if not FSession.RunMulti(Inputs, Outputs) then
    begin
      UpdateStatus(Format('Inference failed: %s', [FSession.LastError]), True);
      mmoImage.Lines.Add('Inference failed: ' + FSession.LastError);
      Exit;
    end;
    Sw.Stop;
    mmoImage.Lines.Add(Format('Inference time: %s ms', [FormatFloat('0.000', Sw.Elapsed.TotalMilliseconds)]));
    LogOutputs(mmoImage, Outputs, PREVIEW_VALUES);
    RenderImageOutputs(Outputs);
    UpdateStatus(Format('%s | image inference done in %s ms',
      [BackendText, FormatFloat('0.000', Sw.Elapsed.TotalMilliseconds)]));
  finally
    Busy(False);
  end;
end;

// =============================================================================
// Tab 3: audio / signal test
// =============================================================================

procedure TForm1.btnGenSignalClick(Sender: TObject);
var
  i, N: Integer;
  T: Double;
begin
  // One second of audio: 0.5 s of a 440 Hz tone with noise (speech-like for
  // VAD models), then 0.5 s of near-silence.
  FSampleRate := AUDIO_SR_DEFAULT;
  N := FSampleRate;
  SetLength(FAudio, N);
  for i := 0 to N - 1 do
  begin
    T := i / FSampleRate;
    if T < 0.5 then
      FAudio[i] := 0.6 * Sin(2 * Pi * 440.0 * T) + (Random - 0.5) * 0.02
    else
      FAudio[i] := (Random - 0.5) * 0.004;
  end;
  lblAudioInfo.Caption := Format('Test signal: 1.00 s @ %d Hz (0.5 s 440 Hz tone + noise, then near-silence)', [FSampleRate]);
  UpdateStatus(Format('Test signal generated: %d samples @ %d Hz.', [N, FSampleRate]));
end;

procedure TForm1.btnLoadWavClick(Sender: TObject);
var
  Fs: TFileStream;
  Sig: string;
  ChunkSize: Cardinal;
  FmtSize, ReadLen, Skip: Cardinal;
  Fmt: TWavFmtHeader;
  Bytes: TBytes;
  DataBytes, i, c, N, Chan, FrameBytes: Integer;
  S: Single;
  Ok: Boolean;
  FmtFound: Boolean;

  function ReadName: string;
  var
    B: TBytes;
  begin
    SetLength(B, 4);
    if Fs.Read(B[0], 4) <> 4 then
      Exit('');
    Result := Chr(B[0]) + Chr(B[1]) + Chr(B[2]) + Chr(B[3]);
  end;

begin
  if not dlgOpenWav.Execute then
    Exit;
  Ok := False;
  FmtFound := False;
  DataBytes := 0;
  Bytes := nil;
  Chan := 1;
  Fs := TFileStream.Create(dlgOpenWav.FileName, fmOpenRead or fmShareDenyWrite);
  try
    try
      Sig := ReadName;
      if Sig <> 'RIFF' then
        raise Exception.Create('not a RIFF file');
      Fs.Seek(4, soCurrent);   // RIFF chunk size (ignored)
      Sig := ReadName;
      if Sig <> 'WAVE' then
        raise Exception.Create('not a WAVE file');
      // Walk the chunk list; keep 'fmt ' and 'data', skip the rest.
      while Fs.Position + 8 <= Fs.Size do
      begin
        Sig := ReadName;
        Fs.Read(ChunkSize, 4);
        if Sig = 'fmt ' then
        begin
          FmtSize := ChunkSize;
          FillChar(Fmt, SizeOf(Fmt), 0);
          ReadLen := FmtSize;
          if ReadLen > SizeOf(Fmt) then
            ReadLen := SizeOf(Fmt);
          Fs.Read(Fmt, ReadLen);
          Skip := FmtSize - ReadLen;
          if FmtSize mod 2 = 1 then
            Inc(Skip);   // chunks are word aligned
          if Skip > 0 then
            Fs.Seek(Skip, soCurrent);
          FmtFound := True;
        end
        else if Sig = 'data' then
        begin
          DataBytes := ChunkSize;
          if DataBytes > Fs.Size - Fs.Position then
            DataBytes := Fs.Size - Fs.Position;
          SetLength(Bytes, DataBytes);
          if DataBytes > 0 then
            Fs.Read(Bytes[0], DataBytes);
          if ChunkSize mod 2 = 1 then
            Fs.Seek(1, soCurrent);
        end
        else
        begin
          Skip := ChunkSize;
          if ChunkSize mod 2 = 1 then
            Inc(Skip);
          Fs.Seek(Skip, soCurrent);
        end;
      end;
      if not FmtFound then
        raise Exception.Create('no fmt chunk found');
      if DataBytes <= 0 then
        raise Exception.Create('no audio data chunk found');
      Chan := Fmt.Channels;
      if Chan < 1 then
        Chan := 1;
      if Fmt.Tag = 3 then
        FrameBytes := 4 * Chan                     // IEEE float 32
      else if Fmt.Tag = 1 then
        FrameBytes := (Fmt.BitsPerSample div 8) * Chan   // PCM
      else
        raise Exception.CreateFmt('unsupported WAVE format tag %d (PCM or IEEE float expected)', [Fmt.Tag]);
      if (Fmt.Tag = 1) and not (Fmt.BitsPerSample in [8, 16]) then
        raise Exception.CreateFmt('unsupported PCM bit depth %d (8 or 16 bit expected)', [Fmt.BitsPerSample]);
      N := DataBytes div FrameBytes;
      if N <= 0 then
        raise Exception.Create('WAV contains no complete frames');
      // Convert to mono float in the -1..1 range (channels averaged).
      SetLength(FAudio, N);
      for i := 0 to N - 1 do
      begin
        S := 0;
        for c := 0 to Chan - 1 do
          case Fmt.Tag of
            3: S := S + PSingle(@Bytes[(i * Chan + c) * 4])^;
            1:
              if Fmt.BitsPerSample = 16 then
                S := S + PSmallInt(@Bytes[(i * Chan + c) * 2])^ / 32768.0
              else
                S := S + (Bytes[i * Chan + c] - 128) / 128.0;   // 8-bit WAV is unsigned
          end;
        FAudio[i] := S / Chan;
      end;
      if Fmt.Rate > 0 then
        FSampleRate := Fmt.Rate
      else
        FSampleRate := AUDIO_SR_DEFAULT;
      Ok := True;
    except
      on E: Exception do
        UpdateStatus('WAV load failed: ' + E.Message, True);
    end;
  finally
    Fs.Free;
  end;
  if Ok then
  begin
    lblAudioInfo.Caption := Format('WAV: %s | %.2f s @ %d Hz (%d samples, %d ch)',
      [ExtractFileName(dlgOpenWav.FileName), Length(FAudio) / FSampleRate, FSampleRate, Length(FAudio), Chan]);
    UpdateStatus(Format('WAV loaded: %.2f s @ %d Hz - "Run Audio Chunks" feeds it in chunks of %d samples.',
      [Length(FAudio) / FSampleRate, FSampleRate, seChunk.Value]));
  end;
end;

procedure TForm1.btnRunAudioClick(Sender: TObject);
var
  AudioIdx, i, d, o, ChunkIdx, NumChunks, CopyLen, Start, ChunkLen: Integer;
  AudioInfo: TOnnxTensorInfo;
  AudioChunk: TArray<Single>;
  ChunkShape: TArray<Int64>;
  Inputs: TArray<TOnnxTensorInput>;
  Outputs: TArray<TOnnxTensorOutput>;
  StateData: TArray<TArray<Single>>;
  StateShape: TArray<TArray<Int64>>;
  IsState: TArray<Boolean>;
  Line: string;
  ProbName: string;
  ProbSum, ProbMax: Double;
  ProbCount: Integer;
  HadScalar: Boolean;

  function SameShape(const A, B: TArray<Int64>): Boolean;
  var
    k: Integer;
  begin
    Result := Length(A) = Length(B);
    if Result then
      for k := 0 to High(A) do
        if A[k] <> B[k] then
          Exit(False);
  end;

begin
  if not ModelReady then
    Exit;
  if Length(FAudio) = 0 then
  begin
    UpdateStatus('Generate a test signal or load a WAV first.', True);
    Exit;
  end;
  // Audio input: first float input of rank 1..2 whose last dim holds samples.
  AudioIdx := -1;
  for i := 0 to FSession.InputCount - 1 do
    if FSession.InputInfos[i].IsSupportedKind
      and (FSession.InputInfos[i].Kind = otkFloat)
      and (Length(FSession.InputInfos[i].Shape) >= 1)
      and (Length(FSession.InputInfos[i].Shape) <= 2)
      and (FSession.InputInfos[i].Shape[High(FSession.InputInfos[i].Shape)] > 1) then
    begin
      AudioIdx := i;
      Break;
    end;
  if AudioIdx < 0 then
  begin
    UpdateStatus('The model has no float audio input (rank 1/2 tensor with samples in its last dim).', True);
    Exit;
  end;
  AudioInfo := FSession.InputInfos[AudioIdx];
  // Chunk length: the declared last dim when fixed, otherwise the spin value.
  ChunkLen := AudioInfo.Shape[High(AudioInfo.Shape)];
  if ChunkLen <= 0 then
    ChunkLen := seChunk.Value;
  // Audio input shape: last dim = chunk length, all other dims = 1 (batch).
  SetLength(ChunkShape, Length(AudioInfo.Shape));
  for d := 0 to High(ChunkShape) do
    if d = High(ChunkShape) then
      ChunkShape[d] := ChunkLen
    else
      ChunkShape[d] := 1;
  // Classify the remaining inputs: float rank >= 2 -> recurrent state (zeros
  // on the first chunk, fed back from matching outputs afterwards).
  SetLength(IsState, FSession.InputCount);
  SetLength(StateData, FSession.InputCount);
  SetLength(StateShape, FSession.InputCount);
  for i := 0 to FSession.InputCount - 1 do
  begin
    IsState[i] := False;
    if i = AudioIdx then
      Continue;
    if FSession.InputInfos[i].IsSupportedKind and (FSession.InputInfos[i].Kind = otkFloat) then
    begin
      StateShape[i] := ResolveShape(FSession.InputInfos[i].Shape, 1);
      SetLength(StateData[i], Integer(ElemCountOf(StateShape[i])));   // zero-initialized
      IsState[i] := True;
    end;
  end;
  NumChunks := (Length(FAudio) + ChunkLen - 1) div ChunkLen;
  if NumChunks > MAX_AUDIO_CHUNKS then
  begin
    NumChunks := MAX_AUDIO_CHUNKS;
    mmoAudio.Lines.Add(Format('(showing the first %d chunks only)', [MAX_AUDIO_CHUNKS]));
  end;
  mmoAudio.Lines.Add(Format('=== Audio run: %d chunks x %d samples @ %d Hz ===', [NumChunks, ChunkLen, FSampleRate]));
  ProbName := '';
  ProbSum := 0;
  ProbMax := 0;
  ProbCount := 0;
  Busy(True);
  try
    for ChunkIdx := 0 to NumChunks - 1 do
    begin
      Start := ChunkIdx * ChunkLen;
      CopyLen := Min(ChunkLen, Length(FAudio) - Start);
      SetLength(AudioChunk, ChunkLen);
      for i := 0 to CopyLen - 1 do
        AudioChunk[i] := FAudio[Start + i];
      for i := CopyLen to ChunkLen - 1 do
        AudioChunk[i] := 0;   // zero-pad the last chunk
      SetLength(Inputs, FSession.InputCount);
      for i := 0 to FSession.InputCount - 1 do
      begin
        Inputs[i] := Default(TOnnxTensorInput);
        Inputs[i].Name := FSession.InputInfos[i].Name;
        if i = AudioIdx then
        begin
          Inputs[i].Kind := otkFloat;
          Inputs[i].Shape := ChunkShape;
          Inputs[i].FloatData := AudioChunk;
        end
        else if IsState[i] then
        begin
          Inputs[i].Kind := otkFloat;
          Inputs[i].Shape := StateShape[i];
          Inputs[i].FloatData := StateData[i];
        end
        else if FSession.InputInfos[i].IsSupportedKind and (FSession.InputInfos[i].Kind = otkInt64) then
        begin
          // int64 scalar = sample rate (Silero 'sr' pattern); vectors stay zero.
          Inputs[i].Kind := otkInt64;
          Inputs[i].Shape := ResolveShape(FSession.InputInfos[i].Shape, 1);
          SetLength(Inputs[i].Int64Data, Integer(ElemCountOf(Inputs[i].Shape)));
          if Length(Inputs[i].Int64Data) = 1 then
            Inputs[i].Int64Data[0] := FSampleRate;
        end
        else if FSession.InputInfos[i].IsSupportedKind and (FSession.InputInfos[i].Kind = otkUint8) then
        begin
          Inputs[i].Kind := otkUint8;
          Inputs[i].Shape := ResolveShape(FSession.InputInfos[i].Shape, 1);
          SetLength(Inputs[i].Uint8Data, Integer(ElemCountOf(Inputs[i].Shape)));   // zeros
        end
        else
        begin
          UpdateStatus(Format('Input "%s" cannot be materialized (%s).',
            [FSession.InputInfos[i].Name, DescForInfo(FSession.InputInfos[i])]), True);
          Exit;
        end;
      end;
      if not FSession.RunMulti(Inputs, Outputs) then
      begin
        UpdateStatus(Format('Chunk %d failed: %s', [ChunkIdx + 1, FSession.LastError]), True);
        mmoAudio.Lines.Add(Format('chunk %d failed: %s', [ChunkIdx + 1, FSession.LastError]));
        Exit;
      end;
      // State feedback: a float output whose shape matches a float state
      // input replaces its data on the next chunk (Silero 'stateN' pattern).
      for i := 0 to FSession.InputCount - 1 do
        if IsState[i] then
          for o := 0 to High(Outputs) do
            if (Outputs[o].Kind = otkFloat)
              and (Length(Outputs[o].Shape) >= 2)
              and SameShape(Outputs[o].Shape, StateShape[i])
              and (Length(Outputs[o].FloatData) = Length(StateData[i])) then
            begin
              StateData[i] := Copy(Outputs[o].FloatData, 0, Length(Outputs[o].FloatData));
              Break;
            end;
      // Report scalar float outputs (e.g. speech probability) per chunk.
      Line := Format('chunk %3d/%d:', [ChunkIdx + 1, NumChunks]);
      HadScalar := False;
      for o := 0 to High(Outputs) do
        if (Outputs[o].Kind = otkFloat)
          and (ElemCountOf(Outputs[o].Shape) = 1)
          and (Length(Outputs[o].FloatData) = 1) then
        begin
          Line := Line + Format('  %s = %.4f', [Outputs[o].Name, Outputs[o].FloatData[0]]);
          HadScalar := True;
          if ProbName = '' then
            ProbName := Outputs[o].Name;
          if Outputs[o].Name = ProbName then
          begin
            ProbSum := ProbSum + Outputs[o].FloatData[0];
            if Outputs[o].FloatData[0] > ProbMax then
              ProbMax := Outputs[o].FloatData[0];
            Inc(ProbCount);
          end;
        end;
      if HadScalar then
        mmoAudio.Lines.Add(Line)
      else
        LogOutputs(mmoAudio, Outputs, 8);
      UpdateStatus(Format('Audio chunk %d / %d ...', [ChunkIdx + 1, NumChunks]));
      Application.ProcessMessages;
    end;
    if ProbCount > 0 then
      mmoAudio.Lines.Add(Format('Summary: "%s" avg %.4f | max %.4f over %d chunks',
        [ProbName, ProbSum / ProbCount, ProbMax, ProbCount]));
    UpdateStatus(Format('%s | audio run done: %d chunks x %d samples @ %d Hz',
      [BackendText, NumChunks, ChunkLen, FSampleRate]));
  finally
    Busy(False);
  end;
end;

end.
