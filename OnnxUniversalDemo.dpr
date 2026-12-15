program OnnxUniversalDemo;
(*==============================================================================*
 *  Yutani ONNX Universal Model Tester - VCL demo project (Win64)                *
 *------------------------------------------------------------------------------*
 *  Load any .onnx model, inspect its inputs / outputs and run benchmark,
 *  image and audio smoke tests without writing code. Requires onnxruntime.dll
 *  (1.16.0 or newer) next to the EXE, in the onnx\ subfolder or on the PATH;
 *  a DirectML-enabled build additionally enables the GPU backend.
 *==============================================================================*)

uses
  Vcl.Forms,
  Unit1 in 'Unit1.pas' {Form1},
  Yutani.ONNX in 'Yutani.ONNX.pas';

{$R *.res}

begin
  Application.Initialize;
  Application.MainFormOnTaskbar := True;
  Application.Title := 'Yutani ONNX Universal Model Tester';
  Application.CreateForm(TForm1, Form1);
  Application.Run;
end.
