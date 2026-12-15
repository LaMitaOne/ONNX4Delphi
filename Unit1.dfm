object Form1: TForm1
  Left = 0
  Top = 0
  Caption = 'Yutani ONNX Universal Model Tester'
  ClientHeight = 640
  ClientWidth = 1080
  Color = clBtnFace
  Font.Charset = DEFAULT_CHARSET
  Font.Color = clWindowText
  Font.Height = -12
  Font.Name = 'Segoe UI'
  Font.Style = []
  Position = poScreenCenter
  OnCreate = FormCreate
  OnDestroy = FormDestroy
  TextHeight = 15
  object splMain: TSplitter
    Left = 380
    Top = 64
    Width = 6
    Height = 576
    ResizeStyle = rsUpdate
    ExplicitTop = 0
    ExplicitHeight = 100
  end
  object pnlTop: TPanel
    Left = 0
    Top = 0
    Width = 1080
    Height = 64
    Align = alTop
    TabOrder = 0
    ExplicitWidth = 1076
    object lblStatus: TLabel
      Left = 1
      Top = 35
      Width = 1078
      Height = 28
      Align = alClient
      AutoSize = False
      Caption = ' Ready - load a .onnx model to begin.'
      Layout = tlCenter
      ExplicitLeft = 0
      ExplicitTop = 0
      ExplicitWidth = 1072
      ExplicitHeight = 15
    end
    object pnlTopBtns: TPanel
      Left = 1
      Top = 1
      Width = 1078
      Height = 34
      Align = alTop
      BevelOuter = bvNone
      TabOrder = 0
      ExplicitWidth = 1074
      object lblThreads: TLabel
        Left = 348
        Top = 11
        Width = 88
        Height = 15
        Caption = 'IntraOp Threads:'
      end
      object btnLoadModel: TButton
        Left = 8
        Top = 4
        Width = 170
        Height = 26
        Caption = 'Load .onnx Model...'
        TabOrder = 0
        OnClick = btnLoadModelClick
      end
      object chkGPU: TCheckBox
        Left = 190
        Top = 9
        Width = 150
        Height = 17
        Caption = 'Use GPU (DirectML)'
        Checked = True
        State = cbChecked
        TabOrder = 1
      end
      object seThreads: TSpinEdit
        Left = 452
        Top = 6
        Width = 60
        Height = 24
        MaxValue = 64
        MinValue = 0
        TabOrder = 2
        Value = 2
      end
    end
  end
  object pnlLeft: TPanel
    Left = 0
    Top = 64
    Width = 380
    Height = 576
    Align = alLeft
    TabOrder = 1
    ExplicitHeight = 575
    object lblInspector: TLabel
      Left = 1
      Top = 1
      Width = 378
      Height = 22
      Align = alTop
      AutoSize = False
      Caption = ' Model Inspector'
      Layout = tlCenter
      ExplicitLeft = 0
      ExplicitTop = 0
      ExplicitWidth = 372
    end
    object tvModel: TTreeView
      Left = 1
      Top = 23
      Width = 378
      Height = 552
      Align = alClient
      Indent = 19
      ReadOnly = True
      TabOrder = 0
      ExplicitHeight = 551
    end
  end
  object pnlRight: TPanel
    Left = 386
    Top = 64
    Width = 694
    Height = 576
    Align = alClient
    TabOrder = 2
    ExplicitWidth = 690
    ExplicitHeight = 575
    object pcTest: TPageControl
      Left = 1
      Top = 1
      Width = 692
      Height = 574
      ActivePage = tsBench
      Align = alClient
      TabOrder = 0
      ExplicitWidth = 688
      ExplicitHeight = 573
      object tsBench: TTabSheet
        Caption = 'Benchmark'
        object pnlBenchTop: TPanel
          Left = 0
          Top = 0
          Width = 684
          Height = 38
          Align = alTop
          BevelOuter = bvNone
          TabOrder = 0
          ExplicitWidth = 680
          object lblDyn: TLabel
            Left = 8
            Top = 12
            Width = 120
            Height = 15
            Caption = 'Dynamic Dim (-1) Size:'
          end
          object lblIter: TLabel
            Left = 240
            Top = 12
            Width = 52
            Height = 15
            Caption = 'Iterations:'
          end
          object seDyn: TSpinEdit
            Left = 158
            Top = 8
            Width = 64
            Height = 24
            MaxValue = 4096
            MinValue = 1
            TabOrder = 1
            Value = 1
          end
          object seIter: TSpinEdit
            Left = 310
            Top = 8
            Width = 64
            Height = 24
            MaxValue = 1000
            MinValue = 1
            TabOrder = 0
            Value = 10
          end
          object btnBenchmark: TButton
            Left = 400
            Top = 6
            Width = 190
            Height = 28
            Caption = 'Run Inference && Benchmark'
            TabOrder = 2
            OnClick = btnBenchmarkClick
          end
        end
        object mmoBench: TMemo
          Left = 0
          Top = 38
          Width = 684
          Height = 506
          Align = alClient
          Font.Charset = DEFAULT_CHARSET
          Font.Color = clWindowText
          Font.Height = -12
          Font.Name = 'Consolas'
          Font.Style = []
          ParentFont = False
          ReadOnly = True
          ScrollBars = ssVertical
          TabOrder = 1
          ExplicitWidth = 680
          ExplicitHeight = 505
        end
      end
      object tsImage: TTabSheet
        Caption = 'Image Test'
        object splImg1: TSplitter
          Left = 280
          Top = 0
          Width = 6
          Height = 100
          ResizeStyle = rsUpdate
        end
        object pnlImgSrc: TPanel
          Left = 0
          Top = 0
          Width = 280
          Height = 41
          Align = alLeft
          BevelOuter = bvNone
          TabOrder = 0
          object lblInPreview: TLabel
            Left = 0
            Top = 0
            Width = 65
            Height = 20
            Align = alTop
            AutoSize = False
            Caption = ' Input preview'
            Layout = tlCenter
          end
          object imgPreview: TImage
            Left = 0
            Top = 0
            Width = 105
            Height = 105
            Align = alClient
            Center = True
            Proportional = True
            Stretch = True
            ExplicitTop = 50
            ExplicitWidth = 272
            ExplicitHeight = 500
          end
          object btnLoadImage: TButton
            Left = 0
            Top = 0
            Width = 75
            Height = 30
            Align = alTop
            Caption = 'Load Image (PNG/JPG)...'
            TabOrder = 0
            OnClick = btnLoadImageClick
          end
        end
        object pnlImgBody: TPanel
          Left = 0
          Top = 0
          Width = 185
          Height = 41
          Align = alClient
          BevelOuter = bvNone
          TabOrder = 1
          object splImg2: TSplitter
            Left = 330
            Top = 0
            Width = 6
            Height = 100
            ResizeStyle = rsUpdate
          end
          object pnlImgCtl: TPanel
            Left = 0
            Top = 0
            Width = 330
            Height = 41
            Align = alLeft
            BevelOuter = bvNone
            TabOrder = 0
            object lblImgInfo: TLabel
              Left = 0
              Top = 0
              Width = 65
              Height = 36
              Align = alTop
              AutoSize = False
              Caption = ' Expected input: - (load a model)'
              WordWrap = True
            end
            object lblOutPreview: TLabel
              Left = 0
              Top = 0
              Width = 65
              Height = 20
              Align = alTop
              AutoSize = False
              Caption = ' Output preview (grayscale)'
              Layout = tlCenter
            end
            object imgOutput: TImage
              Left = 0
              Top = 0
              Width = 105
              Height = 105
              Align = alClient
              Center = True
              Proportional = True
              Stretch = True
            end
            object rgNorm: TRadioGroup
              Left = 0
              Top = 0
              Width = 185
              Height = 105
              Align = alTop
              Caption = 'Normalization'
              ItemIndex = 0
              Items.Strings = (
                '0..1'
                '-1..1'
                '0..255')
              TabOrder = 0
            end
            object rgLayout: TRadioGroup
              Left = 0
              Top = 0
              Width = 185
              Height = 105
              Align = alTop
              Caption = 'Channel Layout'
              ItemIndex = 0
              Items.Strings = (
                'NCHW'
                'NHWC')
              TabOrder = 1
            end
            object pnlImgRun: TPanel
              Left = 0
              Top = 0
              Width = 185
              Height = 42
              Align = alTop
              BevelOuter = bvNone
              TabOrder = 2
              object btnRunImage: TButton
                Left = 6
                Top = 8
                Width = 150
                Height = 27
                Caption = 'Run on Image'
                TabOrder = 0
                OnClick = btnRunImageClick
              end
            end
          end
          object mmoImage: TMemo
            Left = 0
            Top = 0
            Width = 185
            Height = 89
            Align = alClient
            Font.Charset = DEFAULT_CHARSET
            Font.Color = clWindowText
            Font.Height = -12
            Font.Name = 'Consolas'
            Font.Style = []
            ParentFont = False
            ReadOnly = True
            ScrollBars = ssVertical
            TabOrder = 1
          end
        end
      end
      object tsAudio: TTabSheet
        Caption = 'Audio / Signal'
        object pnlAudioTop: TPanel
          Left = 0
          Top = 0
          Width = 185
          Height = 64
          Align = alTop
          BevelOuter = bvNone
          TabOrder = 0
          object lblChunk: TLabel
            Left = 384
            Top = 12
            Width = 92
            Height = 15
            Caption = 'Chunk (samples):'
          end
          object lblAudioInfo: TLabel
            Left = 8
            Top = 40
            Width = 800
            Height = 18
            AutoSize = False
            Caption = '-'
          end
          object btnGenSignal: TButton
            Left = 8
            Top = 6
            Width = 175
            Height = 28
            Caption = 'Generate Test Sine / Noise'
            TabOrder = 0
            OnClick = btnGenSignalClick
          end
          object btnLoadWav: TButton
            Left = 192
            Top = 6
            Width = 180
            Height = 28
            Caption = 'Load 16kHz Mono WAV...'
            TabOrder = 1
            OnClick = btnLoadWavClick
          end
          object seChunk: TSpinEdit
            Left = 478
            Top = 8
            Width = 72
            Height = 24
            MaxValue = 65536
            MinValue = 1
            TabOrder = 3
            Value = 1536
          end
          object btnRunAudio: TButton
            Left = 566
            Top = 6
            Width = 150
            Height = 28
            Caption = 'Run Audio Chunks'
            TabOrder = 2
            OnClick = btnRunAudioClick
          end
        end
        object mmoAudio: TMemo
          Left = 0
          Top = 0
          Width = 185
          Height = 89
          Align = alClient
          Font.Charset = DEFAULT_CHARSET
          Font.Color = clWindowText
          Font.Height = -12
          Font.Name = 'Consolas'
          Font.Style = []
          ParentFont = False
          ReadOnly = True
          ScrollBars = ssVertical
          TabOrder = 1
        end
      end
    end
  end
  object dlgOpenModel: TOpenDialog
    Filter = 'ONNX model (*.onnx)|*.onnx|All files (*.*)|*.*'
    Options = [ofFileMustExist]
  end
  object dlgOpenImage: TOpenDialog
    Filter = 
      'Images (*.png;*.jpg;*.jpeg;*.bmp)|*.png;*.jpg;*.jpeg;*.bmp|All f' +
      'iles (*.*)|*.*'
    Options = [ofFileMustExist]
  end
  object dlgOpenWav: TOpenDialog
    Filter = 'WAV audio (*.wav)|*.wav|All files (*.*)|*.*'
    Options = [ofFileMustExist]
  end
end
