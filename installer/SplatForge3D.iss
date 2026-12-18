; Inno Setup script for SplatForge3D
; Build the app first (python build.py runs both steps), or manually:
;   pyinstaller main.spec --noconfirm --clean
;   "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" /DAppVersion=1.1.0 installer\SplatForge3D.iss
;
; Everything the app needs (Python runtime, PyTorch + CUDA libraries,
; Gaussian Splatting CUDA kernels, COLMAP, FFmpeg, Qt) is inside
; dist\SplatForge3D, so the user only runs the installer.
; The NVIDIA display driver cannot be bundled; it is only needed for normal
; mode, the slow mode runs on the CPU alone.
;
; Optional: put Microsoft's vc_redist.x64.exe in installer\redist\ and it
; will be installed silently when the VC++ runtime is missing.

#include "common.iss"

#define DistDir "..\dist\SplatForge3D"

[Setup]
AppId={#AppIdValue}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppName}
AppMutex={#AppMutexName}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
UninstallDisplayIcon={app}\{#AppExe}
OutputDir=Output
OutputBaseFilename={#AppName}-Setup
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
; torch + CUDA is several GB: split into setup.exe + .bin slices
Compression=lzma2/fast
SolidCompression=no
DiskSpanning=yes
; GitHub Releases menolak file 2 GiB ke atas
DiskSliceSize=2000000000

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
#ifexist "redist\vc_redist.x64.exe"
Source: "redist\vc_redist.x64.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall
#endif

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{group}\{cm:UninstallProgram,{#AppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
#ifexist "redist\vc_redist.x64.exe"
Filename: "{tmp}\vc_redist.x64.exe"; Parameters: "/install /quiet /norestart"; \
    StatusMsg: "Installing Microsoft Visual C++ runtime..."; Check: NeedsVCRedist; Flags: waituntilterminated
#endif
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent

[Code]
function NeedsVCRedist: Boolean;
begin
  Result := not FileExists(ExpandConstant('{sys}\msvcp140.dll')) or
            not FileExists(ExpandConstant('{sys}\vcruntime140_1.dll'));
end;

// =========================
// DETEKSI VGA
// =========================
// nvidia-smi ikut terpasang bersama driver NVIDIA dan memberi nama VGA, VRAM
// dan versi driver. Aplikasi memeriksa ulang dengan lebih teliti saat pertama
// dibuka (core/compute.py), jadi di sini cukup pemberitahuan awal.
// Angka batas Mode Lambat di bawah harus sama dengan core/compute.py.
const
  // PyTorch bawaan aplikasi butuh CUDA 11.8 = driver Windows 522.06 ke atas
  MinDriverVersion = 52206;
  LowVramMB = 4096;
  NL = #13#10;

var
  GpuName, GpuDriver: String;
  GpuVramMB, GpuDriverVersion: Integer;

function FindNvidiaSmi(var Path: String): Boolean;
begin
  // Sysnative: System32 64-bit bila installer berjalan sebagai proses 32-bit
  Path := ExpandConstant('{win}\Sysnative\nvidia-smi.exe');
  if not FileExists(Path) then
    Path := ExpandConstant('{sys}\nvidia-smi.exe');
  if not FileExists(Path) then
    Path := ExpandConstant('{commonpf64}\NVIDIA Corporation\NVSMI\nvidia-smi.exe');
  Result := FileExists(Path);
end;

function NextField(var Line: String): String;
var
  P: Integer;
begin
  P := Pos(',', Line);
  if P = 0 then
  begin
    Result := Trim(Line);
    Line := '';
  end
  else
  begin
    Result := Trim(Copy(Line, 1, P - 1));
    Line := Copy(Line, P + 1, Length(Line));
  end;
end;

// "560.94" -> 56094
function DriverNumber(Version: String): Integer;
var
  P: Integer;
  Minor: String;
begin
  P := Pos('.', Version);
  if P = 0 then
    Result := StrToIntDef(Version, 0) * 100
  else
  begin
    Minor := Copy(Version, P + 1, 2);
    if Length(Minor) = 1 then
      Minor := Minor + '0';
    Result := StrToIntDef(Copy(Version, 1, P - 1), 0) * 100 + StrToIntDef(Minor, 0);
  end;
end;

// Mengisi GpuName/GpuVramMB/GpuDriver dari VGA NVIDIA pertama
function QueryNvidiaGpu: Boolean;
var
  Smi, Cmd, OutFile, Line: String;
  Output: AnsiString;
  Code, P: Integer;
begin
  Result := False;
  if not FindNvidiaSmi(Smi) then
    Exit;

  Cmd := ExpandConstant('{win}\Sysnative\cmd.exe');
  if not FileExists(Cmd) then
    Cmd := ExpandConstant('{cmd}');

  OutFile := ExpandConstant('{tmp}\gpu.txt');
  if not Exec(Cmd, '/C ""' + Smi + '" --query-gpu=name,memory.total,driver_version ' +
              '--format=csv,noheader,nounits > "' + OutFile + '""',
              '', SW_HIDE, ewWaitUntilTerminated, Code) or (Code <> 0) then
    Exit;

  if not LoadStringFromFile(OutFile, Output) then
    Exit;
  DeleteFile(OutFile);

  // Satu baris per VGA; ambil yang pertama
  Line := Output;
  P := Pos(#10, Line);
  if P > 0 then
    Line := Copy(Line, 1, P - 1);
  Line := Trim(Line);
  if Line = '' then
    Exit;

  GpuName := NextField(Line);
  GpuVramMB := StrToIntDef(NextField(Line), 0);
  GpuDriver := NextField(Line);
  GpuDriverVersion := DriverNumber(GpuDriver);
  Result := GpuName <> '';
end;

function GpuReadyMessage: String;
begin
  Result :=
    'VGA NVIDIA terdeteksi: ' + GpuName + ' (' + IntToStr((GpuVramMB + 512) div 1024) + ' GB VRAM)' + NL + NL +
    'SplatForge3D akan berjalan dalam Mode Normal. Fitur yang bisa dipakai:' + NL +
    '  - Training Gaussian Splatting dan COLMAP di VGA (CUDA)' + NL +
    '  - Preset kualitas Cepat, Seimbang dan Detail (resolusi training hingga 1600 px)' + NL +
    '  - Jumlah Gaussian tanpa batas dan live preview yang cepat' + NL +
    '  - Isolasi objek, Katalog arca dan viewer 3D' + NL +
    '  - Mode Lambat (CPU) tetap tersedia sebagai cadangan';
  if GpuVramMB < LowVramMB then
    Result := Result + NL + NL +
      'Catatan: VRAM di bawah 4 GB tergolong kecil. Mulailah dengan preset Cepat; ' +
      'bila proses gagal karena memori VGA habis, pakai Mode Lambat.';
end;

function SlowModeLimits: String;
begin
  Result :=
    'SplatForge3D tetap bisa dipasang dan dipakai dalam Mode Lambat (hanya CPU), dengan batasan:' + NL +
    '  - Training jauh lebih lama dibanding memakai VGA' + NL +
    '  - Resolusi training 300-480 px, maks. 20.000-50.000 Gaussian (detail halus berkurang)' + NL +
    '  - Frame video maks. 1000 px untuk COLMAP' + NL +
    '  - Live preview diperbarui tiap 15 detik' + NL +
    'Isolasi objek, Katalog arca dan viewer 3D tetap bisa dipakai.';
end;

function InitializeSetup: Boolean;
var
  Msg: String;
begin
  Result := True;

  if QueryNvidiaGpu then
  begin
    if GpuDriverVersion >= MinDriverVersion then
      Msg := GpuReadyMessage
    else
      Msg :=
        'VGA NVIDIA terdeteksi: ' + GpuName + ', tetapi drivernya terlalu lama (versi ' + GpuDriver + ').' + NL + NL +
        SlowModeLimits + NL + NL +
        'Untuk Mode Normal, perbarui driver NVIDIA ke versi 522.06 atau lebih baru dari nvidia.com, ' +
        'lalu buka ulang SplatForge3D.';
  end
  // nvcuda.dll ada tetapi nvidia-smi tidak: driver sangat lama atau VGA tidak terbaca.
  // Aplikasi akan memeriksa lagi saat dibuka.
  else if FileExists(ExpandConstant('{sys}\nvcuda.dll')) then
    Msg :=
      'Driver NVIDIA terdeteksi, tetapi informasi VGA tidak dapat dibaca.' + NL + NL +
      'SplatForge3D akan memeriksa VGA lagi saat pertama kali dibuka. Bila VGA tidak dapat dipakai, ' +
      'aplikasi berjalan dalam Mode Lambat (hanya CPU). Pastikan driver NVIDIA sudah versi terbaru dari nvidia.com.'
  else
    Msg :=
      'VGA NVIDIA tidak terdeteksi.' + NL + NL +
      SlowModeLimits + NL + NL +
      'Mode Normal butuh VGA NVIDIA (GTX 10xx / RTX atau lebih baru, disarankan 6 GB VRAM) ' +
      'dengan driver terbaru dari nvidia.com. VGA bawaan Intel atau AMD tidak didukung untuk training.';

  SuppressibleMsgBox(Msg, mbInformation, MB_OK, IDOK);
end;
