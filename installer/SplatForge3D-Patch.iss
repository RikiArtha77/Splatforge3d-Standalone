; Installer update: hanya berisi file yang berubah sejak rilis penuh terakhir.
; Dibuat oleh "python build.py --patch". Dijalankan oleh aplikasi secara /SILENT.
;
; Variabel dari build.py:
;   AppVersion  versi rilis ini
;   PatchDir    folder berisi file yang berubah
;   OutputName  nama file exe yang dihasilkan

#include "common.iss"

[Setup]
AppId={#AppIdValue}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppName}
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
UninstallDisplayIcon={app}\{#AppExe}
OutputBaseFilename={#OutputName}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=yes
WizardStyle=modern
Compression=lzma2/fast
SolidCompression=no

[InstallDelete]
#include "patch_removed.generated.iss"

[Files]
Source: "{#PatchDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall

[Code]
const
  MaxWaitSteps = 60;  // 60 x 500 ms = 30 detik

function InitializeSetup: Boolean;
var
  Step: Integer;
begin
  // Aplikasi menutup diri setelah menjalankan installer ini; tunggu sampai
  // benar-benar tertutup agar file exe-nya bisa ditimpa.
  Step := 0;
  while CheckForMutexes('{#AppMutexName}') and (Step < MaxWaitSteps) do
  begin
    Sleep(500);
    Step := Step + 1;
  end;

  Result := not CheckForMutexes('{#AppMutexName}');
  if not Result then
    MsgBox('Tutup {#AppName} terlebih dahulu, lalu coba perbarui lagi.', mbError, MB_OK);
end;
