; Inno Setup script for Dataset Wrangler.
; Compile with:  iscc packaging\installer.iss
; Produces:      packaging\Output\DatasetWrangler-Setup.exe
; Requires that  dist\DatasetWrangler.exe  already exists (see packaging/README.md).

#define AppName "Dataset Wrangler"
#define AppVersion "0.1.0"
#define AppPublisher "Dataset Wrangler contributors"
#define AppExe "DatasetWrangler.exe"

[Setup]
AppId={{7C2A9E10-4E3B-4F2E-9C6B-DATASETWRANGLER}}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
DefaultDirName={autopf}\DatasetWrangler
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
OutputBaseFilename=DatasetWrangler-Setup
Compression=lzma
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "turkish"; MessagesFile: "compiler:Languages\Turkish.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\{#AppExe}"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#AppExe}"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
