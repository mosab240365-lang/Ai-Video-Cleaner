; Inno Setup script. scripts/build.py must have created "dist\CleanFrame AI" before.
; Compile with: ISCC /DAppVersion=1.0.0 packaging\installer.iss

#ifndef AppVersion
  #error Pass the version with /DAppVersion=x.y.z
#endif

[Setup]
AppId={{6C1C0B0E-52A5-4D0C-9D37-6E1F4C7F2A11}
AppName=CleanFrame AI
AppVersion={#AppVersion}
AppPublisher=CleanFrame AI
AppPublisherURL=https://github.com/mosab240365-lang/Ai-Video-Cleaner
AppSupportURL=https://github.com/mosab240365-lang/Ai-Video-Cleaner/issues
DefaultDirName={autopf}\CleanFrame AI
DefaultGroupName=CleanFrame AI
DisableProgramGroupPage=yes
LicenseFile=..\LICENSE
OutputDir=..\dist
OutputBaseFilename=CleanFrame-AI-Setup
SetupIconFile=..\src\cleanframe\gui\assets\icon.ico
UninstallDisplayIcon={app}\CleanFrame AI.exe
UninstallDisplayName=CleanFrame AI
Compression=lzma2/fast
SolidCompression=yes
LZMANumBlockThreads=4
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; Files of an earlier version must not mix with the new ones.
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\pytorch"
Type: filesandordirs; Name: "{app}\licenses"

[Files]
Source: "..\dist\CleanFrame AI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\CleanFrame AI"; Filename: "{app}\CleanFrame AI.exe"
Name: "{autodesktop}\CleanFrame AI"; Filename: "{app}\CleanFrame AI.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\CleanFrame AI.exe"; Description: "{cm:LaunchProgram,CleanFrame AI}"; Flags: nowait postinstall skipifsilent

[Code]
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Data: String;
begin
  Data := ExpandConstant('{localappdata}\CleanFrameAI');
  if (CurUninstallStep = usPostUninstall) and DirExists(Data) and not UninstallSilent then
    if MsgBox('Also delete settings, downloaded AI models and logs?' + #13#10 + Data,
              mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
      DelTree(Data, True, True, True);
end;
