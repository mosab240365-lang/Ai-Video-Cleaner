# Runs the packaged program the way a user would: from the portable ZIP and after a real
# installation. Python and FFmpeg of the build machine are hidden from it.
$ErrorActionPreference = "Stop"
$results = New-Item -ItemType Directory -Force check-results
$path = "$env:SystemRoot\System32;$env:SystemRoot"

function Invoke-Checked([string]$file, [string[]]$arguments, [int]$minutes, [string]$log) {
    $process = Start-Process -FilePath $file -ArgumentList $arguments -PassThru -NoNewWindow `
        -RedirectStandardOutput "$results\$log.out.txt" -RedirectStandardError "$results\$log.err.txt"
    $null = $process.Handle
    if (-not $process.WaitForExit($minutes * 60000)) { $process.Kill(); throw "$file timed out" }
    if ($process.ExitCode -ne 0) {
        Get-Content "$results\$log.out.txt", "$results\$log.err.txt" -Tail 40
        throw "$file ended with exit code $($process.ExitCode)"
    }
}

function Test-Program([string]$folder, [string]$name, [bool]$ai) {
    $saved = $env:PATH
    $env:PATH = $path
    Remove-Item Env:PYTHONUTF8 -ErrorAction SilentlyContinue
    try {
        Invoke-Checked "$folder\CleanFrame AI.exe" @("--smoke-test", "`"$results\$name`"") 5 "$name-interface"
        Get-Content "$results\$name\report.json"
        $options = @("--self-test", "`"$results\$name-worker`"")
        if ($ai) { $options += "--ai" }
        Invoke-Checked "$folder\cleanframe-worker.exe" $options 15 "$name-worker"
        Get-Content "$results\$name-worker.out.txt" -Tail 1
    } finally { $env:PATH = $saved }
}

Write-Host "== Portable ZIP"
$portable = Join-Path $env:RUNNER_TEMP "portable test"
Expand-Archive (Get-Item dist\CleanFrame-AI-Portable-*.zip) $portable
$program = "$portable\CleanFrame AI"
New-Item -ItemType Directory -Force "$program\UserData\models" | Out-Null
Copy-Item -Recurse test-models\fgt "$program\UserData\models\fgt"
Test-Program $program "portable" $true
if (-not (Test-Path "$program\UserData\logs\cleanframe.log")) { throw "portable data is not kept next to the program" }
if (Test-Path "$env:LOCALAPPDATA\CleanFrameAI") { throw "the portable program wrote to the user profile" }

Write-Host "== GPU version of PyTorch (this machine has no GPU, so it must load and use the CPU)"
$env:CLEANFRAME_HOME = "$program\UserData"
Invoke-Checked "$program\cleanframe-worker.exe" @("--install", "gpu") 20 "gpu-install"
$saved = $env:PATH; $env:PATH = $path
Invoke-Checked "$program\cleanframe-worker.exe" @("--self-test", "`"$results\gpu-worker`"", "--ai") 15 "gpu-worker"
$env:PATH = $saved
Remove-Item Env:CLEANFRAME_HOME
$report = (Get-Content "$results\gpu-worker.out.txt" -Tail 1 | ConvertFrom-Json).result
$report.hardware | Format-List
if ($report.hardware.cuda_build -ne "12.6") { throw "the GPU version was not used" }
Remove-Item -Recurse -Force $portable

Write-Host "== Installer"
$target = Join-Path $env:RUNNER_TEMP "installed\CleanFrame AI"
Invoke-Checked "dist\CleanFrame-AI-Setup.exe" @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER",
    "`"/DIR=$target`"", "`"/LOG=$results\setup.log`"") 10 "setup"
if (-not (Test-Path "$env:APPDATA\Microsoft\Windows\Start Menu\Programs\CleanFrame AI.lnk")) { throw "no Start menu entry" }
Test-Program $target "installed" $false
if (-not (Test-Path "$env:LOCALAPPDATA\CleanFrameAI\logs")) { throw "no log folder" }

Write-Host "== Uninstaller"
Invoke-Checked "$target\unins000.exe" @("/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART") 5 "uninstall"
for ($i = 0; $i -lt 60 -and (Test-Path "$target\CleanFrame AI.exe"); $i++) { Start-Sleep 1 }
if (Test-Path "$target\CleanFrame AI.exe") { throw "the uninstaller left the program behind" }
Write-Host "All package checks passed"
