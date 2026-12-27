# Installation

## Requirements

- Windows 10 (1809 or newer) or Windows 11, 64-bit
- 8 GB RAM or more for AI Cleanup, 16 GB recommended
- about 1.5 GB for the program, 0.2 GB for the AI model, and free space for videos
- optional: NVIDIA graphics card with 4 GB or more, for faster AI Cleanup

## Installer

1. Download `CleanFrame-AI-Setup.exe` from the
   [latest release](https://github.com/mosab240365-lang/Ai-Video-Cleaner/releases/latest).
2. Start it. The program is not signed with a paid certificate, so Windows SmartScreen may show
   "Windows protected your PC". Compare the file with `SHA256SUMS.txt` from the same release
   (`Get-FileHash CleanFrame-AI-Setup.exe` in PowerShell), then choose *More info > Run anyway*.
3. It installs for your user without administrator rights. For all users choose that in the first
   window.

Uninstall it in *Windows Settings > Apps*. You are asked whether settings and models go too.

## Portable version

Unpack `CleanFrame-AI-Portable-….zip` into a folder you can write to and start `CleanFrame AI.exe`.
Settings, models and logs stay in the `UserData` folder next to it. Unpack the whole archive; the
program does not run from inside the ZIP.

## AI model

*Settings > AI models > Download* (191 MB, once). A broken download continues where it stopped, and
every file is verified. Quick Cleanup works without it.

For a computer without internet: install the model on another computer and copy the folder
`models\fgt` into the data folder (`%LOCALAPPDATA%\CleanFrameAI`, or `UserData` for the portable
version). The files are verified when they are first used.

## NVIDIA graphics card

The installer contains the CPU version of PyTorch, because the CUDA version alone is larger than
GitHub allows for a release file. *Settings > GPU acceleration > Download GPU version* adds the
official one from pytorch.org. An NVIDIA driver of version 560 or newer is recommended.

Both downloads also work from a command prompt in the program folder:

```bash
cleanframe-worker.exe --install model
```

```bash
cleanframe-worker.exe --install gpu
```

## From source

```bash
git clone https://github.com/mosab240365-lang/Ai-Video-Cleaner.git
cd Ai-Video-Cleaner
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install --require-hashes -r requirements-dev.txt
python scripts/fetch_ffmpeg.py
pip install --no-deps -e .
cleanframe-ai
```

The lock files are for Windows. On Linux, use `pip install -e .` and an installed FFmpeg.

Build the packages (Inno Setup 6 is needed for the installer):

```bash
python scripts/build.py --zip
ISCC /DAppVersion=1.0.0 packaging\installer.iss
```
