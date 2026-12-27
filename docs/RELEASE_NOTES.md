First release of CleanFrame AI.

- **CleanFrame-AI-Setup.exe**: installer for Windows 10 and 11 (64-bit)
- **CleanFrame-AI-Portable-….zip**: runs without installation
- **SHA256SUMS.txt**: checksums of both
- **Windows-test-report.zip**: logs, screenshots and videos from the checks of these packages (not
  needed to use the program)

The files are not signed, so Windows SmartScreen may warn. Installation, the optional AI model and
GPU support are described in
[INSTALL.md](https://github.com/mosab240365-lang/Ai-Video-Cleaner/blob/main/docs/INSTALL.md).

Both packages were built and tested automatically on Windows Server 2022: automated tests with the
real AI model, a walk through the interface, processing with the packaged program on the CPU, and
installation and removal. **Processing on NVIDIA graphics cards has not been tested on real
hardware.** Other known limits are listed in the
[README](https://github.com/mosab240365-lang/Ai-Video-Cleaner#known-limits).
