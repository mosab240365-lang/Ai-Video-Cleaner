# Troubleshooting

**Log files** are the first thing to look at: *Settings > Open log folder*. `cleanframe.log` belongs
to the interface, `worker.log` to processing. They contain file names, so check them before you
share them.

| Problem | What to do |
|---|---|
| "Windows protected your PC" | The installer is unsigned; see [INSTALL.md](INSTALL.md). |
| "The processing component could not be started" | Security software blocked or removed `cleanframe-worker.exe`. Allow it, or install again. |
| "The video could not be opened" | The file is damaged, incomplete or uses an unsupported codec. Open *Show details* for the message of FFmpeg. If it plays in VLC, convert it there or with HandBrake first. |
| No sound in the preview | Playback uses the default output device of Windows. Exports are not affected. |
| AI Cleanup is very slow | It needs seconds per frame on a CPU. Preview a short clip first, mark a small area, choose a lower AI resolution, or add the GPU version. |
| The graphics card is not used | *Settings* shows the reason. Usually the GPU version is not installed, the NVIDIA driver is old, or too little graphics memory is free. |
| "needs about … GB of free graphics memory" | Choose *Automatic* or a lower AI resolution, or close games and browsers. |
| "ran out of memory" | Lower *Frames per chunk*, close other programs, then *Retry*. |
| Processing stopped unexpectedly | *Retry* continues after the last finished part. If it happens again with a graphics card, choose *CPU only*. |
| Not enough disk space | Choose other folders for temporary files or finished videos in *Settings*. |
| The model download fails | Try again; it continues. A company proxy must allow `huggingface.co` and `download.pytorch.org`. |
| "failed verification" | The downloaded file was not the expected one and was deleted. Try again, or in another network. |

**The result is not good enough**

- *Text shimmers or remains visible:* increase *Expand edge* by 1 to 3 pixels.
- *A caption box looks smeared:* choose *Only text inside*, so that the picture between letters stays.
- *The mask slips off a moving object:* go to the frame where it starts, use the *Move* tool, then
  track again from there. Positions set by hand are kept.
- *A soft patch remains:* the background was never visible in the chunk. Increase *Frames per chunk*.

Check a finished installation without the interface. This processes a generated clip with every
method and prints the result:

```bash
"%LOCALAPPDATA%\Programs\CleanFrame AI\cleanframe-worker.exe" --self-test "%TEMP%\cleanframe-test" --ai
```
