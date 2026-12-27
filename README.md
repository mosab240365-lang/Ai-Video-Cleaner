# CleanFrame AI

A Windows desktop program that removes captions, logos and objects from **video you own or may
edit**, and rebuilds the background behind them. Everything runs on your computer. There is no
account, no subscription, no API key and no upload.

![The workspace with a processed preview in split view](docs/images/workspace.png)

**[Download the latest release](https://github.com/mosab240365-lang/Ai-Video-Cleaner/releases/latest)**
as installer or portable ZIP · [Installation](docs/INSTALL.md) ·
[Troubleshooting](docs/TROUBLESHOOTING.md) · [How the AI works](docs/AI_MODEL.md)

## What it does

- **Import** MP4, MOV, MKV, AVI and WEBM, including H.264 and H.265
- **Mark** areas with rectangle, brush and eraser, or only the letters inside a caption box
- **Track** a moving object forward and backward, and correct it with keyframes. If the object is
  lost, tracking stops and says so.
- **Quick Cleanup** (OpenCV): fast, fills each frame from its surroundings
- **Advanced AI Cleanup** (FGT, a flow-guided video transformer): finds the real background in other
  frames and generates only what was never visible
- **Compare** original and result: split view, side by side, zoom, frame by frame
- **Export** MP4 (H.264, H.265) or MOV in the original size and frame rate, with the original sound
- **Queue** many videos: pause, cancel, retry, and continue after a crash or restart
- Works without a graphics card. With an NVIDIA card, GPU support can be added in the program.

The original file is never changed, and existing files are never overwritten.

## Quick start

1. *Home > Import video*, or drop a file on the window. *Try a sample video* creates a test clip.
2. In *Video Workspace*, draw a box around what should go. For captions choose *Only text inside*.
3. If it moves, open *Cleanup Tools* and choose *Track ahead* or *Track back*.
4. Choose a method and *Preview clip*. The AI model (191 MB) is downloaded once, in *Settings*.
5. In *Export*, confirm that you may edit the footage and add it to the queue.

| Key | Action | Key | Action |
|---|---|---|---|
| Space | play, pause | R, B, E, M | rectangle, brush, eraser, move |
| ← → | one frame (with Shift: ten) | [ ] | brush size |
| Home, End | first, last frame | Ctrl+Z, Ctrl+Y | undo, redo |
| Mouse wheel | zoom | Ctrl+O, Ctrl+S | import video, save project |
| Right mouse button | move the picture | Ctrl+1 to Ctrl+6 | sections |

## Use it responsibly

Use CleanFrame AI only for footage that you own or have permission to edit. It is not meant for
removing copyright notices, ownership marks or attribution from other people's work, and has no
automatic watermark detection. Every export requires confirming that you may edit the footage.

## Known limits

- **NVIDIA processing has not been tested on real hardware.** The code chooses settings that fit the
  free memory and falls back when memory runs out, but only the CPU path is verified.
- AI Cleanup on a CPU takes seconds per frame. It is practical for short clips.
- Perfect results are not possible for every video. Background that is never visible is invented
  and usually looks softer.
- Video is processed with 8 bits per colour. HDR sources get a note, and may show slight banding.
- Videos with a variable frame rate are exported with a constant one; length and sound stay in sync.
- Subtitles stored as separate tracks, chapters and additional video tracks are not copied.
- The installer is not signed, so Windows SmartScreen may warn.
- There is no automatic update.

## Development

```
src/cleanframe/
  gui/        interface (Qt)                 ai/        FGT, LAFC, RAFT, propagation, memory plans
  worker/     separate processing program    masks/     regions, keyframes, text detection
  jobs/       queue                          tracking/  motion tracking
  cleanup/    pipeline and Quick Cleanup     export/    encoding, joining, sound, verification
  video/      probing and decoding           models/    downloads, checksums, GPU version
  config/     settings and folders
```

Processing always runs in its own program (`cleanframe-worker`), so the interface stays responsive,
and a crash of a graphics driver cannot take it down. See [INSTALL.md](docs/INSTALL.md) for the setup.

```bash
python scripts/install_model.py test-models
set CLEANFRAME_TEST_MODELS=test-models
pytest
```

Without the model, the tests that need it are skipped. On GitHub it is always required. Every push is
tested and packaged [on Windows](.github/workflows/build.yml). To publish a release, push a `v…` tag
or use *Actions > Build > Run workflow* with *Publish a release* ticked. It is only published if all
tests and all checks of the packaged program pass.

## Licence

[MIT](LICENSE). Components and models of others: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
