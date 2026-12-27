# Third-party notices

CleanFrame AI itself is under the MIT licence (see `LICENSE`). It builds on the work below.
Packaged versions contain the full licence texts of all bundled packages in the `licenses`
folder.

| Component | Use | Licence |
|---|---|---|
| [FGT and LAFC](https://github.com/hitachinsk/FGT), © 2022 Kaidong Zhang | video inpainting networks; `ai/fgt_network.py` and `ai/lafc_network.py` are derived from this code; the weights are downloaded by the user | MIT |
| [RAFT](https://github.com/princeton-vl/RAFT) in [torchvision](https://github.com/pytorch/vision) | optical flow; weights are downloaded by the user | BSD-3-Clause |
| [PyTorch](https://pytorch.org) | neural network runtime | BSD-3-Clause and others |
| [Qt 6 / PySide6](https://www.qt.io/qt-for-python) | interface | LGPL-3.0 (used unmodified as separate libraries, which can be replaced in the `_internal/PySide6` folder) |
| [FFmpeg](https://ffmpeg.org), [build by gyan.dev](https://github.com/GyanD/codexffmpeg/releases/tag/7.1.1) with x264 and x265 | decoding and encoding; an unmodified separate program called through its command line | GPL-3.0-or-later; [source code](https://github.com/FFmpeg/FFmpeg/tree/n7.1.1) |
| [OpenCV](https://opencv.org) | image processing, Quick Cleanup, tracking | Apache-2.0 |
| [NumPy](https://numpy.org) | arrays | BSD-3-Clause |
| [psutil](https://github.com/giampaolo/psutil) | memory information | BSD-3-Clause |
| [Python](https://python.org) | language runtime | PSF-2.0 |
| [PyInstaller](https://pyinstaller.org) | program launcher | GPL-2.0 with an exception for bundled programs |

## Licence of FGT and LAFC

MIT License

Copyright (c) 2022 Kaidong Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

