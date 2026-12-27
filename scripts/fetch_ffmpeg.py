"""Downloads the pinned FFmpeg build for Windows into vendor/ffmpeg."""

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

VERSION = "7.1.1"
URL = ("https://github.com/GyanD/codexffmpeg/releases/download/"
       f"{VERSION}/ffmpeg-{VERSION}-essentials_build.zip")
SHA256 = "04861d3339c5ebe38b56c19a15cf2c0cc97f5de4fa8910e4d47e5e6404e4a2d4"
TARGET = Path(__file__).resolve().parents[1] / "vendor" / "ffmpeg"
FILES = {"bin/ffmpeg.exe": "ffmpeg.exe", "bin/ffprobe.exe": "ffprobe.exe",
         "LICENSE": "LICENSE.txt", "README.txt": "README.txt"}


def main() -> int:
    marker = TARGET / "version.txt"
    if marker.exists() and marker.read_text() == SHA256:
        print("FFmpeg is already there")
        return 0
    TARGET.mkdir(parents=True, exist_ok=True)
    archive = TARGET / "download.zip"
    with urllib.request.urlopen(URL, timeout=60) as source, open(archive, "wb") as out:
        shutil.copyfileobj(source, out, 1 << 20)
    with open(archive, "rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != SHA256:
        archive.unlink()
        print(f"Checksum mismatch: {digest}", file=sys.stderr)
        return 1
    with zipfile.ZipFile(archive) as z:
        for inside, name in FILES.items():
            data = z.read(f"ffmpeg-{VERSION}-essentials_build/{inside}")
            (TARGET / name).write_bytes(data)
    archive.unlink()
    marker.write_text(SHA256)
    print(f"FFmpeg {VERSION} verified and unpacked to {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
