"""Builds the packaged program: dist/CleanFrame AI, and with --zip the portable archive.

Steps: PyInstaller for the two programs, a plain copy of PyTorch, licences, and a check that
every DLL the bundle needs is in it. The installer is made afterwards by Inno Setup from
packaging/installer.iss.
"""

import argparse
import compileall
import importlib.metadata
import importlib.util
import py_compile
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
BUNDLE = DIST / "CleanFrame AI"
WINDOWS = sys.platform == "win32"
# PyTorch, torchvision and what they import at run time. NumPy comes with the program itself.
TORCH_PACKAGES = ("torch", "torchvision", "functorch", "torchgen", "sympy", "mpmath", "networkx",
                  "jinja2", "markupsafe", "fsspec", "filelock", "typing_extensions", "PIL")
LICENSED = ("torch", "torchvision", "sympy", "mpmath", "networkx", "Jinja2", "MarkupSafe",
            "fsspec", "filelock", "typing_extensions", "pillow", "numpy",
            "opencv-python-headless", "psutil", "PySide6_Essentials", "PySide6_Addons",
            "shiboken6")


def version() -> str:
    text = (ROOT / "src/cleanframe/__init__.py").read_text("utf-8")
    return re.search(r'__version__ = "([^"]+)"', text)[1]


def write_version_resource() -> None:
    numbers = tuple(int(n) for n in version().split(".")) + (0,)
    strings = {"CompanyName": "CleanFrame AI", "FileDescription": "CleanFrame AI",
               "FileVersion": version(), "ProductName": "CleanFrame AI",
               "ProductVersion": version(), "LegalCopyright": "MIT licence"}
    entries = ", ".join(f"StringStruct({k!r}, {v!r})" for k, v in strings.items())
    target = ROOT / "build/version.txt"
    target.parent.mkdir(exist_ok=True)
    target.write_text(
        f"VSVersionInfo(ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}), kids=["
        f"StringFileInfo([StringTable('040904B0', [{entries}])]), "
        "VarFileInfo([VarStruct('Translation', [1033, 1200])])])", "utf-8")


def copy_torch() -> None:
    target = BUNDLE / "pytorch"
    skip = shutil.ignore_patterns("__pycache__", "*.lib", "*.pdb", "*.pyi", "*.h", "include",
                                  "test", "tests", "protoc*.exe")
    for name in TORCH_PACKAGES:
        spec = importlib.util.find_spec(name)
        source = Path(spec.origin)
        if source.name == "__init__.py":
            shutil.copytree(source.parent, target / name, ignore=skip)
        else:
            shutil.copy2(source, target / source.name)
        libraries = source.parent.parent / f"{name}.libs"
        if libraries.is_dir():
            shutil.copytree(libraries, target / libraries.name)
    # Compiled files that stay valid after copying, because Program Files is read-only.
    compileall.compile_dir(target, quiet=2, workers=0,
                           invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)


def copy_licenses() -> None:
    folder = BUNDLE / "licenses"
    folder.mkdir()
    for name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
        shutil.copy2(ROOT / name, folder / name)
    shutil.copytree(ROOT / "packaging/licenses", folder, dirs_exist_ok=True)  # for Qt, FFmpeg
    for package in LICENSED:
        distribution = importlib.metadata.distribution(package)
        texts = [f"==== {path}\n\n" + distribution.locate_file(path).read_text("utf-8", "replace")
                 for path in distribution.files or ()
                 if re.search(r"(licen[cs]e|notice|copying)", str(path), re.I)
                 and ".dist-info" in str(path)]
        if texts:
            (folder / f"{package}.txt").write_text("\n\n".join(texts), "utf-8")


def check_dlls() -> None:
    """Every DLL used by the bundle must be in it or belong to Windows itself.

    The build machine has developer runtimes installed, which would hide a missing file.
    """
    import pefile

    files = [p for p in BUNDLE.rglob("*") if p.suffix.lower() in (".dll", ".pyd", ".exe")]
    present = {p.name.lower() for p in files}
    # These are part of every Windows 10/11 installation.
    windows = {n.lower() for n in """
        kernel32 user32 gdi32 advapi32 shell32 ole32 oleaut32 ws2_32 winmm version shlwapi
        comdlg32 comctl32 imm32 rpcrt4 crypt32 bcrypt ncrypt secur32 setupapi cfgmgr32 psapi
        dbghelp iphlpapi msvcrt ntdll userenv netapi32 winspool.drv uxtheme dwmapi dxgi d3d9 d3d11
        d3d12 dcomp d2d1 dwrite opengl32 mf mfplat mfreadwrite mfcore evr propsys wtsapi32 powrprof
        dnsapi winhttp wininet avicap32 avrt shcore authz d3dcompiler_47 dxva2 hid ucrtbase
        bcryptprimitives combase mpr normaliz usp10 wintrust wldap32 oleacc uiautomationcore
        pdh windowscodecs msimg32 vfw32 msvfw32 avifil32 tdh mswsock wsock32 ksuser glu32
        imagehlp cabinet msi icuuc icuin
        """.split()}
    missing = {}
    for path in files:
        try:
            pe = pefile.PE(str(path), fast_load=True)
        except pefile.PEFormatError:
            continue
        pe.parse_data_directories([pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
        for entry in getattr(pe, "DIRECTORY_ENTRY_IMPORT", ()):
            name = entry.dll.decode().lower()
            stem = name.removesuffix(".dll")
            if name in present or stem in windows or stem.startswith(("api-ms-", "ext-ms-")):
                continue
            missing.setdefault(name, []).append(str(path.relative_to(BUNDLE)))
        pe.close()
    for name, users in missing.items():
        print(f"MISSING {name}, needed by {', '.join(users[:4])}", file=sys.stderr)
    if missing:
        sys.exit("The bundle would not run on a clean computer.")
    print(f"All DLL dependencies of {len(files)} files are satisfied")


def make_zip() -> Path:
    path = DIST / f"CleanFrame-AI-Portable-{version()}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for file in sorted(BUNDLE.rglob("*")):
            if file.is_file():
                archive.write(file, Path("CleanFrame AI") / file.relative_to(BUNDLE))
        archive.writestr("CleanFrame AI/portable.txt",
                         "While this file exists, settings, AI models and logs are kept in the "
                         "UserData folder next to the program.\n")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", action="store_true", help="also create the portable archive")
    arguments = parser.parse_args()
    if WINDOWS and not (ROOT / "vendor/ffmpeg/ffmpeg.exe").exists():
        sys.exit("Run scripts/fetch_ffmpeg.py first")
    shutil.rmtree(BUNDLE, ignore_errors=True)
    write_version_resource()
    subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "--log-level", "WARN",
                    "--distpath", str(DIST), "--workpath", str(ROOT / "build"),
                    str(ROOT / "packaging/cleanframe.spec")], check=True, cwd=ROOT)
    copy_torch()
    copy_licenses()
    if WINDOWS:
        check_dlls()
    size = sum(p.stat().st_size for p in BUNDLE.rglob("*") if p.is_file())
    print(f"{BUNDLE}: {size / 1e6:.0f} MB")
    if arguments.zip:
        path = make_zip()
        print(f"{path}: {path.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
