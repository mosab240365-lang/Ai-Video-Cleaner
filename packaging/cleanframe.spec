# PyInstaller configuration. Run it through scripts/build.py.
#
# PyTorch is deliberately not collected here: scripts/build.py copies it as a plain folder,
# so that the optional GPU build can take its place (see cleanframe/models/gpu_runtime.py).
# Because PyInstaller therefore cannot see what PyTorch imports, the whole standard library
# is included.
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules

ROOT = Path(SPECPATH).parent
ASSETS = ROOT / "src/cleanframe/gui/assets"
WINDOWS = sys.platform == "win32"
SKIP = {"test", "tkinter", "_tkinter", "turtle", "turtledemo", "idlelib", "ensurepip", "antigravity",
        "this", "lib2to3", "distutils"}


def standard_library():
    names = []
    for name in sorted(sys.stdlib_module_names - SKIP):
        try:
            __import__(name)
        except ImportError:
            continue  # belongs to another platform
        names.append(name)
        if hasattr(sys.modules[name], "__path__"):
            names += collect_submodules(name, filter=lambda n: ".test" not in n)
    return names


common = dict(
    pathex=[str(ROOT / "src")],
    excludes=["torch", "torchvision", "functorch", "torchgen", "PIL", "matplotlib", "pytest",
              "setuptools", *SKIP],
)
app = Analysis([str(ROOT / "packaging/launch_app.py")], hiddenimports=["cleanframe.gui.smoke"],
               datas=[(str(ASSETS / "*"), "cleanframe/gui/assets"),
                      (str(ROOT / "src/cleanframe/models/gpu_pack.json"), "cleanframe/models")],
               binaries=[(str(ROOT / "vendor/ffmpeg/*"), "ffmpeg")] if WINDOWS else [],
               **common)
worker = Analysis([str(ROOT / "packaging/launch_worker.py")],
                  hiddenimports=[*standard_library(), *collect_submodules("cleanframe.ai"),
                                 *collect_submodules("numpy", filter=lambda n: ".tests" not in n
                                                     and ".f2py" not in n)],
                  **common)

# Qt parts that PySide6 brings along but this program never uses.
UNUSED = ("Qt6Pdf", "qpdf", "qtvirtualkeyboard", "Qt6Qml", "Qt6Quick", "Qt6VirtualKeyboard", "opengl32sw", "translations")
for part in ("binaries", "datas"):
    setattr(app, part, [e for e in getattr(app, part) if not any(u in e[0] for u in UNUSED)])


def executable(analysis, name, console):
    return EXE(PYZ(analysis.pure), analysis.scripts, [], exclude_binaries=True, name=name,
               console=console, icon=str(ASSETS / "icon.ico") if WINDOWS else None,
               version=str(ROOT / "build/version.txt") if WINDOWS else None, upx=False)


COLLECT(executable(app, "CleanFrame AI", False), app.binaries, app.datas,
        executable(worker, "cleanframe-worker", True), worker.binaries, worker.datas,
        name="CleanFrame AI", upx=False)
