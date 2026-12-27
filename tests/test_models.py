"""Model and GPU pack installation against a local web server."""

import hashlib
import io
import json
import os
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from cleanframe.errors import DownloadError, MissingModelError, ModelVerificationError
from cleanframe.models import gpu_runtime
from cleanframe.models.gpu_runtime import GpuPack, GpuRuntime, Wheel
from cleanframe.models.manager import ModelManager
from cleanframe.models.registry import MODELS, Model, ModelFile

DATA = np.random.default_rng(0).bytes(3_000_000)


@pytest.fixture
def server():
    """Serves ``files``; ``cut`` ends that many next responses early; logs Range headers."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state = self.server.state
            state["ranges"].append(self.headers.get("Range"))
            data = state["files"].get(self.path)
            if data is None:
                self.send_error(404)
                return
            start = 0
            if self.headers.get("Range") and state["resume"]:
                start = int(self.headers["Range"][6:-1])
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(data) - start))
            self.end_headers()
            body = data[start:]
            if state["cut"]:
                state["cut"] -= 1
                body = body[:1_000_000]
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.state = {"files": {"/a.bin": DATA, "/b.bin": DATA[:1000]}, "cut": 0, "resume": True,
                   "ranges": []}
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    httpd.url = f"http://127.0.0.1:{httpd.server_port}"
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")


def manager(tmp_path, server, sha=None):
    files = (
        ModelFile("a", "a.bin", len(DATA), sha or hashlib.sha256(DATA).hexdigest(),
                  (server.url + "/missing", server.url + "/a.bin")),
        ModelFile("b", "b.bin", 1000, hashlib.sha256(DATA[:1000]).hexdigest(),
                  (server.url + "/b.bin",)))
    model = Model("m", "Test model", "", "MIT", "", files)
    return ModelManager(tmp_path / "models", {"m": model})


def test_install_verify_and_delete(tmp_path, server):
    models = manager(tmp_path, server)
    assert models.status("m") == "missing"
    with pytest.raises(MissingModelError):
        models.require("m")
    seen = []
    models.install("m", lambda done, total: seen.append((done, total)))
    assert models.status("m") == "installed" and models.verify("m")
    assert seen == sorted(seen) and seen[-1] == (len(DATA) + 1000,) * 2
    assert models.require("m")["a"].read_bytes() == DATA
    models.delete("m")
    assert models.status("m") == "missing" and models.installed_size("m") == 0


def test_interrupted_connection_is_resumed(tmp_path, server):
    server.state["cut"] = 2
    models = manager(tmp_path, server)
    models.install("m")
    assert models.status("m") == "installed"
    assert "bytes=1000000-" in server.state["ranges"]


def test_cancelled_download_continues_later(tmp_path, server):
    models = manager(tmp_path, server)

    class Stop(Exception):
        pass

    progress = []

    def checkpoint():
        if progress and progress[-1] > 1_000_000:
            raise Stop

    with pytest.raises(Stop):
        models.install("m", lambda done, _total: progress.append(done), checkpoint)
    assert models.status("m") == "partial"
    server.state["ranges"].clear()
    models.install("m")
    assert any(r and r != "bytes=0-" for r in server.state["ranges"])
    assert models.status("m") == "installed"


def test_server_without_resume_support(tmp_path, server):
    server.state.update(resume=False, cut=1)
    models = manager(tmp_path, server)
    models.install("m")
    assert models.verify("m")


def test_wrong_checksum_is_never_installed(tmp_path, server):
    models = manager(tmp_path, server, sha="0" * 64)
    with pytest.raises(ModelVerificationError, match="checksum"):
        models.install("m")
    assert models.status("m") == "missing"
    assert not any((tmp_path / "models/m").glob("a.bin*"))


def test_unreachable_server(tmp_path, server):
    server.state["files"].clear()
    with pytest.raises(DownloadError, match="could not be downloaded"):
        manager(tmp_path, server).install("m")


def test_tampered_file_is_detected(tmp_path, server):
    models = manager(tmp_path, server)
    models.install("m")
    path = tmp_path / "models/m/a.bin"
    stamp = path.stat()
    path.write_bytes(DATA[:-1] + b"x")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))  # hidden from the quick check
    with pytest.raises(MissingModelError):
        models.require("m")
    assert not path.exists()
    models.install("m")
    assert models.status("m") == "installed"


def test_registry_is_pinned_and_secure():
    for model in MODELS.values():
        assert model.license
        for f in model.files:
            assert len(f.sha256) == 64 and f.size > 0
            assert all(u.startswith("https://") for u in f.urls)


# -- GPU pack -----------------------------------------------------------------------


def gpu_pack(server, sha=None, member="torch/version.py"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(member, "cuda = '12.6'\n")
        z.writestr("torch/lib/big.dll", DATA)
    data = buffer.getvalue()
    server.state["files"]["/torch.whl"] = data
    return GpuPack("2.8.0", "cu126", (Wheel("torch.whl", server.url + "/torch.whl", len(data),
                                            sha or hashlib.sha256(data).hexdigest()),))


def test_gpu_pack_installs_and_is_removed(tmp_path, server):
    runtime = GpuRuntime(gpu_pack(server), tmp_path / "rt")
    assert not runtime.installed()
    stages = set()
    runtime.install(lambda _d, _t, stage: stages.add(stage))
    assert runtime.installed() and stages == {"Downloading", "Unpacking"}
    assert (runtime.target / "torch/lib/big.dll").read_bytes() == DATA
    assert not (tmp_path / "rt/torch.whl").exists()
    runtime.delete()
    assert not runtime.installed()


def test_gpu_pack_with_wrong_checksum_or_paths(tmp_path, server):
    runtime = GpuRuntime(gpu_pack(server, sha="1" * 64), tmp_path / "rt")
    with pytest.raises(ModelVerificationError):
        runtime.install()
    assert not runtime.installed()
    runtime = GpuRuntime(gpu_pack(server, member="../../evil.py"), tmp_path / "rt2")
    with pytest.raises(Exception, match="invalid paths"):
        runtime.install()
    assert not runtime.installed() and not (tmp_path / "evil.py").exists()


def test_half_unpacked_gpu_pack_is_not_used(tmp_path, server):
    runtime = GpuRuntime(gpu_pack(server), tmp_path / "rt")
    (runtime.target / "torch").mkdir(parents=True)
    assert not runtime.installed()
    (runtime.target / "installed.json").write_text(json.dumps({"torch.whl": "old version"}))
    assert not runtime.installed()


def test_worker_uses_an_installed_gpu_pack(tmp_path, server, monkeypatch):
    runtime = GpuRuntime(gpu_pack(server), tmp_path / "rt")
    monkeypatch.setattr(gpu_runtime, "GpuRuntime", lambda: runtime)
    monkeypatch.setattr("sys.path", ["original"])
    import sys
    assert not gpu_runtime.activate()
    runtime.install()
    assert gpu_runtime.activate() and sys.path == [str(runtime.target), "original"]


def test_pinned_gpu_pack_matches_the_bundled_pytorch(monkeypatch):
    """The GPU pack replaces the bundled PyTorch, so both must be the same version."""
    from importlib.metadata import version

    monkeypatch.setattr(gpu_runtime.sys, "platform", "win32")
    pack = gpu_runtime.load_pack()
    assert version("torch").partition("+")[0] == pack.torch_version
    assert f"torchvision-{version('torchvision').partition('+')[0]}+" in pack.wheels[1].name
    for wheel in pack.wheels:
        assert wheel.url.startswith("https://download.pytorch.org/") and len(wheel.sha256) == 64
        assert "cp311-cp311-win_amd64" in wheel.name


def test_install_task_of_the_worker(tmp_path, server, monkeypatch):
    from types import SimpleNamespace

    from cleanframe.models import registry
    from cleanframe.worker.main import TASKS

    model = manager(tmp_path, server).models["m"]
    monkeypatch.setitem(registry.MODELS, "fgt", model)
    object.__setattr__(model, "id", "fgt")
    sent = []
    channel = SimpleNamespace(send=lambda kind, **data: sent.append(data),
                              checkpoint=lambda: None)
    assert TASKS["install"]({"what": "model"}, channel) == {"installed": "model"}
    assert sent[-1]["done"] == model.size and len(sent) < 110
    assert ModelManager().verify("fgt")
