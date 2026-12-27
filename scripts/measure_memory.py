"""Measure peak live tensor memory of the AI engine per working resolution.

Counts every tensor storage alive on the compute device, which on CUDA corresponds to
torch.cuda.max_memory_allocated (allocator overhead and the CUDA context come on top).
Runs on any machine, no GPU needed.

    python scripts/measure_memory.py MODEL_DIR [low standard ...]
"""

import sys
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cleanframe.ai import engine as engine_module  # noqa: E402
from cleanframe.ai.hardware import AREAS, AiPlan  # noqa: E402


class PeakTracker(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.live = {}
        self.current = self.peak = 0

    def _release(self, key):
        self.current -= self.live.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for item in tree_flatten(out)[0]:
            if isinstance(item, torch.Tensor):
                storage = item.untyped_storage()
                key = storage._cdata
                if key not in self.live:
                    self.live[key] = storage.nbytes()
                    self.current += storage.nbytes()
                    weakref.finalize(storage, self._release, key)
        self.peak = max(self.peak, self.current)
        return out


def main():
    folder = Path(sys.argv[1])
    names = sys.argv[2:] or list(AREAS)
    files = {"raft": folder / "raft_large_C_T_SKHT_V2-ff5fadd5.pth",
             "lafc": folder / "lafc.pth.tar", "fgt": folder / "fgt.pth.tar"}
    for name in names:
        area = AREAS[name]
        plan = AiPlan("cpu", area, fine_flow=False, flow_iterations=1)
        engine = engine_module.FgtEngine(files, plan)
        weights = sum(p.numel() * 4 for net in (engine.raft, engine.lafc, engine.fgt)
                      for p in net.parameters())
        h = round((area * 9 / 16) ** 0.5)
        size = engine_module.work_size(h, h * 16 // 9, area)
        results = {}
        # Not inference_mode: it would hide what composite operations allocate inside.
        with torch.no_grad():
            for label, scale in (("raft", 1), ("raft x2", 2)):
                x = torch.rand(1, 3, size[0] * scale, size[1] * scale)
                with PeakTracker() as t:
                    engine.raft(x, x, num_flow_updates=1)
                results[label] = t.peak
            with PeakTracker() as t:
                engine.lafc(torch.rand(1, 2, 3, *size), torch.rand(1, 1, 3, *size))
            results["lafc"] = t.peak
            n = 2 * plan.window_stride + 1 + plan.max_references
            with PeakTracker() as t:
                engine.fgt(torch.rand(1, n, 3, *size), torch.rand(1, n, 2, *size),
                           torch.rand(1, n, 1, *size))
            results["fgt"] = t.peak
        pixels = size[0] * size[1]
        print(f"{name:9s} {size[1]}x{size[0]}  weights {weights / 2**20:.0f} MiB  " + "  ".join(
            f"{k} {v / 2**20:.0f} MiB ({v / pixels:.0f} B/px)" for k, v in results.items()),
            flush=True)


if __name__ == "__main__":
    main()
