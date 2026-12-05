"""Run the converted asset's functions through the ``coreai.runtime`` Python bindings (same interface as
``pipeline.torch_runner``). One specialization per compute kind; functions loaded on first use."""

from __future__ import annotations

import asyncio
import time

import numpy as np


class AssetRunner:
    def __init__(self, path: str, compute: str = "gpu"):
        from coreai import runtime as rt

        self.rt = rt
        self.loop = asyncio.new_event_loop()
        kinds = {"gpu": rt.ComputeUnitKind.gpu, "cpu": rt.ComputeUnitKind.cpu,
                 "ane": rt.ComputeUnitKind.neural_engine}
        if compute == "auto":
            opts = rt.SpecializationOptions.default()
        else:
            opts = rt.SpecializationOptions.from_preferred_compute_unit_kind(kinds[compute]())
        t0 = time.time()
        self.model = self.loop.run_until_complete(rt.AIModel.load(str(path), opts))
        self.load_seconds = time.time() - t0
        self.fns: dict = {}
        self.times: dict[str, list[float]] = {}

    def fn(self, name):
        if name not in self.fns:
            self.fns[name] = self.model.load_function(name)
        return self.fns[name]

    def run(self, name: str, inputs: dict) -> dict:
        f = self.fn(name)
        feed = {k: self.rt.NDArray(np.ascontiguousarray(v)) for k, v in inputs.items()}
        t0 = time.perf_counter()
        out = self.loop.run_until_complete(f(feed))
        self.times.setdefault(name, []).append(time.perf_counter() - t0)
        return {k: v.numpy() for k, v in out.items()}

    __call__ = run
