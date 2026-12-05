"""Per-function latency of a converted asset on one compute kind (zero / example inputs).

  python -m zonos3_convert.bench X.aimodel --compute gpu [--fn step_zonos3 ...] [-n 10]
"""

from __future__ import annotations

import argparse
import time

import numpy as np


def example_inputs(fn_name: str, manifest: dict | None = None) -> dict:
    from .models import ATT_D, ATT_KV, DIM, GDN_CH, GDN_D, GDN_H, GDN_K, MASK_NEG, MAX_SEQ

    if fn_name.startswith("decode_zac_"):
        n = int(fn_name.rsplit("_", 1)[1])
        kv = manifest["codec"]["kv"] if manifest else None
        shapes = [k["shape"] for k in kv] if kv else [[4, 20, 149, 64], [4, 12, 299, 64]] + [[4, 12, 479, 64]] * 3
        d = {"codes": np.zeros((n, 10), np.int32), "frames": np.zeros(1, np.int32),
             "sem_hist": np.zeros((4, 768, 6), np.float32), "head_hist": np.zeros((8, 768, 6), np.float32)}
        for i, s in enumerate(shapes):
            d[f"kv{i}"] = np.zeros(s, np.float32)
        return d
    T = 1 if fn_name == "step_zonos3" else int(fn_name.rsplit("_", 1)[1])
    return {"emb": np.random.randn(T, DIM).astype(np.float32), "rope_cos": np.ones((T, ATT_D // 2), np.float32),
            "rope_sin": np.zeros((T, ATT_D // 2), np.float32),
            "cache_mask": np.full((1, MAX_SEQ), MASK_NEG, np.float32),
            "conv_state": np.zeros((9, GDN_CH, GDN_K - 1), np.float32),
            "gdn_state": np.zeros((9, GDN_H, GDN_D, GDN_D), np.float32),
            "k_cache": np.zeros((2, MAX_SEQ, ATT_KV, ATT_D), np.float32),
            "v_cache": np.zeros((2, MAX_SEQ, ATT_KV, ATT_D), np.float32)}


def main(argv=None) -> int:
    import json
    from pathlib import Path

    from .coreai_run import AssetRunner

    ap = argparse.ArgumentParser()
    ap.add_argument("asset")
    ap.add_argument("--compute", default="gpu")
    ap.add_argument("--fn", nargs="*", default=None)
    ap.add_argument("-n", type=int, default=5)
    args = ap.parse_args(argv)
    mpath = Path(args.asset) / "zonos3.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else None
    r = AssetRunner(args.asset, args.compute)
    print(f"specialize/load {r.load_seconds:.1f}s; functions {sorted(r.model.function_names)}")
    for name in args.fn or sorted(r.model.function_names):
        t0 = time.time()
        r.fn(name)
        tl = time.time() - t0
        inp = example_inputs(name, manifest)
        ts = []
        for _ in range(args.n):
            t1 = time.perf_counter()
            r.run(name, inp)
            ts.append(time.perf_counter() - t1)
        print(f"{name:22s} load {tl:6.1f}s  first {ts[0] * 1000:8.1f} ms  median {np.median(ts[1:] or ts) * 1000:8.1f} ms",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
