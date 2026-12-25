"""Run campaigns in small resumable chunks.  python run.py {repro|batch} [--workers 8]"""

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHUNKS = ROOT / "results" / "chunks"
SEEDS = list(range(100, 164))
DATASETS = ("pvlab_crossed_barrel", "pvlab_p3ht")
JOBS = {
    "repro": [("random", 1), ("botorch_logei", 1)],
    "batch": [("random", 4), ("top", 4), ("local_pen", 4), ("joint_ei", 4)],
}


def low_priority():
    if sys.platform == "win32":
        import ctypes

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)  # below normal
    else:
        os.nice(10)


def run_chunk(phase, dataset, mult, method, q, seeds, path):
    import batch

    t = time.time()
    if phase == "repro":
        rows = [batch.run_original(dataset, mult, method, s) for s in seeds]
    else:
        rows = [batch.run_batch(dataset, mult, method, q, s) for s in seeds]
    out = {"dataset": dataset, "init_mult": mult, "method": method, "q": q, "seconds": time.time() - t, "rows": rows}
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, path)
    return Path(path).name, out["seconds"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=list(JOBS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    CHUNKS.mkdir(parents=True, exist_ok=True)
    if a.phase == "batch":  # record which plan was in force when the batch runs started
        lock = ROOT / "results" / "plan_lock.json"
        if not lock.exists():
            sha = hashlib.sha256((ROOT / "PLAN.md").read_bytes()).hexdigest()
            lock.write_text(json.dumps({"plan_sha256": sha, "batch_started": time.strftime("%Y-%m-%d %H:%M:%S")}))
    todo = []
    for i in range(0, len(SEEDS), 8):
        for ds in DATASETS:
            for mult in (2, 4):
                for method, q in JOBS[a.phase]:
                    p = CHUNKS / f"{ds}_{mult}d_{method}_q{q}_s{SEEDS[i]}.json"
                    if not p.exists():
                        todo.append((a.phase, ds, mult, method, q, SEEDS[i : i + 8], str(p)))
    print(f"{len(todo)} chunks to run with {a.workers} workers", flush=True)
    failed = 0
    with ProcessPoolExecutor(a.workers, initializer=low_priority) as ex:
        for n, f in enumerate(as_completed([ex.submit(run_chunk, *t) for t in todo]), 1):
            try:
                name, sec = f.result()
                print(f"[{n}/{len(todo)}] {name} {sec:.0f}s", flush=True)
            except Exception as e:
                failed += 1
                print(f"[{n}/{len(todo)}] FAILED {type(e).__name__}: {e}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
