"""Run one pod's share of the reruns under the one converged protocol: the trace sweeps and the Stage 2 reruns of
the earlier old-protocol results, and the experiments that can change claims. The sweep definitions live in
`evaluation.manifest`.

Each sweep is run with `--restart`, which clears claim and failure files left by an interrupted run (one runner per pod
at a time). Finished units are kept, so after a disconnect the same command resumes. A sweep that does not finish is
reported at the end and does not stop the queue.

Run:  python -m evaluation.stage2_queue --pod 1 --workers 8
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from evaluation.manifest import PERTURBED, other_sweeps, profile_sweeps
from evaluation.results_io import ROOT

# Three pods with about equal expected time (an iAUC rate profile costs about twice a trace one). Within a pod, what
# the abstract and the main results rest on comes first, then the experiments that can change claims, then the rest.
_TRACE_FIRST = ["real", "rand0.0_s0", "rand0.0_s1", "rand0.75_s0", "rand0.75_s1", "rand0.25_s0", "rand0.25_s1",
                "fit0.0_s0", "fit0.25_s0", "fit0.75_s0", "fit0.5_s0", "fit0.1_s0"]
PODS = {
    1: _TRACE_FIRST
       + [f"calibrated{cv}_s{seed}" for cv in (0.75, 0.25) for seed in (0, 1)]
       + ["dm_clean", "dm_cgm", "dm_clean_lag", "dm_cgm_lag", "hall_real", "shanghai_real", "shanghai_rep0.0",
          "shanghai_rep0.75", "fit0.0_s1", "fit0.75_s1", "fit0.0_s2", "fit0.75_s2", "centroid_real", "centroid_rep",
          "residual0.1_s0", "residual0_s0", "residual0.05_s0", "residual0.2_s0", "residual0.1_s1"],
    2: ["iauc_box1", "iauc_box4", "iauc_box2"] + [f"iauc_rep_s{seed}" for seed in range(5)]
       + ["gap4_iauc", "gap4_trace", "gap6_iauc", "gap6_trace", "basal_iauc", "basal_trace", "basal_shanghai_trace",
          "basal_shanghai_iauc", "iauc_shanghai_box1", "iauc_shanghai_box2", "iauc_hall_box1", "iauc_hall_box2"],
    3: ["iauc_synth_s0", "iauc_synth_s1", "iauc_rep_exact", "iauc_rep_noise0.5", "iauc_rep_noise0.25"]
       + [f"iauc_pert_{c}_{f:g}" for c in PERTURBED for f in (0.7, 1.3)]
       + ["window60", "window90", "window120", "dm_real_iauc"],
}
# Stage 4 (second mock review, decision rules R20 to R23): run on the authors' machine, not on the pods; in the order of
# how much each changes a claim.
PODS[4] = ["fit0.0_s0_noise0.25", "rand0.75_s0_final", "rand0.0_s0_final", "rand0.25_s0_final",
           "rand0.0_s2", "rand0.0_s3", "rand0.75_s2", "rand0.75_s3", "rand0.25_s2", "rand0.25_s3",
           "dm_clean_s1", "dm_cgm_s1", "dm_cgm_cv0.25"]
# Stage 5 (third mock review, decision rules R33 to R35): the direction of the logging-error shift, the error-aware
# likelihood (about seven times the cost of a trace sweep), then the extra seeds, exact input first.
PODS[5] = (["rand0.75_s0_median", "rand0.75_s0_under", "rand0.75_s0_over", "rand0.75_s0_aware", "rand0.25_s0_aware"]
           + [f"rand{cv}_s{seed}" for cv in (0.0, 0.75, 0.25) for seed in range(4, 10)])
UNIT_TIMEOUT = 7200
SAVE_EVERY = 600            # seconds between archive copies to Drive while a sweep runs


def cost(name: str) -> float:
    """Expected cost of a sweep in trace-sweep units (the error-aware likelihood integrates 7 nodes per meal)."""
    return 7.0 if name.endswith("_aware") else 1.0


def share(names: list[str], window: int, windows: int) -> list[str]:
    """Window `window` of `windows`: longest sweeps first, each to the least-loaded window, ties to the lower number.
    Deterministic, so every window computes the same split without talking to the others."""
    load = [0.0] * windows
    out: list[list[str]] = [[] for _ in range(windows)]
    for name in sorted(names, key=lambda n: (-cost(n), names.index(n))):
        target = min(range(windows), key=lambda w: (load[w], w))
        out[target].append(name)
        load[target] += cost(name)
    return sorted(out[window - 1], key=names.index)


def all_sweeps() -> dict[str, tuple[str, dict]]:
    """Every sweep of the queue: name to (analysis module, configuration)."""
    return {**{name: ("evaluation.profile_lik", config) for name, config in profile_sweeps().items()}, **other_sweeps()}


def runner_args(module: str, config: dict, workers: int) -> list[str]:
    args = [module, "--workers", str(workers), "--unit-timeout", str(UNIT_TIMEOUT), "--restart"]
    defaults = importlib.import_module(module).default_config()
    for key, value in config.items():
        if value != defaults.get(key):
            args += ["--set", f"{key}={json.dumps(value, sort_keys=True)}"]
    return args


def archive(pod: int, drive: str | None, tag: str = "") -> Path:
    path = ROOT / f"stage2_pod{pod}{tag}_results.tgz"
    with tarfile.open(path, "w:gz") as tar:
        for name in ("results/A5_profile", "results/A12_dalla_man", "logs"):
            if (ROOT / name).exists():
                tar.add(ROOT / name, arcname=name)
    if drive and Path(drive).is_dir():
        shutil.copy(path, drive)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pod", type=int, choices=sorted(PODS), required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--drive", default="/content/drive/MyDrive", help="copy the archive here if the folder exists")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--window", type=int, default=1, help="this window's number when the pod is split over --of windows")
    ap.add_argument("--of", type=int, default=1, help="number of windows sharing the pod's sweeps")
    ap.add_argument("--only", default="", help="comma-separated sweep names: run only these, in the pod's order")
    ap.add_argument("--skip", default="", help="comma-separated sweep names to leave out")
    args = ap.parse_args(argv)
    if not 1 <= args.window <= args.of:
        ap.error("--window must be between 1 and --of")
    only = {n for n in args.only.split(",") if n}
    skip = {n for n in args.skip.split(",") if n}
    unknown = (only | skip) - set(PODS[args.pod])
    if unknown:
        ap.error(f"not in pod {args.pod}: {sorted(unknown)}")
    names = [n for n in PODS[args.pod] if (not only or n in only) and n not in skip]   # filter, then split
    tag = ("_only" if only else "_skip" if skip else "")
    if args.of > 1:
        names = share(names, args.window, args.of)
        tag += f"_w{args.window}of{args.of}"
    sweeps = all_sweeps()
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    unfinished = []
    for number, name in enumerate(names, start=1):
        command = [sys.executable, "-m", "evaluation.runner"] + runner_args(*sweeps[name], args.workers)
        print(f"=== {time.strftime('%F %T')} [{number}/{len(names)}] {name}", flush=True)
        if args.dry_run:
            print(" ".join(command[1:]))
            continue
        process = subprocess.Popen(command, cwd=ROOT, env=environment)
        last = time.time()
        while process.poll() is None:                      # copy to Drive every SAVE_EVERY s while the sweep runs
            time.sleep(15)
            if time.time() - last > SAVE_EVERY:
                archive(args.pod, args.drive, tag)
                last = time.time()
        if process.returncode:
            unfinished.append(name)
            print(f"!!! {name} did not finish; continuing", flush=True)
        archive(args.pod, args.drive, tag)                 # after every sweep as well
    if not args.dry_run:
        print(f"wrote {archive(args.pod, args.drive, tag).name}")
    print(f"=== STAGE2 POD {args.pod}{tag} DONE; unfinished: {unfinished or 'none'}")
    return 1 if unfinished else 0


if __name__ == "__main__":
    raise SystemExit(main())
