"""A28: a positive control for the held-out targets (decision rule R24).

Table 3 pins both gut rates to the two corners of the search box and finds the held-out iAUC error within a few percent
of the true model's. That says the iAUC does not reveal a very large rate error, but not how large an error it would
reveal. Here both rates are set to the true value times a factor m (clipped to the box), S_I is refitted on the training
folds exactly as for the corners (`phase20_amendment16.run_a21`), and the held-out iAUC, peak-time and trace errors are
divided by the error of the true parameters. m = 1 is the control with the true rates. The median over subjects and a
bootstrap interval of it are stored for each factor and seed; the corners are repeated so that all rows share one code path.

Run:  python -m evaluation.heldout_dose_response
"""
from __future__ import annotations

import json
import time

import numpy as np

from evaluation.jax_config import configure

configure()

from evaluation import prediction_cv                                          # noqa: E402
from evaluation.cohort_data import load_cohort                                # noqa: E402
from evaluation.results_io import RESULTS                                     # noqa: E402
from evaluation.subject_source import get_subject, replica_truth              # noqa: E402
from personalization.subject_loss import LOWER, TARGETS, UPPER                # noqa: E402

FACTORS = (1.0, 1.25, 1.5, 2.0, 3.0)
OUT = RESULTS / "phase22" / "a28_dose_response.json"
BOOTSTRAP = 2000


def _bootstrap_median(values: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    meds = np.median(values[rng.integers(0, len(values), size=(BOOTSTRAP, len(values)))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def _refit(ctx, theta_rates, si_grid, folds, obs_iauc, penalty_scale):
    """Held-out predictions with S_I chosen on each training fold, rates fixed (the corner protocol)."""
    n = ctx.n
    grids = {k: np.zeros((len(si_grid), n)) for k in ("iauc", "peak", "trace_rmse")}
    for gi, si in enumerate(si_grid):
        out = ctx.predict(np.array([si, *theta_rates], dtype=float))
        for k in grids:
            grids[k][gi] = np.asarray(out[k], dtype=float)
    pred = {k: np.zeros(n) for k in grids}
    for fold in range(5):
        te = folds[fold]
        tr = np.concatenate([folds[j] for j in range(5) if j != fold])
        mse = np.mean((grids["iauc"][:, tr] - obs_iauc[None, tr]) ** 2, axis=1)
        penalty = 0.01 * ((si_grid - 1.0) / penalty_scale) ** 2
        best = int(np.argmin(mse + penalty))
        for k in pred:
            pred[k][te] = grids[k][best, te]
    return pred


def run() -> dict:
    si_grid = np.linspace(float(LOWER[0]), float(UPPER[0]), 41)
    penalty_scale = float(UPPER[0]) - float(LOWER[0])
    base = prediction_cv.default_config()
    subjects = load_cohort("cgmacros", min_meals=10)
    out = {"factors": list(FACTORS), "seeds": {}}
    for seed in (0, 1):
        t0 = time.time()
        cfg = {**base, "replica": {"seed": seed, "cgm": True, "carb_cv": 0.25, "truth": "random"}}
        rows = []
        for subject in subjects:
            sid = subject.subject_id
            truth = replica_truth(cfg, sid)
            theta_true = np.asarray([truth["theta_true"][n] for n in TARGETS], dtype=float)
            ctx = prediction_cv.SubjectContext(get_subject(cfg, sid), cfg)
            obs = {"iauc": np.asarray(ctx.obs_iauc, dtype=float), "peak": np.asarray(ctx.obs_peak, dtype=float)}
            floor_out = ctx.predict(theta_true)
            floor = {"iauc": float(np.mean(np.abs(np.asarray(floor_out["iauc"]) - obs["iauc"]))),
                     "peak": float(np.mean(np.abs(np.asarray(floor_out["peak"]) - obs["peak"]))),
                     "trace": float(np.mean(np.asarray(floor_out["trace_rmse"])))}
            rng = np.random.default_rng(prediction_cv.stable_seed("a28", sid, seed))
            folds = np.array_split(rng.permutation(ctx.n), 5)
            row = {"subject_id": sid}
            for factor in FACTORS:
                rates = np.clip(theta_true[1:] * factor, np.asarray(LOWER, dtype=float)[1:],
                                np.asarray(UPPER, dtype=float)[1:])
                pred = _refit(ctx, rates, si_grid, folds, obs["iauc"], penalty_scale)
                row[f"{factor:g}"] = {
                    "iauc": float(np.mean(np.abs(pred["iauc"] - obs["iauc"]))) / max(floor["iauc"], 1e-9),
                    "peak": float(np.mean(np.abs(pred["peak"] - obs["peak"]))) / max(floor["peak"], 1e-9),
                    "trace": float(np.mean(pred["trace_rmse"])) / max(floor["trace"], 1e-9),
                    "log_error": float(np.sqrt(np.mean(np.log(rates / theta_true[1:]) ** 2)))}
            rows.append(row)
        summary = {"n": len(rows), "elapsed_s": time.time() - t0}
        for factor in FACTORS:
            key = f"{factor:g}"
            entry = {"median_log_error": float(np.median([r[key]["log_error"] for r in rows]))}
            for target in ("iauc", "peak", "trace"):
                values = np.array([r[key][target] for r in rows], dtype=float)
                low, high = _bootstrap_median(values, seed=1000 * seed + int(factor * 100))
                entry[target] = {"median": float(np.median(values)), "low": low, "high": high}
            summary[key] = entry
        out["seeds"][str(seed)] = {"summary": summary, "subjects": rows}
        print(f"seed {seed}: " + ", ".join(f"m={f:g}: iAUC {summary[f'{f:g}']['iauc']['median']:.3f}"
                                          for f in FACTORS), flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    run()
