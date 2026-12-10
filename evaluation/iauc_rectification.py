"""A29: does sensor noise inflate the observed iAUC? (the S_I bias of the exact-model replica, decision rule R25)

The iAUC keeps only the positive part of the excursion, so noise that pushes a below-baseline sample up adds area and
noise that pushes it down removes less. The observed iAUC of a noisy replica therefore exceeds the iAUC of the same
trace without noise. This measures it on the fitted-truth replica with exact carbohydrate at the estimated sensor noise
and at half and a quarter of it: per subject, the mean over meals of the observed iAUC, divided by the mean iAUC of the
model at the true parameters (the noise-free trace). The median over subjects is stored.

Run:  python -m evaluation.iauc_rectification
"""
from __future__ import annotations

import json

import numpy as np

from evaluation.jax_config import configure

configure()

from evaluation import prediction_cv                                          # noqa: E402
from evaluation.cohort_data import load_cohort                                # noqa: E402
from evaluation.results_io import RESULTS                                     # noqa: E402
from evaluation.subject_source import get_subject, replica_truth              # noqa: E402
from personalization.subject_loss import TARGETS                              # noqa: E402

OUT = RESULTS / "phase22" / "a29_iauc_rectification.json"


def run() -> dict:
    base = prediction_cv.default_config()
    subjects = load_cohort("cgmacros", min_meals=10)
    out = {}
    for scale in (1.0, 0.5, 0.25):
        replica = {"seed": 0, "cgm": True, "carb_cv": 0.0}
        if scale != 1.0:
            replica["cgm_scale"] = scale
        cfg = {**base, "replica": replica}
        ratios, gaps = [], []
        for subject in subjects:
            sid = subject.subject_id
            truth = replica_truth(cfg, sid)
            theta = np.asarray([truth["theta_true"][n] for n in TARGETS], dtype=float)
            ctx = prediction_cv.SubjectContext(get_subject(cfg, sid), cfg)
            observed = np.asarray(ctx.obs_iauc, dtype=float)
            noise_free = np.asarray(ctx.predict(theta)["iauc"], dtype=float)
            ratios.append(float(np.mean(observed) / max(np.mean(noise_free), 1e-9)))
            gaps.append(float(np.mean(observed - noise_free)))
        out[f"{scale:g}"] = {"n": len(ratios), "median_ratio": float(np.median(ratios)),
                             "median_gap_mg_dl_min": float(np.median(gaps))}
        print(scale, out[f"{scale:g}"], flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    run()
