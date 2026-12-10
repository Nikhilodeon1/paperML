"""How much the simulator terms that the workshop papers' equations leave out change glucose.

The equations omit the engine's liver-output and fasting terms. This simulates every CGMacros meal with and without
them, at the corners and centre of the primary and wider boxes, and writes `workshop/omitted_terms.json`. All fits
include the terms; this only says how far the printed equations are from the code.

Run:  python -m evaluation.omitted_terms
"""
from __future__ import annotations

import inspect
import itertools
import json

import jax.numpy as jnp
import numpy as np

from evaluation.cohort_data import load_cohort
from evaluation.results_io import ROOT
from personalization.objectives import _scaled_bounds, simulate_meals
from personalization.subject_loss import base_params, build_params
from simulation import jax_engine

OUT = ROOT / "workshop" / "omitted_terms.json"
EDITS = (("+ p.glucose_effectiveness * p.basal_glucose + Ra / Vg + hepatic)",
          "+ p.glucose_effectiveness * p.basal_glucose + Ra / Vg)"),
         ('dy = dy.at[IDX["glucose_mg_dl"]].set(dG_met + drain + gng)', 'dy = dy.at[IDX["glucose_mg_dl"]].set(dG_met)'))


def without_terms():
    """The engine's vector field with the three omitted glucose terms removed; fails if the code has changed."""
    source = inspect.getsource(jax_engine.vector_field)
    for old, new in EDITS:
        if source.count(old) != 1:
            raise RuntimeError(f"the engine no longer contains: {old}")
        source = source.replace(old, new)
    namespace = dict(vars(jax_engine))
    exec(source, namespace)                                                 # noqa: S102 - our own source, edited
    return namespace["vector_field"]


def measure(scales=(1.0, 2.0, 4.0)) -> dict:
    original, plain = jax_engine.vector_field, without_terms()
    subjects = load_cohort("cgmacros", min_meals=10)
    out = {}
    for scale in scales:
        lower, upper = (np.asarray(v, float) for v in _scaled_bounds(scale))
        points = list(itertools.product(*zip(lower, upper))) + [tuple((lower + upper) / 2.0)]
        worst, lowest = 0.0, float("inf")
        for subject in subjects:
            base = base_params(subject.profile)
            meals = [jnp.asarray([r[k] for r in subject.records]) for k in ("carbs_g", "fat_g", "fiber_g")]
            for theta in points:
                params = build_params(base, jnp.asarray(theta))
                full = np.asarray(simulate_meals(params, *meals, 210.0, 5.0))
                jax_engine.vector_field = plain
                try:
                    bare = np.asarray(simulate_meals(params, *meals, 210.0, 5.0))
                finally:
                    jax_engine.vector_field = original
                worst = max(worst, float(np.max(np.abs(full - bare))))
                lowest = min(lowest, float(full.min()))
        out[f"{scale:g}"] = {"largest_change_mg_dl": worst, "lowest_glucose_mg_dl": lowest}
        print(f"box x{scale:g}: largest change {worst:.4f} mg/dL, lowest glucose {lowest:.1f}", flush=True)
    return out


def main() -> int:
    OUT.write_text(json.dumps(measure(), indent=2, sort_keys=True), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
