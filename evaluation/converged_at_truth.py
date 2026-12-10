"""A27: the converged profile at the true value, against a direct solve at that value (decision rule R20).

The earlier A19 check compared the 15-point Adam protocol with direct solves. The paper's headline counts use the
converged protocol (29-point grid, L-BFGS-B at every point, two restarts, polished estimates), so this repeats the
comparison on it. For one named sweep of `evaluation.manifest` and each subject, and for `log_tau1` and `log_p`:

* `grid`    the excess of the stored profile at the true coordinate, interpolated in the log of the in-box grid
            (what the interval criterion and the coverage counts read);
* `direct`  the excess found by solving the other two coordinates directly at the true value (the converged solver with
            two restarts, and an L-BFGS-B run started at the true parameters; the lower of the two is kept);
* `lik_ratio` half the likelihood ratio at the true parameters, the reference for a correct likelihood.

All excesses are against the reference value stored with the profile, in negative log-likelihood units. One unit is one
subject. Inputs are the stored profile rows of the sweep (noise model, polished estimate and truth are read from them).

Run:  python -m evaluation.runner evaluation.converged_at_truth --set sweep='"fit0.0_s0"'
"""
from __future__ import annotations

import numpy as np

from evaluation.jax_config import configure

_JAX = configure()

import jax.numpy as jnp                                                      # noqa: E402

from evaluation import manifest, profile_lik                                 # noqa: E402
from evaluation.profile_solver import fixed_coordinate_minimum, profile_lbfgsb, reduced_value_and_grad  # noqa: E402
from evaluation.recalibration import excess_at_truth                         # noqa: E402
from evaluation.results_io import largest_matching                           # noqa: E402
from evaluation.subject_source import get_subject, window_for                # noqa: E402
from personalization import noise_model as nm                                # noqa: E402
from personalization.objectives import ObjectiveSpec, build_objective, observed_values  # noqa: E402
from personalization.subject_loss import base_params, subject_arrays         # noqa: E402

ANALYSIS_ID = "A27_converged_at_truth"
COORDINATES = ("log_tau1", "log_p")


def default_config() -> dict:
    return {"sweep": "fit0.0_s0", "maxiter": 300}


def _sweep(config: dict) -> dict:
    return manifest.profile_sweeps()[config["sweep"]]


def units(config: dict) -> list[str]:
    return list(manifest._cohort_units(_sweep(config).get("cohort", "cgmacros"), int(_sweep(config)["min_meals"]),
                                       _sweep(config).get("limit"), _sweep(config).get("min_gap_h")))


def stored(config: dict) -> dict:
    target = _sweep(config)
    return largest_matching(profile_lik.ANALYSIS_ID, lambda p, c=target: profile_lik._matches(p, c))


def run_unit(unit: str, config: dict) -> dict:
    sweep = _sweep(config)
    row = stored(config).get(unit)
    if row is None:
        raise RuntimeError(f"no stored profile of sweep {config['sweep']} for {unit}")
    subject = get_subject(sweep, unit)
    spec = ObjectiveSpec(name=sweep["objective"], lam=0.0, normalization="nll", bounds_scale=sweep["bounds_scale"],
                         window=window_for(subject), parameterization=sweep["parameterization"])
    records = list(subject.records)
    objective = build_objective(spec, base_params(subject.profile), subject_arrays(records),
                                observed_values(records, spec.window), noise=nm.NoiseModel(**row["noise"]))
    names = list(spec.theta_names)
    truth = row["replica_truth"]["theta_true"]
    phi_true = np.log(np.array([float(truth[n]) for n in names], dtype=float))
    phi_hat = np.array([row["theta_ml"][n] for n in names], dtype=float)
    lower, upper = np.asarray(objective.lower, dtype=float), np.asarray(objective.upper, dtype=float)
    loss_fn, project = objective.loss, objective.project
    nll_truth = float(loss_fn(jnp.asarray(phi_true)))
    out = {"subject_id": unit, "sweep": config["sweep"], "nll_truth": nll_truth, "coordinates": {}}
    for name in COORDINATES:
        index = names.index(name)
        entry = row["profiles"][name]
        value = float(phi_true[index])
        reference = float(entry["reference"])
        if not lower[index] <= value <= upper[index]:
            out["coordinates"][name] = {"truth_in_box": False}
            continue
        point = profile_lbfgsb(loss_fn, phi_hat, index, np.array([value]), lower, upper, project=project,
                               maxiter=int(config["maxiter"]), restarts=int(sweep["lbfgsb_restarts"]))
        value_and_grad, free_index = reduced_value_and_grad(loss_fn, project, index, len(names))
        from_truth = fixed_coordinate_minimum(value_and_grad, free_index, phi_true, index, value, lower, upper,
                                              int(config["maxiter"]))
        direct = min(float(point["profile"][0]), from_truth["loss"])
        out["coordinates"][name] = {"truth_in_box": True, "reference": reference, "grid": excess_at_truth(entry),
                                    "direct_protocol": float(point["profile"][0]) - reference,
                                    "direct_truth_start": from_truth["loss"] - reference,
                                    "direct": direct - reference,
                                    "lik_ratio": nll_truth - min(reference, nll_truth)}
    return out


def summarize(config: dict | None = None) -> dict:
    """Shares above the cutoff by reading, and disagreement counts, per coordinate."""
    from evaluation.identifiability_tools import CHI2_DELTA
    config = {**default_config(), **(config or {})}
    rows = list(largest_matching(ANALYSIS_ID, lambda p, s=config["sweep"]: p.get("sweep") == s).values())
    out = {"sweep": config["sweep"], "n": len(rows), "delta": CHI2_DELTA}
    for name in COORDINATES:
        cells = [r["coordinates"][name] for r in rows if r["coordinates"].get(name, {}).get("truth_in_box")]
        grid = np.array([np.nan if c["grid"] is None else c["grid"] for c in cells], dtype=float)
        direct = np.array([c["direct"] for c in cells], dtype=float)
        ok = ~np.isnan(grid)
        out[name] = {"n": len(cells), "off_grid": int((~ok).sum()),
                     "grid_above": int((grid[ok] > CHI2_DELTA).sum()),
                     "direct_above": int((direct > CHI2_DELTA).sum()),
                     "grid_median": float(np.median(grid[ok])) if ok.any() else None,
                     "direct_median": float(np.median(direct)) if len(direct) else None,
                     "grid_overstates": int(((grid > CHI2_DELTA) & (direct <= CHI2_DELTA))[ok].sum()),
                     "agrees": bool((grid[ok] > CHI2_DELTA).sum() <= (direct > CHI2_DELTA).sum() + 2)}
    return out


def main() -> None:
    import json
    import sys
    sweep = sys.argv[1] if len(sys.argv) > 1 else "fit0.0_s0"
    print(json.dumps(summarize({"sweep": sweep}), indent=2))


if __name__ == "__main__":
    main()
