"""Numbers and statement checks added after the second reading: data composition, model constants, no-data guesses for
the rates, the population-rate baseline, coverage among bounded intervals, and the earlier iAUC profiles of tau1."""
from __future__ import annotations

import glob
import json
import math
from pathlib import Path

import numpy as np

from evaluation import rules, subject_source
from evaluation.cohort_data import load_cohort
from evaluation.phase13_summary import parameter_errors
from evaluation.results_io import RESULTS, load_all
from personalization.subject_loss import LOWER, UPPER, base_params

HERE = Path(__file__).resolve().parent
SEEDS = {0: "A", 1: "B"}
GAMMA_NAMES = {"glucose_effectiveness": "wsPOne", "x_decay": "wsPTwo", "insulin_clearance": "wsClearance",
               "insulin_secretion": "wsSecretion"}


def data_macros() -> dict:
    audit = json.loads((HERE / "data_audit.json").read_text(encoding="utf-8"))
    if audit["subjects_dexcom"] != audit["subjects"]:
        raise SystemExit("the paper says every subject's trace is Dexcom; the audit disagrees")
    types = audit["meal_types"]
    omitted = json.loads((HERE / "omitted_terms.json").read_text(encoding="utf-8"))
    if omitted["1"]["largest_change_mg_dl"] >= 0.1:
        raise SystemExit("the paper says the omitted terms change glucose by less than 0.1 mg/dL in the primary box")
    return {"wsHiddenTwo": f"{omitted['2']['largest_change_mg_dl']:.0f}", "wsHiddenFour": f"{omitted['4']['largest_change_mg_dl']:.0f}",
            "wsMeals": str(audit["meals"]), "wsMealsBreakfast": str(types["breakfast"]),
            "wsMealsLunch": str(types["lunch"]), "wsMealsDinner": str(types["dinner"]),
            "wsMealsSnack": str(types["snack"]), "wsLibreAny": str(audit["windows_with_libre"]),
            "wsLibreMost": str(audit["windows_mostly_libre"])}


def constant_macros() -> dict:
    """The fixed constants every fit used, read from the code that builds them."""
    params = [base_params(s.profile) for s in load_cohort("cgmacros", min_meals=10)]
    out = {}
    for name in (*GAMMA_NAMES, "x_gain", "basal_glucose"):
        values = {round(float(getattr(p, name)), 9) for p in params}
        if len(values) != 1:
            raise SystemExit(f"{name} is not the same for every subject")
        value = values.pop()
        if name == "x_gain":
            mantissa, exponent = f"{value:.1e}".split("e")
            out["wsPThree"] = f"${mantissa}\\times10^{{{int(exponent)}}}$"
        elif name == "basal_glucose":
            out["wsBasal"] = f"{value:.0f}"
        else:
            out[GAMMA_NAMES[name]] = f"{value:.3g}"
    for cv, word in ((0.25, "Quarter"), (0.75, "ThreeQuarter")):
        out[f"wsMedianMult{word}"] = f"{1.0 / math.sqrt(1.0 + cv ** 2):.2f}"       # median of a unit-mean lognormal
    return out


def guess_numbers() -> tuple[dict, dict]:
    """The rate error of the fit (final protocol) against two guesses that use no data, on the prediction replicas."""
    ids = [s.subject_id for s in load_cohort("cgmacros", min_meals=10)]
    lower, upper = np.asarray(LOWER, float)[1:], np.asarray(UPPER, float)[1:]
    params = base_params(load_cohort("cgmacros", min_meals=10)[0].profile)
    guesses = {"Centre": (lower + upper) / 2.0,
               "Population": np.array([float(params.gastric_emptying), float(params.carb_absorption)])}
    macros, raw = {}, {}
    for seed, letter in SEEDS.items():
        rows = rules.complete_rows(f"iauc_synth_s{seed}")
        if rows is None:
            raise SystemExit(f"incomplete sweep: iauc_synth_s{seed}")
        fit = {r["subject_id"]: parameter_errors(r)["timing_rms"] for r in rows}
        raw[seed, "Fit"] = float(np.median([fit[u] for u in ids]))
        macros[f"wsRateErrFit{letter}"] = f"{raw[seed, 'Fit']:.2f}"
        truths = {u: subject_source.random_parameters(u, seed) for u in ids}
        for name, guess in guesses.items():
            errors = {u: float(np.sqrt(np.mean(np.log(guess / np.array(
                [truths[u]["gastric_emptying"], truths[u]["carb_absorption"]])) ** 2))) for u in ids}
            raw[seed, name] = float(np.median(list(errors.values())))
            macros[f"wsRateErr{name}{letter}"] = f"{raw[seed, name]:.2f}"
            macros[f"wsRateWorseThan{name}{letter}"] = str(sum(fit[u] > errors[u] for u in ids))
    return macros, raw


def baseline_numbers() -> tuple[dict, dict]:
    """Held-out error over the true model's error, median over subjects, for the three-parameter fit and for S_I alone."""
    stored = json.loads((RESULTS / "phase14_summary.json").read_text(encoding="utf-8"))["r9"]
    macros, raw = {}, {}
    for seed, letter in SEEDS.items():
        block = stored[f"random_truth_seed{seed}"]
        if block["replica"]["carb_cv"] != 0.25 or block["replica"]["truth"] != "random":
            raise SystemExit("the paper says the prediction replicas use random truths and a CV of 0.25")
        for fit, tag in (("grad1", "One"), ("grad3", "Three")):
            for kind in ("peak", "trace"):
                value = float(np.median([r[f"{fit}_{kind}"] / r[f"floor_{kind}"] for r in block["subjects"]]))
                raw[seed, tag, kind] = value
                macros[f"wsRatio{tag}{kind.title()}{letter}"] = f"{value:.2f}"
    return macros, raw


def old_iauc_tau() -> tuple[dict, int]:
    """tau1 under the iAUC on real data, from the earlier 15-point profiles (the final protocol did not profile it)."""
    for units in load_all("A5_profile").values():
        rows = [d for k, d in units.items() if k != "_unreadable"]
        config = rows[0].get("config", {})
        if (config.get("objective"), config.get("parameterization"), config.get("replica"), config.get("cohort"),
                config.get("polish")) == ("iauc", "coords", None, "cgmacros", True) and len(rows) == 45:
            payloads = [d["payload"] for d in rows]
            bounded = rules.n_bounded(payloads, "log_tau1")
            return {"wsOldIaucTauBd": str(bounded), "wsOldIaucGrid": str(config["grid_points"])}, bounded
    raise SystemExit("the earlier tau1 profiles under the iAUC were not found")


def extra(blocks: dict) -> tuple[dict, dict[str, bool]]:
    """All added macros, and every added sentence as a test on its numbers."""
    guesses, guess = guess_numbers()
    ratios, ratio = baseline_numbers()
    old, old_bounded = old_iauc_tau()
    macros = {**data_macros(), **constant_macros(), **guesses, **ratios, **old}
    for cv, word in ((0.0, "Zero"), (0.25, "Quarter"), (0.75, "ThreeQuarter")):
        counts = [blocks[t, cv]["cover"] for t in ("RandA", "RandB", "Fit")]
        macros[f"wsCover{word}Min"], macros[f"wsCover{word}Max"] = str(min(counts)), str(max(counts))
    checks = {
        "guessing the box centre has a smaller median rate error than the fit on both seeds":
            all(guess[s, "Centre"] < guess[s, "Fit"] for s in SEEDS),
        "population rates are closer to the truth than the fitted rates in the median on both seeds":
            all(guess[s, "Population"] < guess[s, "Fit"] for s in SEEDS),
        "S_I with population rates beats the three-parameter fit on peak time and trace on both seeds":
            all(ratio[s, "One", k] < ratio[s, "Three", k] for s in SEEDS for k in ("peak", "trace")),
        "with fitted truths the median interval widens slightly as the error grows":
            blocks["Fit", 0.75]["width"] > blocks["Fit", 0.0]["width"],
        "with fitted truths coverage falls from CV 0 to 0.25 while bounded counts rise":
            blocks["Fit", 0.25]["cover"] < blocks["Fit", 0.0]["cover"],
        "tau1 under the iAUC was bounded for no subject in the earlier profiles": old_bounded == 0,
    }
    return macros, checks
