"""Macros for the results that come from the converged-protocol reruns (`evaluation/manifest.py`, 74 sweeps).

Reads complete sweeps only and writes `paper/rerun_macros.tex`. Each macro is first provided and then renewed, so the
value here replaces any value from an earlier-protocol macro of the same name in `results_macros.tex`.

Run:  python -m evaluation.rerun_macros
"""
from __future__ import annotations

import math

import numpy as np

from evaluation import dm_generator, rules
from evaluation.results_io import ROOT

OUT = ROOT / "paper" / "rerun_macros.tex"
SI, KE, KA = rules.SI, rules.KE, rules.KA
BOX = {1.0: "One", 2.0: "Two", 4.0: "Four"}
PARAM = {KE: "Ke", KA: "Ka", SI: "SI"}
WINDOWS = {"window60": "Sixty", "window90": "Ninety", "window120": "OneTwenty"}
PERTURBED = {"glucose_effectiveness": "P1", "x_decay": "P2", "insulin_clearance": "N", "insulin_secretion": "Gamma",
             "x_gain": "P3"}
ON_BOUND = 0.01
WORD = {4: "Four", 6: "Six"}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def need(name: str, intervals: bool = True) -> list[dict]:
    rows = rules.complete_rows(name, intervals)
    if rows is None:
        raise SystemExit(f"incomplete sweep: {name}")
    return rows


def on_bound(rows: list[dict], key: str) -> int:
    return sum(r["distance_to_bound"][key] <= ON_BOUND for r in rows)


def clustered_interval(blocks: list[list[dict]], key: str, draws: int = 4000, seed: int = 0) -> tuple[float, float]:
    """Share of interior estimates with a bounded interval, pooled over replica seeds; resampled by subject."""
    ids = sorted({r["subject_id"] for r in blocks[0]})
    per = {i: [0, 0] for i in ids}
    for rows in blocks:
        for r in rows:
            if r["distance_to_bound"][key] > rules.INTERIOR:
                per[r["subject_id"]][1] += 1
                per[r["subject_id"]][0] += rules.is_bounded(r, key)
    table = np.array([per[i] for i in ids], dtype=float)
    rng = np.random.default_rng(seed)
    shares = []
    for _ in range(draws):
        pick = table[rng.integers(0, len(ids), len(ids))]
        if pick[:, 1].sum():
            shares.append(100 * pick[:, 0].sum() / pick[:, 1].sum())
    return float(np.percentile(shares, 2.5)), float(np.percentile(shares, 97.5))


def build() -> dict[str, str]:
    m: dict[str, str] = {}
    num = lambda name, value, fmt=".0f": m.__setitem__(name, format(value, fmt))

    # ---- the iAUC boxes (Table 3) and what is pinned
    boxes = {b: need(f"iauc_box{b:g}") for b in BOX}
    n = len(boxes[1.0])
    num("resRealIaucN", n)
    for b, word in BOX.items():
        for key, tag in PARAM.items():
            num(f"resBox{word}{tag}Int", len(rules.interior(boxes[b], key)))
            num(f"resBox{word}{tag}BdAllCount", rules.n_bounded(boxes[b], key))
    num("resRealIaucSIBoundedAll", rules.n_bounded(boxes[1.0], SI))
    for b, word in BOX.items():
        for key, tag in PARAM.items():
            num(f"resPinnedFrac{tag}{word}", 100 * on_bound(boxes[b], key) / n)
    inner = rules.interior(boxes[1.0], SI)
    k, size = rules.n_bounded(inner, SI), len(inner)
    low, high = wilson(k, size)
    num("resProfileIaucSIInteriorBoundedOne", k)
    num("resProfileIaucSIInteriorNOne", size)
    num("resProfileIaucSIInteriorFracOne", 100 * k / size)
    num("resProfileIaucSIInteriorFracOneLow", 100 * low)
    num("resProfileIaucSIInteriorFracOneHigh", 100 * high)

    # ---- windows, and the other cohorts
    for name, word in WINDOWS.items():
        rows = need(name)
        for key, tag in PARAM.items():
            num(f"resWinProf{word}{tag}Int", len(rules.interior(rows, key)))
            num(f"resWinProf{word}{tag}Bd", rules.n_bounded(rows, key))
    for sweep, word in (("iauc_shanghai_box1", "Shanghai"), ("iauc_hall_box1", "Hall")):
        rows = need(sweep)
        for key, tag in ((KE, "Ke"), (KA, "Ka")):
            num(f"resRep{word}OneInterior{tag}", len(rules.interior(rows, key)))

    # ---- insulin sensitivity: replicas, noise, constants
    seeds = [need(f"iauc_rep_s{s}") for s in range(5)]
    pooled_k = sum(rules.n_bounded(rules.interior(r, SI), SI) for r in seeds)
    pooled_n = sum(len(rules.interior(r, SI)) for r in seeds)
    num("resSeedsSIBounded", 100 * pooled_k / pooled_n)
    num("resSeedsSIBoundedCount", pooled_k)
    num("resSeedsSIInterior", pooled_n)
    low, high = clustered_interval(seeds, SI)
    num("resClustSILow", low)
    num("resClustSIHigh", high)
    synth = need("iauc_synth_s0") + need("iauc_synth_s1")
    ranked = sorted(synth, key=lambda r: r["replica_truth"]["theta_true"][SI])
    for part, word in zip(np.array_split(np.arange(len(ranked)), 3), ("Low", "Mid", "High")):
        chunk = [ranked[i] for i in part]
        inner = rules.interior(chunk, SI)
        num(f"resSynthTercileSI{word}", 100 * rules.n_bounded(inner, SI) / len(inner))
        num(f"resSynthTercileSI{word}Count", rules.n_bounded(inner, SI))
        num(f"resSynthTercileSI{word}N", len(inner))
    for sweep, word in (("iauc_rep_s0", "One"), ("iauc_rep_noise0.5", "Half"), ("iauc_rep_noise0.25", "Quarter")):
        inner = rules.interior(need(sweep), SI)
        num(f"resNoise{word}IaucSI", 100 * rules.n_bounded(inner, SI) / len(inner))
    base, exact = rules._si_block(seeds[0]), rules._si_block(need("iauc_rep_exact"))
    num("resPertBaseBias", base["shift"], ".2f")
    exact_rows = need("iauc_rep_exact")
    num("resExactSIBias", exact["shift"], ".2f")
    num("resExactSIPinned", on_bound(exact_rows, SI))
    num("resExactSIN", len(exact_rows))
    num("resPertBaseSIBounded", 100 * base["bounded_interior"] / base["interior"])
    # x_gain (p3) enters only through the product gamma * p3 * S_I, so its perturbations repeat those of
    # insulin_secretion exactly (third mock review); they are counted once.
    material = 0
    met = []
    worst_cover = worst_shift = 0.0
    bounded_rates = 0
    for constant in PERTURBED:
        for factor in (0.7, 1.3):
            block = rules._si_block(need(f"iauc_pert_{constant}_{factor:g}"))
            cover_move = abs(block["coverage_pct"] - base["coverage_pct"])
            shift_move = abs(block["shift"] - base["shift"])
            if constant != "x_gain" and (cover_move >= 15 or shift_move >= 0.2):
                material += 1
                met.append((constant, factor))
            bounded_rates += sum(block["rate_bounded"])
            if constant in ("glucose_effectiveness", "x_decay", "insulin_clearance"):
                worst_cover, worst_shift = max(worst_cover, cover_move), max(worst_shift, shift_move)
            if constant == "insulin_secretion" and factor == 0.7:
                num("resPertGammaDownSIBounded", 100 * block["bounded_interior"] / block["interior"])
                num("resPertGammaDownSICover", block["coverage_pct"])
    num("resPertNMaterial", material)
    num("resPertNTotal", 2 * (len(PERTURBED) - 1))
    names = {"glucose_effectiveness": "$p_1$", "x_decay": "$p_2$", "insulin_clearance": "$n$",
             "insulin_secretion": "$\\gamma p_3$"}
    m["resPertMetList"] = ", ".join(f"{names[c]} times ${f:g}$" for c, f in met) or "none"
    num("resPertRatesBounded", bounded_rates)
    num("resPertPOnePTwoNMaxCover", worst_cover)
    num("resPertPOnePTwoNMaxShift", worst_shift, ".2f")

    # ---- Wilson intervals for the headline coverage counts of tau1 (seed 0, random truths)
    for cv, word in ((0.0, "Zero"), (0.75, "ThreeQuarter")):
        rows = need(f"rand{cv}_s0")
        low, high = wilson(rules.n_covers(rows, "log_tau1"), len(rows))
        num(f"resCovRand{word}Low", 100 * low)
        num(f"resCovRand{word}High", 100 * high)

    # ---- regression calibration of the carbohydrate log (R13)
    for seed, word in ((0, "Zero"), (1, "One")):
        naive, calibrated, exact_t = (need(f"rand0.75_s{seed}"), need(f"calibrated0.75_s{seed}"), need(f"rand0.0_s{seed}"))
        num(f"resCal{word}CoverNaive", rules.n_covers(naive, "log_tau1"))
        num(f"resCal{word}CoverCalibrated", rules.n_covers(calibrated, "log_tau1"))
        num(f"resCal{word}CoverExact", rules.n_covers(exact_t, "log_tau1"))
        num(f"resCal{word}ShiftNaive", rules.shift(naive, "log_tau1"), ".2f")
        num(f"resCal{word}ShiftCalibrated", rules.shift(calibrated, "log_tau1"), ".2f")
        q_naive, q_cal = need(f"rand0.25_s{seed}"), need(f"calibrated0.25_s{seed}")
        num(f"resCal{word}QuarterCoverNaive", rules.n_covers(q_naive, "log_tau1"))
        num(f"resCal{word}QuarterCoverCalibrated", rules.n_covers(q_cal, "log_tau1"))

    # ---- isolated meals and subject-specific basal glucose (R14, R15)
    for hours in (4, 6):
        variant, full = need(f"gap{hours}_trace"), need("real")
        share = lambda rows: 100 * rules.n_bounded(rules.interior(rows, "log_tau1"), "log_tau1") / len(rules.interior(rows, "log_tau1"))
        num(f"resGap{WORD[hours]}TraceShare", share(variant))
        num(f"resGap{WORD[hours]}TraceShareFull", share(full))
        num(f"resGap{WORD[hours]}IaucBounded", rules.n_bounded(need(f"gap{hours}_iauc"), KE) + rules.n_bounded(need(f"gap{hours}_iauc"), KA))
        num(f"resGap{WORD[hours]}N", len(variant))
    for sweep, word in (("basal_trace", "Cgm"), ("basal_shanghai_trace", "Shanghai")):
        variant = need(sweep)
        base_rows = need("real" if word == "Cgm" else "shanghai_real")
        share = lambda rows: 100 * rules.n_bounded(rules.interior(rows, "log_tau1"), "log_tau1") / len(rules.interior(rows, "log_tau1"))
        num(f"resBasal{word}TraceShare", share(variant))
        num(f"resBasal{word}TraceShareFull", share(base_rows))
    num("resBasalIaucBounded", sum(rules.n_bounded(need(s), k) for s in ("basal_iauc", "basal_shanghai_iauc") for k in (KE, KA)))

    # ---- the Dalla Man model: Fisher rank and pinning on real data, and the generator
    real = need("dm_real_iauc")
    ranks = [int(np.sum(np.array(r["fisher"]["eigenvalues"]) > 1e-6 * max(r["fisher"]["eigenvalues"]))) for r in real]
    num("resDmN", len(real))
    num("resDmRankMedian", float(np.median(ranks)))
    for name, word in (("kabs", "Kabs"), ("kmax", "Kmax"), ("kmin", "Kmin")):
        num(f"resDmPinned{word}", sum(r["at_bound"][name] is not None for r in real))
    cond = [r["fisher"]["condition_number"] for r in real if np.isfinite(r["fisher"]["condition_number"])]
    mantissa, exponent = f"{float(np.median(cond)):.1e}".split("e")
    m["resDmCondMedian"] = f"${mantissa}\\times10^{{{int(exponent)}}}$"
    for name, word in (("Vmx", "Vmx"), ("kabs", "Kabs"), ("kmax", "Kmax"), ("kmin", "Kmin")):
        k = sum(r["profiles"][name]["classification"]["verdict"] == "identifiable" for r in real)
        low, high = wilson(k, len(real))
        num(f"resDmBounded{word}", 100 * k / len(real))
        num(f"resDmBounded{word}Low", 100 * low)
        num(f"resDmBounded{word}High", 100 * high)
    for suffix, word in (("", ""), ("_lag", "Lag")):
        noisy, clean = need(f"dm_cgm{suffix}"), need(f"dm_clean{suffix}", intervals=False)    # clean: point estimates only
        d = rules._dm_numbers(suffix)
        by_id = {r["subject_id"]: r for r in clean}
        tied = sum(abs(by_id[i]["theta_ml"]["log_p"] - (2 * by_id[i]["theta_ml"]["log_tau1"] - math.log(4))) < 1e-3
                   for i in by_id)
        bounded = [r for r in noisy if rules.is_bounded(r, "log_tau1")]
        width = float(np.median([math.log(hi / lo) for lo, hi in (rules.clipped_interval(r, "log_tau1") for r in bounded)]))
        num(f"resMisspec{word}N", d["n"])
        num(f"resMisspec{word}TrueTauMed", d["median_generator_min"])
        num(f"resMisspec{word}TauBd", d["bounded"])
        num(f"resMisspec{word}CovDm", 100 * d["covers_generator"] / d["n"])
        num(f"resPt{word}MedianPseudo", d["median_pseudo_min"])
        num(f"resPt{word}MedianDm", d["median_generator_min"])
        num(f"resPt{word}Bias", d["median_bias_min"])
        num(f"resPt{word}Tied", tied)
        num(f"resPt{word}AbsGap", d["median_abs_estimate_minus_pseudo_min"], ".1f")
        num(f"resPt{word}Width", width, ".2f")
        num(f"resPt{word}CoversPseudo", d["covers_pseudo_bounded"])
        num(f"resPt{word}Bounded", d["bounded"])
        num(f"resPt{word}RhoEstPseudo", d["rank_with_pseudo"], ".2f")
        num(f"resMisspec{word}RhoDm", d["rank_with_generator"], ".2f")
        if not word:
            pseudo ={r["subject_id"]: math.exp(by_id[r["subject_id"]]["theta_ml"]["log_tau1"]) for r in noisy}
            diffs = [pseudo[r["subject_id"]] - (r["profiles"]["log_tau1"]["truth"] + float(dm_generator.sample_parameters(r["subject_id"])["Td"])) for r in noisy]
            num("resPtBiasTd", float(np.median(diffs)))
    extra_macros(m)
    from evaluation import stage4
    m.update(stage4.macros())              # Stage 4: groups whose sweeps are not complete are skipped
    from evaluation import stage5
    m.update(stage5.macros())              # Stage 5: read from results/stage5_outcomes.json
    return m


def extra_macros(m: dict[str, str]) -> None:
    """Centroid, leftover gut, the no-data guess for the rates, the median logging multiplier, omitted terms."""
    import json

    from evaluation import subject_source
    from evaluation.cohort_data import load_cohort
    from evaluation.phase13_summary import parameter_errors
    from personalization.objectives import _scaled_bounds
    from personalization.subject_loss import base_params

    num = lambda name, value, fmt=".0f": m.__setitem__(name, format(value, fmt))
    c = rules._e_r9()[0]
    num("resCentroidBounded", c["bounded"])
    num("resCentroidInterior", c["interior"])
    num("resCentroidReplicaCovers", c["replica_covers"])
    for dose, word in ((0.1, "Ten"), (0.2, "Twenty")):
        rows = need(f"residual{dose:g}_s0")
        for key, tag in ((KE, "Ke"), (KA, "Ka")):
            inner = rules.interior(rows, key)
            num(f"resRes{word}{tag}BoundedCount", rules.n_bounded(inner, key))
            num(f"resRes{word}{tag}BoundedN", len(inner))
    base = need("iauc_rep_s0")
    inner_rows = rules.interior(base, SI)
    num("resPertInteriorBias", float(np.median([rules.log_estimate(r, SI) - math.log(r["profiles"][SI]["truth"]) for r in inner_rows])), ".2f")
    for cv, word in ((0.25, "Quarter"), (0.75, "ThreeQuarter")):
        num(f"resMedianMult{word}", 1.0 / math.sqrt(1.0 + cv * cv), ".2f")
    omitted = json.loads((ROOT / "workshop" / "omitted_terms.json").read_text(encoding="utf-8"))
    num("resHiddenTwo", omitted["2"]["largest_change_mg_dl"])
    num("resHiddenFour", omitted["4"]["largest_change_mg_dl"])
    num("resHiddenOne", omitted["1"]["largest_change_mg_dl"], ".2f")
    audit = json.loads((ROOT / "workshop" / "data_audit.json").read_text(encoding="utf-8"))
    num("resMealsAll", audit["meals"])
    num("resMealsSnack", audit["meal_types"]["snack"])
    num("resLibreAny", audit["windows_with_libre"])
    num("resLibreMost", audit["windows_mostly_libre"])

    subjects = load_cohort("cgmacros", min_meals=10)
    ids = [s.subject_id for s in subjects]
    lower, upper = (np.asarray(v, float)[1:] for v in _scaled_bounds(1.0))
    params = base_params(subjects[0].profile)
    guesses = {"Centre": (lower + upper) / 2.0, "Pop": np.array([float(params.gastric_emptying), float(params.carb_absorption)])}
    for seed, letter in ((0, "A"), (1, "B")):
        fit = {r["subject_id"]: parameter_errors(r)["timing_rms"] for r in need(f"iauc_synth_s{seed}")}
        num(f"resGuessFitErr{letter}", float(np.median([fit[u] for u in ids])), ".2f")
        truths = {u: subject_source.random_parameters(u, seed) for u in ids}
        for name, guess in guesses.items():
            err = {u: float(np.sqrt(np.mean(np.log(guess / np.array([truths[u]["gastric_emptying"], truths[u]["carb_absorption"]])) ** 2))) for u in ids}
            num(f"resGuess{name}Err{letter}", float(np.median(list(err.values()))), ".2f")
            if name == "Centre":
                num(f"resGuessWorse{letter}", sum(fit[u] > err[u] for u in ids))


def main() -> int:
    macros = build()
    lines = ["% Generated by evaluation/rerun_macros.py from the converged-protocol sweeps -- DO NOT EDIT.",
             "% Each macro is provided and then renewed: these values replace earlier-protocol values of the same name."]
    lines += [f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(macros)} macros to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
