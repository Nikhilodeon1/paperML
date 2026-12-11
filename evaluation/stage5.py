"""Stage 5 of the decision rules (R27 to R35): checks asked for by the third mock review.

The stored-data parts (R27 boundary and mixture cutoff, R28 ranking against model-free features, R29 pooled coverage,
R31 diagnosis groups, R32 meal-gap filter) are computed here from converged sweeps already on disk. R30, R33, R34 and
R35 read their own sweeps when those exist and are reported as missing otherwise.

    python -m evaluation.stage5          # writes results/stage5_outcomes.json and REPORTS/rule_outcomes_stage5.md
"""
from __future__ import annotations

import json
import math
from functools import lru_cache

import numpy as np

from evaluation import rules
from evaluation.results_io import ROOT

RESULTS = ROOT / "results"
TAU, P, SI = "log_tau1", "log_p", "log_insulin_sensitivity"
CUTOFF = 1.9207294699560913                       # half the 0.95 quantile of chi-square(1)
MIXTURE_CUTOFF = 1.3527717396417586               # half the 0.90 quantile of chi-square(1): 50:50 chi2(0):chi2(1) at 0.95
SEEDS = (0, 1, 2, 3)
CVS = ((0.0, "Zero"), (0.25, "Quarter"), (0.75, "ThreeQuarter"))
BOUNDARY_TOL = 1e-6


# ---------------------------------------------------------------------------------------------------------------------
# R27: the tied-rate boundary and the mixture cutoff
# ---------------------------------------------------------------------------------------------------------------------

def on_boundary(theta) -> bool:
    """True if (log S_I, log tau1, log p) lies on the real-pole boundary log p = 2 log tau1 - log 4."""
    _, log_tau1, log_p = (float(v) for v in theta)
    return abs(log_p - (2.0 * log_tau1 - math.log(4.0))) < BOUNDARY_TOL


def estimate_on_boundary(row: dict) -> bool:
    theta = row["theta_ml"]
    return on_boundary((theta[SI], theta[TAU], theta[P]))


def interval_at(row: dict, key: str, cutoff: float) -> dict:
    """The profile interval of `key` at a given cutoff, read off the stored grid by linear interpolation.

    Mirrors the stored classification: the region below reference + cutoff that contains the profile minimum, each side
    closed if the profile crosses the threshold inside the box, open otherwise.
    """
    prof = row["profiles"][key]
    grid = np.asarray(prof["grid"][: prof["n_in_box"]], dtype=float)
    values = np.asarray(prof["profile"][: prof["n_in_box"]], dtype=float)
    threshold = float(prof["classification"]["reference"]) + cutoff
    best = int(np.nanargmin(values))
    low, high, low_index, high_index = None, None, None, None
    i = best
    while i > 0 and values[i - 1] <= threshold:
        i -= 1
    if i > 0:
        a, b = values[i - 1], values[i]
        low = grid[i - 1] + (threshold - a) / (b - a) * (grid[i] - grid[i - 1])
        low_index = i - 1
    j = best
    while j < len(values) - 1 and values[j + 1] <= threshold:
        j += 1
    if j < len(values) - 1:
        a, b = values[j], values[j + 1]
        high = grid[j] + (threshold - a) / (b - a) * (grid[j + 1] - grid[j])
        high_index = j + 1
    return {"low": low, "high": high, "bounded": low is not None and high is not None,
            "low_index": low_index, "high_index": high_index}


def covers_at(row: dict, key: str, cutoff: float) -> bool:
    box_low, box_high = (math.exp(v) for v in row["box"][key])
    iv = interval_at(row, key, cutoff)
    low = box_low if iv["low"] is None else iv["low"]
    high = box_high if iv["high"] is None else iv["high"]
    return bool(low <= row["profiles"][key]["truth"] <= high)


def closed_on_boundary(row: dict, key: str) -> bool:
    """True if a closed side of the stored interval is reached at a grid point whose inner optimum is on the boundary."""
    iv = interval_at(row, key, CUTOFF)
    inner = row["profiles"][key]["inner_theta"]
    return any(index is not None and on_boundary(inner[index]) for index in (iv["low_index"], iv["high_index"]))


def boundary_block(rows: list[dict], truth: bool) -> dict:
    out = {"n": len(rows), "estimate_on_boundary": sum(estimate_on_boundary(r) for r in rows)}
    for key, word in ((TAU, "tau"), (P, "p")):
        out[f"{word}_bounded"] = sum(interval_at(r, key, CUTOFF)["bounded"] for r in rows)
        out[f"{word}_bounded_stored"] = rules.n_bounded(rows, key)
        out[f"{word}_bounded_mixture"] = sum(interval_at(r, key, MIXTURE_CUTOFF)["bounded"] for r in rows)
        out[f"{word}_closed_on_boundary"] = sum(closed_on_boundary(r, key) for r in rows)
        if truth:
            out[f"{word}_covers"] = sum(covers_at(r, key, CUTOFF) for r in rows)
            out[f"{word}_covers_stored"] = rules.n_covers(rows, key)
            out[f"{word}_covers_mixture"] = sum(covers_at(r, key, MIXTURE_CUTOFF) for r in rows)
    return out


def r27() -> dict:
    out = {}
    real = rules.complete_rows("real")
    if real is not None:
        out["real"] = boundary_block(real, truth=False)
    for cv, _ in CVS:
        for seed in SEEDS:
            rows = rules.complete_rows(f"rand{cv}_s{seed}")
            if rows is not None:
                out[f"rand{cv}_s{seed}"] = boundary_block(rows, truth=True)
        rows = rules.complete_rows(f"fit{cv}_s0")
        if rows is not None:
            out[f"fit{cv}_s0"] = boundary_block(rows, truth=True)
    exact = [out[f"rand0.0_s{s}"]["tau_covers_mixture"] for s in SEEDS if f"rand0.0_s{s}" in out]
    out["coverage_kept"] = bool(exact) and min(exact) >= 38
    if "real" in out:
        out["real_p_change"] = out["real"]["p_bounded_mixture"] - out["real"]["p_bounded"]
        out["real_kept"] = abs(out["real_p_change"]) <= 5
    return out


# ---------------------------------------------------------------------------------------------------------------------
# R28: ranking against features that use no model
# ---------------------------------------------------------------------------------------------------------------------

def concordance(x, y) -> float:
    """Probability that a random pair is ordered the same way by x and y (ties count one half), from Kendall's tau-b."""
    from scipy.stats import kendalltau
    tau = kendalltau(np.asarray(x, dtype=float), np.asarray(y, dtype=float)).statistic
    return float((1.0 + tau) / 2.0)


def _features(records) -> dict:
    """Median time to the glucose peak and median excursion centroid (minutes after the meal) over a subject's meals."""
    peaks, centroids = [], []
    for record in records:
        g = np.asarray(record["glucose"]["values"], dtype=float)
        t = record["glucose"]["t0_min"] + record["glucose"]["step_min"] * np.arange(len(g))
        base = g[(t < 0)][-6:].mean()
        post = (t >= 0) & (t <= 180)
        excursion = np.clip(g[post] - base, 0.0, None)
        peaks.append(float(t[post][int(np.argmax(g[post]))]))
        if excursion.sum() > 0:
            centroids.append(float((t[post] * excursion).sum() / excursion.sum()))
    return {"peak": float(np.median(peaks)), "centroid": float(np.median(centroids)) if centroids else float("nan")}


@lru_cache(maxsize=16)
def replica_features(sweep: str) -> dict:
    """Model-free features of every subject's replica meals. They depend on the truth, the seed and the sensor noise,
    not on the logged carbohydrate, so the CV of a sweep does not change them."""
    from evaluation import manifest
    from evaluation.subject_source import get_subject
    config = manifest.profile_sweeps()[sweep]
    rows = rules.complete_rows(sweep)
    out = {}
    for row in rows:
        subject = get_subject(config, row["subject_id"])
        out[row["subject_id"]] = _features(subject.records)
    return out


def ranking_block(sweep: str, feature_sweep: str) -> dict:
    rows = sorted(rules.complete_rows(sweep), key=lambda r: r["subject_id"])
    feats = replica_features(feature_sweep)
    truth = [math.log(r["profiles"][TAU]["truth"]) for r in rows]
    estimate = [rules.log_estimate(r, TAU) for r in rows]
    peak = [feats[r["subject_id"]]["peak"] for r in rows]
    centroid = [feats[r["subject_id"]]["centroid"] for r in rows]
    return {"n": len(rows), "estimate": concordance(estimate, truth), "peak": concordance(peak, truth),
            "centroid": concordance(centroid, truth)}


def r28() -> dict:
    out = {}
    for seed in SEEDS:
        base = f"rand0.0_s{seed}"
        if rules.complete_rows(base) is None:
            continue
        for cv, _ in CVS:
            sweep = f"rand{cv}_s{seed}"
            if rules.complete_rows(sweep) is not None:
                out[sweep] = ranking_block(sweep, base)
    for cv, _ in CVS:
        sweep = f"fit{cv}_s0"
        if rules.complete_rows(sweep) is not None and rules.complete_rows("fit0.0_s0") is not None:
            out[sweep] = ranking_block(sweep, "fit0.0_s0")
    wins = [out[f"rand0.75_s{s}"]["estimate"] > max(out[f"rand0.75_s{s}"]["peak"], out[f"rand0.75_s{s}"]["centroid"])
            for s in SEEDS if f"rand0.75_s{s}" in out]
    out["estimate_wins_at_075"] = int(sum(wins))
    out["seeds_at_075"] = len(wins)
    out["ranking_sentence_kept"] = len(wins) == 4 and sum(wins) >= 3
    return out


# ---------------------------------------------------------------------------------------------------------------------
# R29: coverage pooled over seeds, subject-clustered interval
# ---------------------------------------------------------------------------------------------------------------------

def pooled(cv: float, key: str, reps: int = 4000) -> dict | None:
    table = {}
    for seed in SEEDS:
        rows = rules.complete_rows(f"rand{cv}_s{seed}")
        if rows is None:
            return None
        for r in rows:
            table.setdefault(r["subject_id"], []).append(rules.covers(r, key))
    subjects = sorted(table)
    hits = np.array([sum(table[s]) for s in subjects], dtype=float)
    counts = np.array([len(table[s]) for s in subjects], dtype=float)
    rng = np.random.default_rng(20261210)
    draws = rng.integers(0, len(subjects), size=(reps, len(subjects)))
    shares = hits[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"covers": int(hits.sum()), "n": int(counts.sum()), "share": float(hits.sum() / counts.sum()),
            "low": float(np.quantile(shares, 0.025)), "high": float(np.quantile(shares, 0.975))}


def r29() -> dict:
    return {f"{cv}": {word: pooled(cv, key) for key, word in ((TAU, "tau"), (P, "p"))} for cv, _ in CVS}


# ---------------------------------------------------------------------------------------------------------------------
# R31: diagnosis groups; R32: the meal-gap filter; noise fallback count
# ---------------------------------------------------------------------------------------------------------------------

def r31() -> dict | None:
    from evaluation import cgmacros
    rows = rules.complete_rows("real")
    if rows is None:
        return None
    bio = cgmacros.load_bio()
    out = {}
    for group in ("normal", "prediabetic", "diabetic"):
        members = [r for r in rows if bio.get(r["subject_id"], {}).get("status") == group]
        out[group] = {"n": len(members), "tau_bounded": rules.n_bounded(members, TAU),
                      "p_bounded": rules.n_bounded(members, P),
                      "tau_median": float(np.median([math.exp(r["theta_ml"][TAU]) for r in members])),
                      "si_median": float(np.median([math.exp(r["theta_ml"][SI]) for r in members]))}
    return out


def r32() -> dict:
    from evaluation.cohort_data import load_cohort
    from evaluation.variants import isolate
    subjects = load_cohort("cgmacros", min_meals=10)
    out = {}
    for hours in (4.0, 6.0):
        kept = {s.subject_id: isolate(s, hours).n_meals for s in subjects}
        enough = sorted(k for k, n in kept.items() if n >= 10)
        entry = {"subjects": len(kept), "with_ten_meals": len(enough), "min_meals": int(min(kept.values())),
                 "median_meals": float(np.median(list(kept.values())))}
        rows = rules.complete_rows(f"gap{hours:g}_trace")
        if rows is not None:
            inner = [r for r in rules.interior(rows, TAU) if r["subject_id"] in enough]
            entry["tau_share_ten_meals"] = 100.0 * rules.n_bounded(inner, TAU) / len(inner) if inner else float("nan")
            entry["tau_interior_ten_meals"] = len(inner)
            entry["tau_share_all"] = rules.share_bounded_interior(rows, TAU)
        out[f"{hours:g}"] = entry
    return out


def r30() -> dict | None:
    """The iAUC Fisher spectrum at tolerance 1e-10 against the published one (A17 run with tolerances 1e-4 and 1e-10)."""
    from evaluation import numerics_check as nc
    from evaluation.results_io import largest_matching
    rows = list(largest_matching(nc.ANALYSIS_ID, lambda p: "1e-10" in p.get("by_tolerance", {})).values())
    if len(rows) < len(nc.units({**nc.default_config(), "n_subjects": 45})):
        return None
    rel, d_cos = [], []
    for r in rows:
        stored = np.sort(np.abs(np.asarray(r["stored_eigenvalues"], dtype=float)))
        tight = np.sort(np.abs(np.asarray(r["by_tolerance"]["1e-10"]["eigenvalues"], dtype=float)))
        rel.append(np.abs(tight - stored) / stored)
        d_cos.append(abs(r["by_tolerance"]["1e-10"]["cosine"]) - abs(r["stored_cosine"]))
    rel = np.asarray(rel)
    median = [float(v) for v in np.median(rel, axis=0)]
    return {"n": len(rows), "median_relative_change": median, "max_relative_change": [float(v) for v in rel.max(axis=0)],
            "median_abs_cosine_change": float(np.median(np.abs(d_cos))), "max_abs_cosine_change": float(np.max(np.abs(d_cos))),
            "kept": bool(max(median) < 0.10 and float(np.median(np.abs(d_cos))) < 0.01)}


def residue_baseline() -> dict | None:
    """The residue experiment without residue (trace objective, rate coordinates, random truths, exact carbohydrate)."""
    rows = rules.complete_rows("residual0_s0")
    if rows is None:
        return None
    out = {}
    for key, word in (("gastric_emptying", "ke"), ("carb_absorption", "ka")):
        inner = rules.interior(rows, key)
        out[word] = {"bounded": rules.n_bounded(inner, key), "interior": len(inner)}
    return out


def noise_before_after() -> dict | None:
    """Median sigma and rho of the trace noise model at the pilot fit and at the final estimate (random truths, seed 0)."""
    out = {}
    for cv in (0.0, 0.75):
        pilot, final = rules.complete_rows(f"rand{cv}_s0"), rules.complete_rows(f"rand{cv}_s0_final")
        if pilot is None or final is None:
            return None
        block = {}
        for label, rows in (("pilot", pilot), ("final", final)):
            sig = [r["noise"]["sigma"]["trace"] if isinstance(r["noise"]["sigma"], dict) else r["noise"]["sigma"]
                   for r in rows]
            block[label] = {"sigma": float(np.median(sig)), "rho": float(np.median([r["noise"]["rho"] for r in rows]))}
        out[f"{cv}"] = block
    return out


def noise_fallbacks() -> dict | None:
    rows = rules.complete_rows("rand0.0_s0")
    if rows is None:
        return None
    flags = [bool(r["replica_truth"]["noise"].get("fallback")) for r in rows]
    return {"fallback": int(sum(flags)), "n": len(flags)}


# ---------------------------------------------------------------------------------------------------------------------
# R33: direction of the logging-error shift; R34: the error-aware likelihood; R35: ten seeds
# ---------------------------------------------------------------------------------------------------------------------

ALL_SEEDS = tuple(range(10))


def sweep_block(rows: list[dict]) -> dict:
    return {"n": len(rows), "cover": rules.n_covers(rows, TAU), "cover_p": rules.n_covers(rows, P),
            "bounded": rules.n_bounded(rows, TAU), "shift": rules.shift(rows, TAU),
            "width": rules.median_width(rows, TAU), "rank": rules.rank(rows, TAU)}


def r33() -> dict | None:
    names = {"mean": "rand0.75_s0", "median": "rand0.75_s0_median", "under": "rand0.75_s0_under",
             "over": "rand0.75_s0_over"}
    rows = {k: rules.complete_rows(v) for k, v in names.items()}
    if any(r is None for r in rows.values()):
        return None
    out = {k: sweep_block(r) for k, r in rows.items()}
    mean = out["mean"]["shift"]
    out["under_logging_kept"] = out["median"]["shift"] < 0.5 * mean
    out["over_logging_named"] = out["over"]["shift"] >= 2 / 3 * mean and out["under"]["shift"] <= 1 / 3 * mean
    return out


def r34() -> dict | None:
    out = {}
    for cv in ("0.25", "0.75"):
        base, aware = rules.complete_rows(f"rand{cv}_s0"), rules.complete_rows(f"rand{cv}_s0_aware")
        if base is None or aware is None:
            return None
        out[cv] = {"base": sweep_block(base), "aware": sweep_block(aware)}
    gain = out["0.75"]["aware"]["cover"] - out["0.75"]["base"]["cover"]
    out["gain_075"] = gain
    out["verdict"] = ("restores" if out["0.75"]["aware"]["cover"] >= 38 else "partly" if gain >= 10 else "does not help")
    return out


def r35() -> dict:
    """The R22 statements over every seed that has all three sweeps (four before R35, ten after)."""
    seeds = {}
    for seed in ALL_SEEDS:
        blocks = {}
        for cv, word in CVS:
            rows = rules.complete_rows(f"rand{cv}_s{seed}")
            if rows is None:
                break
            blocks[word] = sweep_block(rows)
        else:
            seeds[seed] = blocks
    out = {"seeds": {str(k): v for k, v in seeds.items()}, "n_seeds": len(seeds)}
    if not seeds:
        return out
    b = list(seeds.values())
    out["near_nominal_every_seed"] = all(x["Zero"]["cover"] >= 41 for x in b)
    out["coverage_falls_every_seed"] = all(x["ThreeQuarter"]["cover"] < x["Zero"]["cover"] for x in b)
    out["bounded_falls_every_seed"] = all(x["ThreeQuarter"]["bounded"] < x["Zero"]["bounded"] for x in b)
    for cv, word in CVS:
        for key in ("cover", "cover_p", "bounded"):
            values = [x[word][key] for x in b]
            out[f"{word}_{key}_range"] = [min(values), max(values)]
        out[f"{word}_shift_range"] = [min(x[word]["shift"] for x in b), max(x[word]["shift"] for x in b)]
        out[f"{word}_rank_range"] = [min(x[word]["rank"] for x in b), max(x[word]["rank"] for x in b)]
    pooled_ = {}
    for cv, word in CVS:
        hits, counts, table = 0, 0, {}
        for seed in seeds:
            for r in rules.complete_rows(f"rand{cv}_s{seed}"):
                table.setdefault(r["subject_id"], []).append(rules.covers(r, TAU))
        subjects = sorted(table)
        h = np.array([sum(table[x]) for x in subjects], dtype=float)
        c = np.array([len(table[x]) for x in subjects], dtype=float)
        draws = np.random.default_rng(20261211).integers(0, len(subjects), size=(4000, len(subjects)))
        shares = h[draws].sum(axis=1) / c[draws].sum(axis=1)
        pooled_[word] = {"covers": int(h.sum()), "n": int(c.sum()), "share": float(h.sum() / c.sum()),
                         "low": float(np.quantile(shares, 0.025)), "high": float(np.quantile(shares, 0.975))}
    out["pooled_tau"] = pooled_
    return out


# ---------------------------------------------------------------------------------------------------------------------

def outcomes() -> dict:
    return {"R27": r27(), "R28": r28(), "R29": r29(), "R30": r30(), "R31": r31(), "R32": r32(),
            "R33": r33(), "R34": r34(), "R35": r35(),
            "noise": noise_fallbacks(), "residue": residue_baseline(), "noise_model": noise_before_after()}


def macros(result: dict | None = None) -> dict[str, str]:
    """Letters-only macro names for the paper (rerun_macros appends these)."""
    path = RESULTS / "stage5_outcomes.json"
    if result is None:
        if not path.exists():
            return {}
        result = json.loads(path.read_text())
    m: dict[str, str] = {}

    def num(name, value, fmt="d"):
        if value is None or (isinstance(value, float) and not math.isfinite(value)):
            return
        m[name] = format(value, fmt) if fmt != "d" else str(int(value))

    r27_ = result["R27"]
    if "real" in r27_:
        real = r27_["real"]
        num("resBdyRealN", real["n"])
        num("resBdyRealEstimate", real["estimate_on_boundary"])
        for word, w in (("tau", "Tau"), ("p", "P")):
            num(f"resBdyReal{w}Bounded", real[f"{word}_bounded"])
            num(f"resBdyReal{w}BoundedMixture", real[f"{word}_bounded_mixture"])
            num(f"resBdyReal{w}Closed", real[f"{word}_closed_on_boundary"])
    for cv, word in CVS:
        for seed, sword in zip(SEEDS, ("Zero", "One", "Two", "Three")):
            block = r27_.get(f"rand{cv}_s{seed}")
            if block:
                num(f"resBdyRand{word}Seed{sword}TauCoversMixture", block["tau_covers_mixture"])
                num(f"resBdyRand{word}Seed{sword}PCoversMixture", block["p_covers_mixture"])
                num(f"resBdyRand{word}Seed{sword}Estimate", block["estimate_on_boundary"])
                num(f"resBdyRand{word}Seed{sword}TauClosed", block["tau_closed_on_boundary"])
                num(f"resBdyRand{word}Seed{sword}PClosed", block["p_closed_on_boundary"])
                for key in ("tau", "p"):
                    k = "Tau" if key == "tau" else "P"
                    num(f"resBdyRand{word}Seed{sword}{k}Covers", block[f"{key}_covers"])
                    num(f"resBdyRand{word}Seed{sword}{k}Bounded", block[f"{key}_bounded"])
                    num(f"resBdyRand{word}Seed{sword}{k}BoundedMixture", block[f"{key}_bounded_mixture"])
    exact = [r27_[f"rand0.0_s{s}"]["tau_covers_mixture"] for s in SEEDS if f"rand0.0_s{s}" in r27_]
    p_exact = [r27_[f"rand0.0_s{s}"]["p_covers_mixture"] for s in SEEDS if f"rand0.0_s{s}" in r27_]
    three = [r27_[f"rand0.75_s{s}"]["tau_covers_mixture"] for s in SEEDS if f"rand0.75_s{s}" in r27_]
    if exact:
        num("resBdyMixMinCoverZero", min(exact)); num("resBdyMixMaxCoverZero", max(exact))
        num("resBdyMixMinPCoverZero", min(p_exact)); num("resBdyMixMaxPCoverZero", max(p_exact))
    if three:
        num("resBdyMixMinCoverThreeQuarter", min(three)); num("resBdyMixMaxCoverThreeQuarter", max(three))
    est = [r27_[k]["estimate_on_boundary"] for k in r27_ if k.startswith("rand") and isinstance(r27_[k], dict)]
    if est:
        num("resBdyRandEstimateMin", min(est)); num("resBdyRandEstimateMax", max(est))
    closed = [r27_[k][f"{w}_closed_on_boundary"] for k in r27_ if k.startswith("rand") and isinstance(r27_[k], dict)
              for w in ("tau", "p")]
    if closed:
        num("resBdyRandClosedMax", max(closed))

    r28_ = result["R28"]
    for cv, word in CVS:
        for kind, kword in (("estimate", "Estimate"), ("peak", "Peak"), ("centroid", "Centroid")):
            values = [r28_[f"rand{cv}_s{s}"][kind] for s in SEEDS if f"rand{cv}_s{s}" in r28_]
            if values:
                num(f"resConc{kword}{word}Min", min(values), ".2f")
                num(f"resConc{kword}{word}Max", max(values), ".2f")
        fit = r28_.get(f"fit{cv}_s0")
        if fit:
            for kind, kword in (("estimate", "Estimate"), ("peak", "Peak"), ("centroid", "Centroid")):
                num(f"resConcFit{kword}{word}", fit[kind], ".2f")
    num("resConcWins", r28_.get("estimate_wins_at_075"))
    num("resConcSeeds", r28_.get("seeds_at_075"))

    for cv, word in CVS:
        for key in ("tau", "p"):
            block = result["R29"].get(f"{cv}", {}).get(key)
            if block:
                k = "Tau" if key == "tau" else "P"
                num(f"resPool{k}{word}Pct", 100 * block["share"], ".0f")
                num(f"resPool{k}{word}Low", 100 * block["low"], ".0f")
                num(f"resPool{k}{word}High", 100 * block["high"], ".0f")
                num(f"resPool{k}{word}N", block["n"])

    if result.get("R31"):
        for group, gword in (("normal", "Normal"), ("prediabetic", "Pre"), ("diabetic", "Diab")):
            g = result["R31"][group]
            num(f"resGroup{gword}N", g["n"])
            num(f"resGroup{gword}TauBounded", g["tau_bounded"])
            num(f"resGroup{gword}PBounded", g["p_bounded"])
            num(f"resGroup{gword}TauMedian", g["tau_median"], ".0f")
            num(f"resGroup{gword}SIMedian", g["si_median"], ".2f")
    for hours, hword in (("4", "Four"), ("6", "Six")):
        g = result["R32"].get(hours)
        if g:
            num(f"resGap{hword}TenMeals", g["with_ten_meals"])
            num(f"resGap{hword}MinMeals", g["min_meals"])
            if "tau_share_ten_meals" in g:
                num(f"resGap{hword}TraceShareTen", g["tau_share_ten_meals"], ".0f")
    if result.get("R30"):
        r = result["R30"]
        num("resTightN", r["n"])
        num("resTightSmallestPct", 100 * r["median_relative_change"][0], ".0f")
        num("resTightSmallestMaxPct", 100 * r["max_relative_change"][0], ".0f")
        num("resTightCosMax", r["max_abs_cosine_change"], ".3f")
    if result.get("noise"):
        num("resNoiseFallback", result["noise"]["fallback"])
        num("resNoiseFallbackN", result["noise"]["n"])
    if result.get("residue"):
        for word, w in (("ke", "Ke"), ("ka", "Ka")):
            num(f"resResZero{w}BoundedCount", result["residue"][word]["bounded"])
            num(f"resResZero{w}BoundedN", result["residue"][word]["interior"])
    if result.get("noise_model"):
        block = result["noise_model"]["0.75"]
        for label, lword in (("pilot", "Pilot"), ("final", "Final")):
            num(f"resNoise{lword}Sigma", block[label]["sigma"], ".1f")
            num(f"resNoise{lword}Rho", block[label]["rho"], ".2f")
        change = abs(block["final"]["sigma"] - block["pilot"]["sigma"]) / block["pilot"]["sigma"]
        num("resNoiseSigmaChangePct", 100 * change, ".1f")
    if result.get("R33"):
        for kind, kword in (("mean", "Mean"), ("median", "Median"), ("under", "Under"), ("over", "Over")):
            b = result["R33"][kind]
            num(f"resDir{kword}Shift", b["shift"], ".2f")
            num(f"resDir{kword}Cover", b["cover"])
            num(f"resDir{kword}Bounded", b["bounded"])
            num(f"resDir{kword}PCover", b["cover_p"])
            num(f"resDir{kword}Rank", b["rank"], ".2f")
        num("resDirN", result["R33"]["mean"]["n"])
    if result.get("R34"):
        for cv, word in (("0.25", "Quarter"), ("0.75", "ThreeQuarter")):
            for kind, kword in (("base", "Base"), ("aware", "Aware")):
                b = result["R34"][cv][kind]
                num(f"resAware{kword}{word}Cover", b["cover"])
                num(f"resAware{kword}{word}PCover", b["cover_p"])
                num(f"resAware{kword}{word}Bounded", b["bounded"])
                num(f"resAware{kword}{word}Shift", b["shift"], ".2f")
                num(f"resAware{kword}{word}Width", b["width"], ".2f")
        num("resAwareGain", result["R34"]["gain_075"])
        num("resAwareN", result["R34"]["0.75"]["aware"]["n"])
    r35_ = result.get("R35") or {}
    if r35_.get("n_seeds"):
        num("resTenSeeds", r35_["n_seeds"])
        for cv, word in CVS:
            for key, kword in (("cover", "Cover"), ("cover_p", "PCover"), ("bounded", "Bounded")):
                low, high = r35_[f"{word}_{key}_range"]
                num(f"resTen{kword}{word}Min", low)
                num(f"resTen{kword}{word}Max", high)
            low, high = r35_[f"{word}_shift_range"]
            num(f"resTenShift{word}Min", low, ".2f")
            num(f"resTenShift{word}Max", high, ".2f")
            low, high = r35_[f"{word}_rank_range"]
            num(f"resTenRank{word}Min", low, ".2f")
            num(f"resTenRank{word}Max", high, ".2f")
            block = r35_["pooled_tau"][word]
            num(f"resTenPool{word}Pct", 100 * block["share"], ".0f")
            num(f"resTenPool{word}Low", 100 * block["low"], ".0f")
            num(f"resTenPool{word}High", 100 * block["high"], ".0f")
            num(f"resTenPool{word}N", block["n"])
        num("resTenNearNominalSeeds", sum(x["Zero"]["cover"] >= 41 for x in r35_["seeds"].values()))
        num("resTenFallsSeeds", sum(x["ThreeQuarter"]["cover"] < x["Zero"]["cover"] for x in r35_["seeds"].values()))
        num("resTenBoundedFallsSeeds",
            sum(x["ThreeQuarter"]["bounded"] < x["Zero"]["bounded"] for x in r35_["seeds"].values()))
    return m


def report(result: dict) -> str:
    lines = ["# Stage 5 rule outcomes (R27 to R35)", "", "Generated by `python -m evaluation.stage5`.", ""]
    r27_ = result["R27"]
    lines += ["## R27 boundary and mixture cutoff", "",
              f"- coverage statements kept (random-truth exact tau1 coverage at the mixture cutoff >= 38 on every seed): "
              f"{r27_.get('coverage_kept')}",
              f"- real-data p bounded change at the mixture cutoff: {r27_.get('real_p_change')} "
              f"(kept: {r27_.get('real_kept')})", ""]
    for name, block in r27_.items():
        if isinstance(block, dict):
            lines.append(f"- `{name}`: " + ", ".join(f"{k} {v}" for k, v in block.items()))
    r28_ = result["R28"]
    lines += ["", "## R28 ranking", "",
              f"- tau1_hat beats the better model-free feature at CV 0.75 on {r28_.get('estimate_wins_at_075')} of "
              f"{r28_.get('seeds_at_075')} seeds; sentence kept: {r28_.get('ranking_sentence_kept')}", ""]
    for name, block in r28_.items():
        if isinstance(block, dict):
            lines.append(f"- `{name}`: " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                                     for k, v in block.items()))
    lines += ["", "## R29 pooled coverage", "", "```", json.dumps(result["R29"], indent=1), "```",
              "", "## R30 Fisher at 1e-10", "", "```", json.dumps(result.get("R30"), indent=1), "```",
              "", "## R31 diagnosis groups", "", "```", json.dumps(result["R31"], indent=1), "```",
              "", "## R32 meal-gap filter", "", "```", json.dumps(result["R32"], indent=1), "```",
              "", f"Noise fallback: {result['noise']}", "",
              "## R33 direction of the logging-error shift", "", "```", json.dumps(result.get("R33"), indent=1), "```",
              "", "## R34 error-aware likelihood", "", "```", json.dumps(result.get("R34"), indent=1), "```",
              "", "## R35 seeds", "", "```", json.dumps(result.get("R35"), indent=1), "```", ""]
    return "\n".join(lines)


def main() -> int:
    result = outcomes()
    (RESULTS / "stage5_outcomes.json").write_text(json.dumps(result, indent=1))
    (ROOT / "REPORTS" / "rule_outcomes_stage5.md").write_text(report(result), encoding="utf-8")
    print(report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
