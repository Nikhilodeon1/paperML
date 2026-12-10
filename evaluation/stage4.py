"""Outcomes and paper macros of Stage 4 (decision rules R20 to R25, recorded 9 December 2026 before the runs).

Every group is computed only from complete sweeps (`rules.complete_rows`); a group whose sweeps are not complete is
skipped and listed under `missing`. `macros()` feeds `evaluation.rerun_macros`; `main()` writes
`results/stage4_outcomes.json` and `REPORTS/rule_outcomes_stage4.md`.

Run:  python -m evaluation.stage4
"""
from __future__ import annotations

import json
import math

import numpy as np

from evaluation import rules
from evaluation.results_io import RESULTS, ROOT, largest_matching

TAU = "log_tau1"
P = "log_p"
CV_WORD = {0.0: "Zero", 0.25: "Quarter", 0.75: "ThreeQuarter"}
SEED_WORD = {0: "Zero", 1: "One", 2: "Two", 3: "Three"}
FACTOR_WORD = {1.0: "One", 1.25: "OneQuarter", 1.5: "OneHalf", 2.0: "Two", 3.0: "Three"}


def _rows(name: str, intervals: bool = True):
    return rules.complete_rows(name, intervals=intervals)


def _block(rows) -> dict:
    return {"n": len(rows), "cover": rules.n_covers(rows, TAU), "cover_p": rules.n_covers(rows, P),
            "bounded": rules.n_bounded(rows, TAU), "shift": rules.shift(rows, TAU),
            "width": rules.median_width(rows, TAU), "rank": rules.rank(rows, TAU)}


def at_truth(sweep: str) -> dict | None:
    """R20: the A27 summary of one sweep, or None if A27 has not covered all of its subjects."""
    from evaluation import converged_at_truth as ct
    done = largest_matching(ct.ANALYSIS_ID, lambda p, s=sweep: p.get("sweep") == s)
    if len(done) < len(ct.units({"sweep": sweep})):
        return None
    return ct.summarize({"sweep": sweep})


def outcomes() -> dict:
    out: dict = {"missing": []}

    # R20 ------------------------------------------------------------------------------------------------------
    r20 = {}
    for label, sweep in (("estimated", "fit0.0_s0"), ("quarter", "fit0.0_s0_noise0.25")):
        summary = at_truth(sweep)
        rows = _rows(sweep)
        if summary is None or rows is None:
            out["missing"].append(f"R20 {label}")
            continue
        r20[label] = {"at_truth": summary, "coverage": _block(rows)}
    if "estimated" in r20:
        agree = all(r20["estimated"]["at_truth"][c]["agrees"] for c in (TAU, P))
        r20["agrees_at_estimated_noise"] = agree
    if "quarter" in r20:
        r20["agrees_at_quarter_noise"] = all(r20["quarter"]["at_truth"][c]["agrees"] for c in (TAU, P))
    out["R20"] = r20

    # R21 ------------------------------------------------------------------------------------------------------
    r21 = {}
    for cv, word in CV_WORD.items():
        fixed, final = _rows(f"rand{cv}_s0"), _rows(f"rand{cv}_s0_final")
        if fixed is None or final is None:
            out["missing"].append(f"R21 cv {cv}")
            continue
        r21[word] = {"fixed": _block(fixed), "final": _block(final)}
    if "Zero" in r21 and "ThreeQuarter" in r21:
        r21["coverage_restored"] = r21["ThreeQuarter"]["final"]["cover"] >= 36
        r21["width_ratio_final"] = r21["ThreeQuarter"]["final"]["width"] / r21["Zero"]["final"]["width"]
        r21["intervals_widen_when_reestimated"] = r21["width_ratio_final"] >= 1.2
    out["R21"] = r21

    # R22 ------------------------------------------------------------------------------------------------------
    r22 = {}
    for seed in (0, 1, 2, 3):
        blocks = {}
        for cv, word in CV_WORD.items():
            rows = _rows(f"rand{cv}_s{seed}")
            if rows is None:
                out["missing"].append(f"R22 seed {seed} cv {cv}")
                break
            blocks[word] = _block(rows)
        else:
            r22[SEED_WORD[seed]] = blocks
    if r22:
        r22["near_nominal_every_seed"] = all(b["Zero"]["cover"] >= 41 for b in r22.values() if isinstance(b, dict))
        r22["coverage_falls_every_seed"] = all(b["ThreeQuarter"]["cover"] < b["Zero"]["cover"]
                                                for b in r22.values() if isinstance(b, dict))
        r22["bounded_falls_every_seed"] = all(b["ThreeQuarter"]["bounded"] < b["Zero"]["bounded"]
                                               for b in r22.values() if isinstance(b, dict))
        r22["width_not_larger_every_seed"] = all(b["ThreeQuarter"]["width"] <= b["Zero"]["width"]
                                                  for b in r22.values() if isinstance(b, dict))
    out["R22"] = r22

    # R23 ------------------------------------------------------------------------------------------------------
    r23 = {}
    try:
        r23["draw0"] = rules._dm_numbers("")
        r23["draw1"] = rules._dm_numbers("_s1")
    except Exception as error:                                   # noqa: BLE001 - a missing sweep is reported, not fatal
        out["missing"].append(f"R23 draw 1 ({type(error).__name__})")
    cv_rows = _rows("dm_cgm_cv0.25")
    if cv_rows is not None and "draw0" in r23:
        clean = {r["subject_id"]: r for r in rules._need("dm_clean", intervals=False)}
        pseudo = {i: math.exp(clean[i]["theta_ml"][TAU]) for i in clean}
        r23["cv025"] = {"n": len(cv_rows), "covers_pseudo": sum(rules.covers(r, TAU, pseudo[r["subject_id"]]) for r in cv_rows),
                        "bounded": rules.n_bounded(cv_rows, TAU),
                        "covers_generator": rules.n_covers(cv_rows, TAU)}
    else:
        out["missing"].append("R23 cv 0.25")
    if "draw1" in r23:
        r23["shift_kept"] = all(abs(r23[d]["median_bias_min"]) > 15 for d in ("draw0", "draw1"))
    out["R23"] = r23

    # R24 ------------------------------------------------------------------------------------------------------
    path = RESULTS / "phase22" / "a28_dose_response.json"
    if path.exists():
        dose = json.loads(path.read_text())
        r24 = {"seeds": {}}
        for seed, body in dose["seeds"].items():
            r24["seeds"][seed] = {k: v for k, v in body["summary"].items() if k not in ("n", "elapsed_s")}
        r24["stays_at_two"] = all(body["summary"]["2"]["iauc"]["median"] <= 1.10 for body in dose["seeds"].values())
        out["R24"] = r24
    else:
        out["missing"].append("R24")

    # R25 ------------------------------------------------------------------------------------------------------
    r25 = {}
    for label, name in (("exact", "iauc_rep_exact"), ("error025", "iauc_rep_s0"), ("noise_half", "iauc_rep_noise0.5"),
                        ("noise_quarter", "iauc_rep_noise0.25")):
        rows = _rows(name)
        if rows is None:
            out["missing"].append(f"R25 {label}")
            continue
        r25[label] = {"n": len(rows), "median_signed_log_error": rules.shift(rows, rules.SI)}
    out["R25"] = r25
    return out


def macros() -> dict[str, str]:
    m: dict[str, str] = {}
    num = lambda name, value, fmt=".0f": m.__setitem__(name, format(value, fmt))
    o = outcomes()
    for label, word in (("estimated", "Est"), ("quarter", "Quarter")):
        block = o["R20"].get(label)
        if not block:
            continue
        for coordinate, tag in ((TAU, "Tau"), ("log_p", "P")):
            c = block["at_truth"][coordinate]
            num(f"resAtTruth{word}{tag}N", c["n"])
            num(f"resAtTruth{word}{tag}GridAbove", c["grid_above"])
            num(f"resAtTruth{word}{tag}DirectAbove", c["direct_above"])
            num(f"resAtTruth{word}{tag}Overstates", c["grid_overstates"])
            num(f"resAtTruth{word}{tag}GridMedian", c["grid_median"], ".2f")
            num(f"resAtTruth{word}{tag}DirectMedian", c["direct_median"], ".2f")
        num(f"resAtTruth{word}CoverTau", block["coverage"]["cover"])
        num(f"resAtTruth{word}CoverP", block["coverage"]["cover_p"])
        num(f"resAtTruth{word}BoundedTau", block["coverage"]["bounded"])
        num(f"resAtTruth{word}Shift", block["coverage"]["shift"], ".2f")
    for word, body in o["R21"].items():
        if not isinstance(body, dict):
            continue
        for which, tag in (("fixed", "Fixed"), ("final", "Final")):
            b = body[which]
            num(f"resVar{tag}{word}Cover", b["cover"])
            num(f"resVar{tag}{word}Bounded", b["bounded"])
            num(f"resVar{tag}{word}Width", b["width"], ".2f")
            num(f"resVar{tag}{word}Shift", b["shift"], ".2f")
    if "width_ratio_final" in o["R21"]:
        num("resVarFinalWidthRatio", o["R21"]["width_ratio_final"], ".2f")
    for seed, body in o["R22"].items():
        if not isinstance(body, dict):
            continue
        for word, b in body.items():
            tag = f"{seed}{word}"
            num(f"resSeed{tag}Cover", b["cover"])
            num(f"resSeed{tag}Bounded", b["bounded"])
            num(f"resSeed{tag}Width", b["width"], ".2f")
            num(f"resSeed{tag}Shift", b["shift"], ".2f")
            num(f"resSeed{tag}Rank", b["rank"], ".2f")
    seeds = [body for body in o["R22"].values() if isinstance(body, dict)]
    if len(seeds) == 4:
        num("resSeedsN", len(seeds))
        for word in CV_WORD.values():
            for field, tag, fmt in (("cover", "Cover", ".0f"), ("bounded", "Bounded", ".0f"), ("width", "Width", ".2f"),
                                    ("shift", "Shift", ".2f"), ("rank", "Rank", ".2f")):
                values = [b[word][field] for b in seeds]
                num(f"resSeedsMin{tag}{word}", min(values), fmt)
                num(f"resSeedsMax{tag}{word}", max(values), fmt)
    for draw, tag in (("draw0", "DrawZero"), ("draw1", "DrawOne")):
        d = o["R23"].get(draw)
        if d:
            num(f"resDm{tag}Bias", d["median_bias_min"])
            num(f"resDm{tag}Pseudo", d["median_pseudo_min"])
            num(f"resDm{tag}Generator", d["median_generator_min"])
            num(f"resDm{tag}CoversPseudo", d["covers_pseudo"])
            num(f"resDm{tag}Bounded", d["bounded"])
            num(f"resDm{tag}RankPseudo", d["rank_with_pseudo"], ".2f")
    if "cv025" in o["R23"]:
        num("resDmCvCoversPseudo", o["R23"]["cv025"]["covers_pseudo"])
        num("resDmCvBounded", o["R23"]["cv025"]["bounded"])
        num("resDmCvN", o["R23"]["cv025"]["n"])
    for seed, body in o.get("R24", {}).get("seeds", {}).items():
        for factor, word in FACTOR_WORD.items():
            e = body[f"{factor:g}"]
            for target, tag in (("iauc", "Iauc"), ("peak", "Peak"), ("trace", "Trace")):
                base = f"resDose{tag}{word}Seed{SEED_WORD[int(seed)]}"
                num(base, e[target]["median"], ".2f")
                num(base + "Low", e[target]["low"], ".2f")
                num(base + "High", e[target]["high"], ".2f")
            num(f"resDoseErr{word}Seed{SEED_WORD[int(seed)]}", e["median_log_error"], ".2f")
    for label, word in (("exact", "Exact"), ("error025", "Error"), ("noise_half", "Half"), ("noise_quarter", "Quarter")):
        if label in o["R25"]:
            num(f"resSIBias{word}", o["R25"][label]["median_signed_log_error"], ".2f")
    sandwich = RESULTS / "phase20_amendment16" / "a24_sandwich_coverage.json"
    if sandwich.exists():                         # earlier protocol (15-point grid), fitted truths, seed 0; R21 reports it
        a24 = json.loads(sandwich.read_text())["cvs"]
        for cv, word in (("0.0", "Zero"), ("0.25", "Quarter"), ("0.75", "ThreeQuarter")):
            block = a24[cv]["summary"]["tau1"]
            num(f"resSand{word}Naive", block["naive_cov_pct"])
            num(f"resSand{word}Profile", block["sand_prof_cov_pct"])
            num(f"resSand{word}Wald", block["sand_wald_cov_pct"])
            num(f"resSand{word}Inflation", block["median_inflation"], ".2f")
    path = RESULTS / "phase22" / "a29_iauc_rectification.json"
    if path.exists():
        rect = json.loads(path.read_text())
        for scale, word in (("1", "Full"), ("0.5", "Half"), ("0.25", "Quarter")):
            if scale in rect:
                num(f"resRectPercent{word}", 100 * (rect[scale]["median_ratio"] - 1))
    return m


def main() -> int:
    o = outcomes()
    (RESULTS / "stage4_outcomes.json").write_text(json.dumps(o, indent=1, default=float))
    lines = ["# Stage 4 rule outcomes (generated by `python -m evaluation.stage4`)", ""]
    for key in ("R20", "R21", "R22", "R23", "R24", "R25"):
        lines += [f"## {key}", "```", json.dumps(o.get(key), indent=1, default=float), "```", ""]
    lines += ["## Missing", ", ".join(o["missing"]) or "none"]
    (ROOT / "REPORTS" / "rule_outcomes_stage4.md").write_text("\n".join(lines), encoding="utf-8")
    print("missing:", o["missing"] or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
