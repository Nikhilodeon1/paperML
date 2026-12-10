"""LaTeX tables for the TMLR manuscript, generated from stored results. No number here is typed by hand.

Written to `paper/generated/` (not `paper/`) because `lint_numbers` guards the prose in `paper/*.tex`, and a
generated table is by construction full of digits that came from an analysis.

  cohorts.tex           the cohorts: size, meals, sensor interval, window, carbohydrate source
  cohort_results.tex    replication: bound fractions, profile fractions, Fisher alignment, by cohort and box
  prediction_compact.tex held-out error by cell, CGMacros and Shanghai
  scorecard.tex         one line per hypothesis: question, origin, status
  register.tex          every hypothesis with its rule, origin and status (appendix)
  noise_budget.tex      the what-if noise budgets on the replica
  correlates.tex        subject-level correlates with Holm-adjusted p-values

The four tables of `tables_aistats` (bounds, profiles, ladder, comparisons) are regenerated as well.

Run:  python -m evaluation.tables_tmlr
"""
from __future__ import annotations

import json

import numpy as np

from evaluation import ladder, profile_lik, tables_aistats
from evaluation.hypotheses import evaluate_all, load_summary
from evaluation.results_io import ROOT

OUT = ROOT / "paper" / "generated"
STATUS_COLOR = {"met": "", "not met": ""}

TOPIC = {
    "H1": "Exchange structure of $\\ke$ and $\\ka$ under symbolic analysis",
    "H2": "The area is insensitive to timing at long windows",
    "H3": "Timing information rises along the ladder of observables",
    "H4": "The weakest Fisher direction is the exchange direction",
    "H5": "Bounded profile intervals: timing under iAUC and trace, $\\SI$ under iAUC",
    "H6": "A gradient diagnostic ranks parameters as the profile likelihood does",
    "H7": "Gradient fitting and grid search predict equally well",
    "H8": "The timing parameters add less than a margin to held-out iAUC error",
    "H9": "A full-trace objective lowers held-out iAUC error",
    "H10": "The gradient diagnostic's ranking is robust to start, box, scale and optimizer",
    "H11": "$\\tau_1$ and $p$ are identifiable under richer observables",
    "H12": "A tied-rate model predicts as well and identifies $\\tau_1$",
    "H13": "Replica with the model true: bounded $\\SI$ interval",
    "H14": "Replica to real held-out error ratio (noise budgets)",
    "H15": "Replication on the Shanghai and standardized-meal cohorts",
    "H16": "Saturation, carbohydrate-scale and noise sensitivity (exploratory)",
    "H17": "The replica result over five seeds",
    "H18": "$\\tau_1$ and $p$ under the trace, fitted-truth replica",
    "H19": "Synthetic recovery with random truths",
    "H20": "Prediction equivalence on the Shanghai cohort",
    "H21": "The coordinate estimates are likelihood optima",
    "H22": "A second model class (Dalla Man)",
    "H23": "The real-data results at a cutoff calibrated on the replica",
    "H24": "Replica with a smaller CGM noise scale",
    "H25": "Replica with exact carbohydrate",
    "H26": "Polished trace estimates are global optima (30 starts)",
    "H27": "The real-data trace fractions do not depend on the inner optimizer budget",
    "H28": "Calibration at low noise with exact carbohydrate, longer inner optimization",
    "H29": "Positive control: gut rates identified when the symmetry is broken by design",
    "H30": "The polished estimate is the optimum relative to the truth at low noise",
    "H31": "A converged inner solve keeps the true value inside the band at low noise",
    "H32": "The real-data trace fractions do not depend on the inner solver",
    "H33": "Calibration at low noise with a converged inner solver and a finer grid",
    "H34": "The real-data trace fractions do not depend on the grid resolution",
    "H35": "Calibration under carbohydrate error when the noise is re-estimated at the fit",
    "H36": "The carbohydrate-error pattern replicates on two more replica seeds",
    "H37": "A systematic carbohydrate error is absorbed by the insulin-action scale",
    "H38": "The carbohydrate-error pattern replicates on a replica built from the Shanghai cohort",
}


def origin(name: str) -> str:
    n = int(name[1:])
    if n <= 10:
        return "plan"
    if n <= 12:
        return "amendment one"
    if n <= 16:
        return "amendment four (post hoc)"
    if n <= 22:
        return "amendment five (post hoc)"
    if n == 23:
        return "amendment six (post hoc)"
    if n == 24:
        return "amendment seven (post hoc)"
    if n == 25:
        return "amendment eight (post hoc)"
    if n == 26:
        return "amendment nine (post hoc)"
    if n <= 28:
        return "amendment ten (post hoc)"
    if n <= 30:
        return "amendment eleven (post hoc)"
    if n <= 33:
        return "amendment twelve (post hoc)"
    if n == 34:
        return "amendment thirteen (post hoc)"
    return "amendment fourteen (post hoc)"


def _esc(text) -> str:
    return (str(text).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
            .replace(">=", r"$\ge$").replace("<=", r"$\le$").replace("->", r"$\to$"))


def _write(name: str, tex: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(tex, encoding="utf-8")


def _pct(x, digits: int = 0) -> str:
    return "--" if x is None else f"{100 * x:.{digits}f}"


# --------------------------------------------------------------------------------------------------

def cohorts_table() -> None:
    from evaluation.cohort_data import cohort_summary, load_cohort
    label = {"cgmacros": "CGMacros", "shanghai": "Shanghai", "hall": "Standardized meals"}
    rows = []
    for cohort, minimum in (("cgmacros", 10), ("shanghai", 10), ("hall", 5)):
        try:
            s = cohort_summary(load_cohort(cohort, min_meals=minimum))
        except Exception:
            continue
        if not s.get("n_subjects"):
            continue
        mp = s["meals_per_subject"]
        rows.append(f"{label[cohort]} & {s['n_subjects']} & {s['n_meals_total']} & "
                    f"{mp['median']:.0f} ({mp['min']:.0f}--{mp['max']:.0f}) & {s['sampling_min']:.0f} & "
                    f"{s['window_min']:.0f} & {s['carbs_g']['median']:.0f} \\\\")
    if not rows:
        return
    tex = ("\\begin{table}[t]\n\\centering\\small\n\\begin{tabular}{lrrcccr}\n\\toprule\n"
           "cohort & subjects & meals & meals per subject & sensor (min) & window (min) & median carbs (g) "
           "\\\\\n\\midrule\n" + "\n".join(rows) +
           "\n\\bottomrule\n\\end{tabular}\n\\caption{The cohorts after the selection rule (at least ten meals per "
           "subject, five for the standardized-meal cohort). Meals per subject: median (minimum--maximum). "
           "The Shanghai sensor samples every fifteen minutes; its stored five-minute grid is interpolated and "
           "trace objectives read the real samples only. Carbohydrate sources are described in the text.}\n"
           "\\label{tab:cohorts}\n\\end{table}\n")
    _write("cohorts.tex", tex)


def cohort_results_table() -> None:
    rows = []
    label = {"cgmacros": "CGMacros", "shanghai": "Shanghai", "hall": "Standardized meals"}
    for cohort in ("cgmacros", "shanghai", "hall"):
        for box in (1.0, 2.0):
            from evaluation import rules
            fisher = ladder.a4_results("iauc", box, cohort=cohort)
            sweep = f"iauc_box{box:g}" if cohort == "cgmacros" else f"iauc_{cohort}_box{box:g}"
            converged = rules.complete_rows(sweep)                  # converged profiles; one bound tolerance
            if not fisher or not converged:
                continue
            n = len(converged)
            keys = ("insulin_sensitivity", "gastric_emptying", "carb_absorption")
            pinned = {p: np.mean([r["distance_to_bound"][p] <= rules.INTERIOR for r in converged]) for p in keys}
            par = {p: {"fraction": rules.n_bounded(converged, p) / n} for p in keys}
            interior = {p: len(rules.interior(converged, p)) for p in keys}
            cos = np.array([ladder.trade_off_cosine(r["timing_block"]["weak_direction"],
                                                    r["theta_ml"]["gastric_emptying"],
                                                    r["theta_ml"]["carb_absorption"]) for r in fisher.values()])
            rows.append(
                f"{label[cohort]} & ${box:g}\\times$ & {n} & {_pct(pinned['insulin_sensitivity'])} / "
                f"{_pct(pinned['gastric_emptying'])} / {_pct(pinned['carb_absorption'])} & "
                f"{_pct(par['insulin_sensitivity']['fraction'])} / {_pct(par['gastric_emptying']['fraction'])} / "
                f"{_pct(par['carb_absorption']['fraction'])} & {interior['gastric_emptying']} / "
                f"{interior['carb_absorption']} & {_pct(np.mean(cos >= 0.8))} \\\\")
    if not rows:
        return
    tex = ("\\begin{table}[t]\n\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{llrcccc}\n\\toprule\n"
           "cohort & box & subjects & estimate on a bound (\\%) & bounded interval (\\%) & interior for $\\ke$ / $\\ka$ & "
           "$|\\cos|\\ge0.8$ (\\%) \\\\\n"
           " & & & $\\SI$ / $\\ke$ / $\\ka$ & $\\SI$ / $\\ke$ / $\\ka$ & & \\\\\n\\midrule\n" + "\n".join(rows) +
           "\n\\bottomrule\n\\end{tabular}\n\\caption{Replication of the identifiability result on three cohorts, "
           "iAUC objective, converged profiles. An estimate is on a bound when it lies within one percent of the box width "
           "of a bound, so the interior counts are the complement. The last column, from the first-stage fits, is the share of "
           "subjects whose weakest timing Fisher direction has "
           "an absolute cosine of at least $0.8$ with the exchange direction.}\n"
           "\\label{tab:cohortresults}\n\\end{table}\n")
    _write("cohort_results.tex", tex)


def prediction_compact_table(summary: dict) -> None:
    pred = summary.get("prediction", {}).get("cells")
    if not pred:
        return
    sh = summary.get("phase9", {}).get("h20", {}).get("metrics", {}).get("iauc", {}).get("cell_means", {})
    peak = summary.get("prediction_peak_time", {}).get("cells", {})
    trace = summary.get("prediction_trace_rmse", {}).get("cells", {})
    names = [("grad3", "gradient, three parameters"), ("grid3", "grid search, three parameters"),
             ("grad1", "gradient, $\\SI$ only"), ("grid1", "grid search, $\\SI$ only"),
             ("grad3_trace", "gradient, trace objective"),
             ("personal_mean", "personal mean"), ("population", "population default"),
             ("persistence", "persistence")]
    rows = []
    for key, label in names:
        if key not in pred:
            continue
        rows.append(f"{label} & {pred[key]['mean']:.0f} & {sh[key]:.0f} & " if key in sh else
                    f"{label} & {pred[key]['mean']:.0f} & -- & ")
        rows[-1] += (f"{peak[key]['mean']:.1f} & " if key in peak else "-- & ")
        rows[-1] += (f"{trace[key]['mean']:.1f} \\\\" if key in trace else "-- \\\\")
    tex = ("\\begin{table}[t]\n\\centering\\small\n\\begin{tabular}{lcccc}\n\\toprule\n"
           "cell & iAUC, CGMacros & iAUC, Shanghai & peak time, CGMacros & trace, CGMacros \\\\\n"
           " & (mg\\,dL$^{-1}$\\,min) & (mg\\,dL$^{-1}$\\,min) & (min) & (mg\\,dL$^{-1}$) \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\caption{Held-out mean absolute error (iAUC, "
           "peak time) and root mean squared error (trace) by cell; mean over subjects of the mean over "
           "five repeats of five-fold cross-validation. The Shanghai column is empty where the cell was not run.}\n"
           "\\label{tab:prediction}\n\\end{table}\n")
    _write("prediction_compact.tex", tex)


def scorecard_table(verdicts: dict) -> None:
    rows = [f"{name} & {TOPIC[name]} & {origin(name)} & {_esc(row['status'])} \\\\"
            for name, row in verdicts.items()]
    tex = ("\\begin{table}[t]\n\\centering\\small\n\\begin{tabularx}{\\linewidth}{lXp{0.2\\linewidth}p{0.17\\linewidth}}\n\\toprule\n"
           "& question & origin & status \\\\\n\\midrule\n" + "\n".join(rows) +
           "\n\\bottomrule\n\\end{tabularx}\n\\caption{Every hypothesis and its status, computed from the stored "
           "results by the rule written in the plan or the amendment (Appendix~\\ref{app:register}). "
           "Primary endpoints of the plan: H1, H3, H5, H7, H9.}\n\\label{tab:scorecard}\n\\end{table}\n")
    _write("scorecard.tex", tex)


PRIMARY = ("H1", "H3", "H5", "H7", "H9")
PREDICTION = ("H7", "H8", "H9")                # the pre-specified hypotheses about prediction
INCONCLUSIVE = ("inconclusive: the rule fires under the plan's formulation of the model but not under the simulator's")
NUMBER_WORDS = ("none", "one", "two", "three", "four", "five")


def _outcome(status: str) -> str:
    return INCONCLUSIVE if status == "formulation-dependent" else _esc(status)


def primary_tally(verdicts: dict) -> dict:
    statuses = [verdicts[n]["status"] for n in PRIMARY]
    tally = {"not met": statuses.count("not met"), "met": statuses.count("met"),
             "inconclusive": statuses.count("formulation-dependent")}
    if sum(tally.values()) != len(PRIMARY):
        raise ValueError(f"a primary endpoint has a status the caption has no word for: {statuses}")
    return tally


def plan_table(verdicts: dict) -> None:
    """The ten hypotheses fixed before any analysis, with their outcome, for the main text."""
    def row(name):
        mark = "$^\\dagger$" if name in PRIMARY else ""
        return f"{TOPIC[name]}{mark} & {_outcome(verdicts[name]['status'])} \\\\"

    names = [f"H{i}" for i in range(1, 11) if f"H{i}" in verdicts]
    identification = [row(n) for n in names if n not in PREDICTION]
    prediction = [row(n) for n in names if n in PREDICTION]
    tally = primary_tally(verdicts)
    h6, h10 = verdicts["H6"]["observed"], verdicts["H10"]["observed"]
    diagnostic = (
        "The gradient diagnostic (H6, H10) scores each parameter by the absolute gradient of the iAUC fit loss with "
        "respect to it, scaled by the width of its box and averaged over the $150$ Adam steps of the prediction fit, "
        "with components that push through an active bound set to zero. For H6 the median per-subject Spearman "
        "correlation of this score with the strength of the profile likelihood is "
        f"${h6['median_spearman_vs_profile']:.2f}$ on the real data (threshold $0.7$), and "
        f"${h6['synthetic_median_spearman']:.2f}$ on the random-truth replica, where it detects a flat profile with "
        f"an area under the ROC curve of ${h6['synthetic_auc']:.2f}$ (threshold $0.85$). For H10 the ranking of the "
        "three parameters is unchanged across boxes, parameterizations and optimizers, but not across five random "
        f"starts (median Kendall $\\tau$ ${h10['initialization']['median_of_mean_tau']:.2f}$, threshold $0.8$). ")
    lines = ["\\begin{table}[tbp]", "\\centering\\footnotesize",
             "\\begin{tabularx}{\\linewidth}{>{\\raggedright\\arraybackslash}X>{\\raggedright\\arraybackslash}p{0.36\\linewidth}}",
             "\\toprule", "hypothesis fixed before any analysis & outcome \\\\", "\\midrule",
             "\\multicolumn{2}{l}{\\emph{Identifiability and diagnostics}} \\\\"] + identification + [
             "\\midrule", "\\multicolumn{2}{l}{\\emph{Held-out prediction}} \\\\"] + prediction + [
             "\\bottomrule", "\\end{tabularx}",
             "\\caption{The ten hypotheses registered before any analysis, with the outcome of each under the "
             "procedure the plan specified. Each row states the claim the plan expected, so ``met'' means the result "
             "reached the threshold the plan set for that claim. Of the five primary endpoints "
             f"($\\dagger$), {NUMBER_WORDS[tally['not met']]} were not met, {NUMBER_WORDS[tally['met']]} was met, and "
             f"{NUMBER_WORDS[tally['inconclusive']]} was inconclusive. " + diagnostic +
             "Every analysis not listed here is exploratory.}",
             "\\label{tab:plan}", "\\end{table}"]
    _write("plan.tex", "\n".join(lines) + "\n")


def register_table(verdicts: dict) -> None:
    rows = [f"{name} & {origin(name)} & {_esc(row['rule'])} & {_esc(row['status'])} \\\\"
            for name, row in verdicts.items()]
    head = "\\toprule\n& origin & rule & status \\\\\n\\midrule\n"
    tex = ("{\\footnotesize\n\\begin{longtable}{lp{0.16\\linewidth}p{0.52\\linewidth}p{0.16\\linewidth}}\n"
           "\\caption{The hypothesis register: the rule as written in the plan or amendment, its origin, and the status "
           "computed from the stored results. The five primary endpoints of the plan are H1, H3, H5, H7 and H9.}"
           "\\label{tab:register}\\\\\n" + head + "\\endfirsthead\n" + head + "\\endhead\n" + "\n".join(rows) +
           "\n\\bottomrule\n\\end{longtable}\n}\n")
    _write("register.tex", tex)


def noise_budget_table(summary: dict) -> None:
    settings = summary.get("phase8", {}).get("h14", {}).get("settings", {})
    names = [("cgm_off_carb_0", "none", "none"), ("cgm_off_carb_025", "none", "25\\%"),
             ("cgm_on_carb_0", "on", "none"), ("cgm_on_carb_025", "on", "25\\%"),
             ("cgm_on_carb_05", "on", "50\\%")]
    rows = []
    for key, cgm, carb in names:
        d = settings.get(key, {})
        if not d.get("n"):
            continue
        rows.append(f"{cgm} & {carb} & {d['replica_grad3_mae']:.0f} & {d['replica_grid3_mae']:.0f} & "
                    f"{d['replica_personal_mean_mae']:.0f} & {d['ratio']:.2f} "
                    f"({d['ratio_ci95'][0]:.2f}--{d['ratio_ci95'][1]:.2f}) \\\\")
    if not rows:
        return
    real = next(iter(settings.values()), {}).get("real_grad3_mae")
    tex = ("\\begin{table}[t]\n\\centering\\small\n\\begin{tabular}{llcccc}\n\\toprule\n"
           "CGM noise & carbohydrate error & gradient & grid & personal mean & ratio to real \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\caption{What-if noise budgets: held-out iAUC "
           f"error of the replica (mg\\,dL$^{{-1}}$\\,min) under each noise setting. The real-data error of the "
           f"gradient fit is {real:.0f}. The ratio carries a bootstrap interval over subjects. The settings are not "
           "additive shares of the real error.}\n\\label{tab:noise}\n\\end{table}\n")
    _write("noise_budget.tex", tex)


def replica_factorial_table(summary: dict) -> None:
    """Replica seed 0 under CGM noise scales and carbohydrate error: coordinate profiles under the trace and iAUC."""
    p11 = summary.get("phase11", {})
    cells = [("25\\%", "1", p11.get("h24", {}).get("scales", {}).get("1")),
             ("25\\%", "0.5", p11.get("h24", {}).get("scales", {}).get("0.5")),
             ("25\\%", "0.25", p11.get("h24", {}).get("scales", {}).get("0.25")),
             ("none", "1", p11.get("h25", {}).get("scales", {}).get("1")),
             ("none", "0.25", p11.get("h25", {}).get("scales", {}).get("0.25"))]
    rows = []

    def pct(block, key):
        value = block.get(key, {}).get("fraction") if isinstance(block.get(key), dict) else None
        return "--" if value is None else f"{100 * value:.0f}\\%"

    for carb, scale, content in cells:
        if not content or not content.get("trace", {}).get("n"):
            continue
        t, i = content["trace"], content["iauc"]
        si = (i.get("S_I_interior") or {}).get("fraction")
        rows.append(f"{carb} & $\\times{scale}$ & {pct(t['tau1'], 'bounded_interior')} & "
                    f"{pct(t['p'], 'bounded_interior')} & {pct(t['tau1'], 'nominal_coverage')} & "
                    f"{pct(t['p'], 'nominal_coverage')} & {'--' if si is None else f'{100 * si:.0f}' + chr(92) + '%'} \\\\")
    if not rows:
        return
    tex = ("\\begin{table}[t]\n\\centering\\small\n\\begin{tabular}{llccccc}\n\\toprule\n"
           "carbohydrate & CGM & \\multicolumn{2}{c}{bounded, trace} & \\multicolumn{2}{c}{nominal coverage, trace} "
           "& bounded $\\SI$, iAUC \\\\\n"
           "error & noise & $\\tau_1$ & $p$ & $\\tau_1$ & $p$ & \\\\\n\\midrule\n"
           + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n\\caption{Replica seed zero under the estimated CGM noise "
           "scaled by the factor shown and with or without carbohydrate logging error. Bounded: share of interior subjects with "
           "a bounded 95\\% interval (trace: polished coordinate profiles; iAUC: $\\SI$). Nominal coverage: share of "
           "replica subjects whose true value lies inside the interval at a rise of 1.92. The first row is the replica of "
           "H13 and H18.}\n\\label{tab:factorial}\n\\end{table}\n")
    _write("replica_factorial.tex", tex)


def levels_table(summary: dict) -> None:
    sens = summary.get("phase9", {}).get("delta_sensitivity", {})
    rows = []
    for box in ("0.5x", "1x", "2x"):
        for level, d in sens.get(box, {}).get("levels", {}).items():
            par = d["parameters"]
            si = par["insulin_sensitivity"]
            rows.append(f"${box[:-1]}\\times$ & {level} & {d['delta']:.2f} & {si['interior_bounded']} / "
                        f"{si['interior_n']} ({_pct(si['interior_fraction'])}) & "
                        f"{_pct(par['gastric_emptying']['fraction'])} & "
                        f"{_pct(par['carb_absorption']['fraction'])} \\\\")
    if not rows:
        return
    tex = ("\\begin{table}[t]\n\\centering\\small\n\\begin{tabular}{lcccrr}\n\\toprule\n"
           "box & level (\\%) & rise $\\delta$ & $\\SI$ bounded, interior (\\%) & $\\ke$ bounded (\\%) & "
           "$\\ka$ bounded (\\%) \\\\\n\\midrule\n" + "\n".join(rows) +
           "\n\\bottomrule\n\\end{tabular}\n\\caption{Bounded profile intervals under iAUC at three interval "
           "levels, recomputed from the stored profiles. The rise $\\delta$ is half the corresponding quantile "
           "of $\\chi^2_1$.}\n\\label{tab:levels}\n\\end{table}\n")
    _write("levels.tex", tex)


def correlates_table(summary: dict) -> None:
    corr = summary.get("phase8", {}).get("stored", {}).get("correlates", {}).get("1x", {}).get("covariates", {})
    if not corr:
        return
    cov = {"n_meals": "number of meals", "carb_range": "carbohydrate range", "mean_iauc": "mean observed iAUC",
           "si_estimate": "$\\SI$ estimate"}
    out = {"si_bounded": "$\\SI$ interval bounded", "timing_pinned_upper": "timing rate on the upper bound",
           "si_max_rise": "rise of the $\\SI$ profile"}
    rows = []
    for c, cl in cov.items():
        cells = []
        for o in out:
            d = corr.get(c, {}).get(o, {})
            cells.append("--" if "spearman" not in d else
                         f"{d['spearman']:.2f} ({d['p']:.3f}; {d.get('p_holm', d['p']):.3f})")
        rows.append(f"{cl} & " + " & ".join(cells) + " \\\\")
    tex = ("\\begin{table}[t]\n\\centering\\small\n\\begin{tabular}{lccc}\n\\toprule\n covariate & "
           + " & ".join(out.values()) + " \\\\\n\\midrule\n" + "\n".join(rows) +
           "\n\\bottomrule\n\\end{tabular}\n\\caption{Spearman correlation across subjects at the primary box, "
           "with the raw and the Holm-adjusted $p$-values in parentheses. Exploratory.}\n"
           "\\label{tab:correlates}\n\\end{table}\n")
    _write("correlates.tex", tex)


def main() -> int:
    summary = load_summary()
    verdicts = evaluate_all(summary)
    for fn in (lambda: cohorts_table(), lambda: cohort_results_table(),
               lambda: prediction_compact_table(summary), lambda: plan_table(verdicts),
               lambda: register_table(verdicts), lambda: noise_budget_table(summary), lambda: replica_factorial_table(summary),
               lambda: levels_table(summary),
               lambda: correlates_table(summary)):
        fn()
    # the tables of the earlier asset set that the appendix reuses (bounds, profiles, ladder, comparisons)
    for fn in (tables_aistats.bounds_table, tables_aistats.profiles_table, tables_aistats.ladder_table,
               tables_aistats.prediction_table):
        fn(summary)
    # the caption of the reused comparison table says "pre-specified", but it also holds post hoc contrasts
    comparisons = OUT / "comparisons.tex"
    if comparisons.exists():
        comparisons.write_text(comparisons.read_text(encoding="utf-8").replace(
            "Pre-specified paired comparisons (negative: the first cell predicts better).",
            "Paired comparisons of held-out iAUC error on CGMacros, planned and post hoc (negative: the first cell "
            "predicts better; wins count subjects; Holm correction within the family)."), encoding="utf-8")
    print("tables:", ", ".join(sorted(p.name for p in OUT.glob("*.tex"))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
