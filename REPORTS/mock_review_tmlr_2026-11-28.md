# Mock TMLR review, 28 November 2026

**Reviewed:** `paper/main.pdf` (27 pages, built 27 November), all pages, with the claims below checked against the code,
the manuscript's own tables, and the dataset descriptions. One reviewer: the assistant that helped write the paper, so
this is not an independent review. The draft predates most of the new reruns.

## Verdict

**Not ready to submit.** Sent as it is, I would expect rejection or a major revision.

TMLR asks two things:

1. **Are the claims supported by accurate, convincing, clear evidence?** Not yet. Some statements are wrong, one
   headline claim is contradicted by the paper's own table, cells are pending, and results come from two protocols.
2. **Would some of TMLR's audience be interested?** Yes, in my judgment: readers working on digital twins,
   identifiability, and evaluation of fitted models.

## What the paper does

It asks which of three personal parameters of a Bergman-type glucose simulator are determined by CGM data after meals,
and whether held-out prediction reveals the ones that are not. It uses profile likelihood, replicas with known truths,
a carbohydrate logging error sweep, and a Dalla Man generator as a misspecification control.

## Strengths

- A clear and useful question.
- Known-truth replicas, including truths drawn through the box. The finding that the bounded count can rise while
  coverage falls is the most interesting result.
- Wrong-corner fits are a concrete negative control for what held-out error can show.
- Decision rules written before the latest runs, and unmet hypotheses are reported.
- Result numbers are inserted by script.

## Critical: must fix before submission

**C1. The manuscript is unfinished and partly out of date.**
- `[pending]` cells in Table 3 (four-times box) and Table 5 (Shanghai).
- Sections 5.1, 5.2, 5.5, appendix D, and Table 11 use the earlier protocol. Appendix A.3 says so.
- The converged iAUC reruns already change a headline. At the 2x box, insulin sensitivity is bounded for 7 of 45, not
  24. Converged counts at 1x, 2x, 4x: S_I bounded 2, 7, 10; S_I interior 23, 34, 40; k_e interior 4, 13, 35; k_a
  interior 4, 5, 21; no gut rate bounded. Table 3, Section 5.2, and Table 11 print other values.
- Sentences saying experiments were not run are probably stale: perturbing p1, p2, n (5.2); sensor lag in the Bergman
  fit (5.5, 6.1); a fixed basal glucose and no overlapping meals (6.1). The queue includes these runs. Each sentence
  must be checked against the completed sweeps.

**C2. The fitted trace is defined wrongly.** Section 3.2 defines y(t) as the positive part, and appendix A.2 says the
trace is that smoothed positive part. The code fits the signed excursion; only the iAUC takes the positive part.
Appendix A also says it is generated from the code and "cannot disagree" with it. Fix both and remove that promise
unless the generator is corrected.

**C3. "Without widening the intervals" is contradicted by Table 6.** With fitted truths the median log width grows,
from 0.13 to 0.16 for tau1 and from 0.18 to 0.29 for p. It holds for tau1 with random truths. Qualify the abstract,
contribution 2, the Section 5.4 heading, and the discussion.

**C4. The held-out replica experiments do not state their input error.** The random-truth prediction replicas and the
wrong-corner fits use a carbohydrate CV of 0.25. Section 5.3, Table 4, the abstract, the introduction, and the
conclusion read as if inputs were exact.

**C5. The data description is wrong or incomplete.**
- "Free-living and self-logged" and, in C.1, "nutritionist-coded": breakfasts were protein shakes and lunches were
  restaurant meals designed to vary macronutrients; dinners were self-selected. I found no support for nutritionist
  coding in the dataset paper.
- 314 of 1640 meals are snacks.
- CGM: all traces come from the Dexcom G6 Pro, as 5-minute averages of linearly interpolated 1-minute rows; 52 meal
  windows include Libre rows. "Native sampling resolution" is not accurate.
- "No insulin measurement": fasting insulin exists. Say no meal-time insulin.

**C6. Shanghai medication is not addressed.** The dataset paper says it records patients' medications. The loader
reads fasting insulin for HOMA-IR and nothing about medication. Treated type 2 patients make fitted insulin
sensitivity and the "replication" hard to read. Describe the handling and its limits, or drop the cohort.

**C7. The model description is incomplete.** Appendix A.1 calls the other glucose terms numerically negligible. At the
corners and centre of the primary box they change glucose by under 0.1 mg/dL; at corners of the 2x and 4x boxes, by up
to 7 and 16 mg/dL (`evaluation/omitted_terms.py`). The fat and fibre divisor is the authors' heuristic unless they have
a source.

**C8. Results that qualify a recommendation are not discussed.**
- Table 4: S_I alone with population rates scores better on both unused targets (peak 1.03, trace 1.05) than the
  three-parameter fit (1.10, 1.15). The text and recommendation 4 ("score held-out targets that the fit did not use")
  do not say so. Passing such a target does not validate parameters.
- Not in the paper: guessing the box centre gives a median rate error of 0.25 against 0.53 for the fit (seed 0), and the
  fit is worse in 44 of 45 subjects (seed 1: 0.27 against 0.46, 38 of 45). This is the plainest evidence for the main
  claim.
- If Figure 5 or a successor plots population-rate fits against the three-parameter fit's rate error, say so.

## Major: a reviewer is likely to ask

**M1. Interpolated sensor samples.** The real-trace intervals and AR(1) whitening rest on interpolated, bin-averaged
data. Refit on the Dexcom readings themselves. Replicas do not test this. Not run.

**M2. No remedy is tested.** The paper shows that logging error breaks coverage and stops there. Expect: does a
likelihood that treats carbohydrate as uncertain restore it? Either test one or narrow the claims and say it is open.
The queue's regression-calibration runs address a different question, the typical under-logging of unit-mean noise
(median multiplier 0.80 at CV 0.75); report them once checked.

**M3. Thin uncertainty.** Coverage counts in Table 6 have no intervals, there are two random-truth seeds and one
fitted-truth seed for the sweep, and one cohort carries the headline numbers. Add Wilson intervals and the extra
fitted-truth seeds.

**M4. Area and trace are compared on different quantities.** tau1 was not profiled under the iAUC in the final
protocol.

**M5. Hard to read.**
- Sections 5.2 and 5.5 are walls of numbers. 5.1 mixes Fisher, profiles, and symbolic analysis.
- Table 2 (the hypothesis register) interrupts the setup before any result.
- No study design diagram or plain table of experiments, replica kinds, and terms.
- Figures 1 and 2 are small and dense. 14 tables and 9 figures; move or cut those no claim depends on.
- Section 4's "three predictions ... none holds in full" rests on earlier-protocol runs.

**M6. Novelty.** Flip-flop kinetics and practical non-identifiability are known, as the paper says. Lead with what is
new: held-out error does not reveal the problem, logging error moves intervals off the truth, and the bounded count is
not a safe signal.

## Minor

- Appendix D, "A clinical correlation is not a check", refers to a "separately trained simulation-based estimator" that
  the paper never introduces.
- Appendix E says commands for every experiment are listed in the archive's release notes. I found no such file. The
  three-subject smoke test (`reproduce_pipeline.py --quick`) does not include the new queue or rules, and I did not run
  it. Write the notes and run the test, or change the text.
- Appendix D.5 narrates the old solver. Rewrite around the final protocol.
- The abstract says three cohorts; every headline number is CGMacros.
- Twelve references were checked for existence only.
- The AI-use statement says the model drafted the main sections. It must stay accurate after the authors' rewrite.

## Order of work

1. Merge all pod results, check completeness, apply the decision rules.
2. Fix C2 to C8 (text; no new runs).
3. Replace old-protocol numbers, resolve every pending cell and stale "not run" sentence.
4. Decide M1 and M2; run what is chosen.
5. Restructure for readability (M5, M6).
6. Authors: rewrite, check references, AI statement, outside reader, anonymity.

## After the fixes

The question and the replica design could meet TMLR's two criteria if every claim is then matched to a completed run.
M1 and M2 are the requests I think most likely. I cannot estimate the chance of acceptance.
