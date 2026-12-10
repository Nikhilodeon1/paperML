# Decision rules for the pending and planned runs

Written on 26 November 2026, after the reviewer's second-round plan (`REPORTS/reviewer_plan_2026-11-26.md`) and before
any result named below was summarised. Each rule says what the paper will claim under each outcome. A rule may be
tightened later only if the change is recorded here with its date and reason; no rule is loosened after its result is
seen.

## What had already been seen

- Complete and read: real CGMacros and standardized-meal trace sweeps; fitted truths (seed 0) at CV 0 and 0.25;
  random truths (seeds 0 and 1) at CV 0, 0.25 and 0.75; the unperturbed iAUC replica; all old-protocol results already
  in the paper.
- On disk but only counted, never summarised or opened: partial units of fitted truths seed 0 at CV 0.75 (11 of 45,
  run on the authors' machine), Shanghai real traces (30 of 87) and the `glucose_effectiveness` 0.7 perturbation
  (23 of 45). Run-time lines of those logs were seen; no parameter value, interval or coverage was.
- Not yet downloaded: everything else.

## Common definitions

`tau1`, coverage, bounded, narrow, interior and signed log error are as defined in the paper and in
`evaluation/coverage_metrics.py`. "Shift" is the median over all subjects of log estimate minus log truth for `tau1`.
A sweep is used only when `evaluation.manifest` reports it complete.

## Stage 1: pending runs

**R1. Fitted truths, seed 0, CV 0.75.** If the shift is larger than at CV 0.25 (0.064), the account stands: one shift
toward slower absorption closes intervals near the lower edge and opens them mid-range. Otherwise the paragraph that
explains the two directions is cut, and only the observation that bounded counts moved in opposite directions between
CV 0 and 0.25 is kept. Separately, if coverage at CV 0.75 is not lower than with exact inputs, the sentence "coverage
falls on every truth set" is replaced by the counts per truth set.

**R2. Fitted truths, seeds 1 and 2, CV 0 and 0.75.** Each seed agrees if coverage is lower and the shift is larger at
CV 0.75 than at CV 0. If both agree, the paper says the pattern held on every fitted-truth seed run. If either does not,
the paper reports the disagreement as seed dependence, with the counts.

**R3. Shanghai replica, CV 0 and 0.75.** It replicates if coverage is lower and the shift larger at CV 0.75 than at
CV 0; then one sentence says so. If not, it is reported as a limit on generality in Limitations. In either case, if
coverage with exact inputs is below 80%, the near-nominal best case is stated for CGMacros only. Shanghai real-data
counts are reported whatever they are.

**R4. Pod perturbation runs (old protocol).** These ran with the 15-point grid and fixed-step solver. They are not
reported; the converged rerun under R8 replaces them.

## Stage 2: one protocol (L-BFGS-B at every point, 29-point grid, polished estimates)

A note on direction: at a fixed reference value, solving the inner problem further can only lower a profile, which can
only remove bounded intervals. The rerun also changes the estimate (polishing), the grid, and the reference, so counts
can move either way. These are reruns, not relabels.

**R5. iAUC, rates, boxes 1x, 2x, 4x.** If no interval for k_e or k_a is bounded at any width, the abstract keeps its
statement. If any is bounded at 2x or 4x only, the abstract says "at most X of 45" and keeps the zero statement for the
primary box. If any is bounded at the primary box, the abstract states the count and the zero statement is removed.

**R6. S_I counts.** The claim stays "box-dependent" if the bounded count differs between the primary box and either wider
box. If the three counts are equal, "box-dependent" is removed. All counts are reported.

**R7. S_I replica (seeds 0 to 4) and noise variants.** Reported as they come out. The sentence that the bias is also
present with exact carbohydrate stays only if the exact-input shift has the same sign and at least half the size of
the shift at CV 0.25. The bias is attributed to boundary pinning only if the median shift among estimates not on a bound
is below one third of the overall median shift in absolute value; otherwise it is listed as unexplained.

**R8. Fixed-constant perturbations (p1, p2, n at 0.7 and 1.3; gamma and p3 as before).** The paper says a constant
materially affects S_I if its perturbation moves S_I coverage by 15 percentage points or more from the unperturbed
replica, or changes the median signed log error of S_I by 0.2 or more. If any perturbation yields a bounded k_e or k_a
interval, the count is reported next to the claim under R5.

**R9. Centroid (coordinates).** If tau1 is bounded for at least half of interior subjects, the sentence that the
centroid did not deliver what the moment argument promises is removed and the information-limit reading is rewritten.
Otherwise it stays, with the new count.

**R10. Residual gut content (10%, and the 0%, 5%, 20% dose points).** The information-limit reading is rewritten if at
10% both k_e and k_a are bounded for at least half of interior subjects with coverage of at least 90% (the original
positive-control criterion). Otherwise it stays, with the new counts. If this rerun cannot be completed, the residual-gut
argument is cut rather than labelled.

**R11. Dalla Man generator.** Bounded counts, coverage of the pseudo-true tau1 and coverage of the generator's value are
reported. "No interval covers the generator's value" stays only if the count is zero; otherwise the count is given. The
sentence that intervals fall short about the estimator's own target stays only if pseudo-true coverage among bounded
intervals is below 90%. The Dalla Man model fitted to real data under iAUC is rerun if the code allows it; otherwise its
claim is cut.

**R12. Exact-domain results** are deleted whatever any rerun would show.

## Stage 3: experiments that can change claims

**R13. Regression calibration on the random-truth replica (seeds 0 and 1, CV 0.25 and 0.75).** The calibrated carbohydrate
value is E[X | W] under a lognormal model for the true load X, with the mean and variance of log X estimated per subject
from the logged loads W and the error CV taken as known (variance of log X floored at 1e-4). Intervals are not otherwise
corrected. The attenuation account is called **supported** if, at CV 0.75 on both seeds, calibration removes at least half
of the absolute shift and recovers at least half of the coverage lost relative to exact inputs. In any other case the paper
says the mechanism was not established, and reports the counts. Knowing the CV makes this a best case for the remedy, and
the paper says so.

**R14. Isolated meals** (more than 4 h since the previous logged meal; 6 h as a second cut; subjects keep at least 10
meals). Overlap is called material if any k_e or k_a iAUC interval becomes bounded, or if the share of interior subjects
with a bounded trace tau1 interval differs by 15 percentage points or more from the same subjects with all meals.
Otherwise one sentence reports that the result did not depend on it.

**R15. Subject-specific basal glucose.** Same criterion as R14, against the 90 mg/dL runs, for CGMacros and Shanghai.

**R16. Sensor lag in the Bergman fit.** Run only if it needs a small code change. If run, the change in the Dalla Man
bias is reported. If not run, it is stated as a limitation.

## Reporting rules

**R17. The 0.99 ratio.** "Floor" is renamed "true-parameter reference", because a fit can absorb input error through S_I
and so can beat the true parameters. A bootstrap interval is reported with the ratio.

**R18. Rank correlation** is shown as a function of CV, and no recommendation to rank subjects is made for real data.

## Recorded changes

- 26 November 2026, before any Stage 2 sweep was run or inspected (applies to R5 to R10): Stage 2 profile grids stop at
  the edge of the box (`extension_points` 0). Earlier iAUC runs added six points beyond the upper bound for k_e and k_a,
  and the reference value of the in-box interval was taken over those points too. With the extension a lower value
  outside the box can change the in-box class. This is a tightening of the protocol, not of any outcome rule. One
  solver-health test of one subject was run before this note; it printed solver status and run time, no class.

## Outcomes

- **R1 (applied 26 November 2026; sweep complete, 45/45).** The shift of `tau1` at CV 0.75 is 0.187, larger than 0.064 at
  CV 0.25: **the two-direction account stands.** Coverage at CV 0.75 is 6 of 45 against 44 of 45 with exact inputs, so
  "coverage falls on every truth set" stays. Fitted truths, seed 0, CV 0 / 0.1 / 0.25 / 0.5 / 0.75: coverage 44, 43, 32,
  15, 6; bounded 6, 13, 22, 28, 28; shift 0.016, 0.030, 0.064, 0.126, 0.187.
- A solver change was recorded before any Stage 2 sweep ran: a grid point where L-BFGS-B stops without success is now
  also solved from two other starting points and the lowest value kept (`lbfgsb_restarts` = 2). On one test subject all
  39 such points had stopped on a failed line search; restarting in place gained nothing, and another start lowered one
  point by 0.31. The solver test printed solver status and loss differences only.

- **The trace sweeps are rerun too (recorded 26 November 2026, before the rerun).** The solver test found that the problem
  is not specific to iAUC: on one unit of a trace sweep already run without restarts, 3 flagged points could be lowered
  by up to 0.94 by an independent method, and with restarts none remained. So every number of Section 5.4 is replaced by
  the rerun with `lbfgsb_restarts` = 2, whatever it shows. The trace results seen so far (including the R1 outcome
  above) came from the solver without restarts; R1 to R3 are applied again to the rerun. The fitted-truth runs of seeds
  1 and 2 and the Shanghai runs without restarts are not used for any claim.

**R19. Statements of Section 5.4, applied to the rerun.**
"With exact inputs the intervals are close to nominal" stays if the `tau1` interval covers the truth in at least 41 of 45
subjects on both random-truth seeds; otherwise the counts are stated without that phrase. "Coverage falls with logging
error on every truth set" stays if coverage at CV 0.75 is below coverage with exact inputs on every truth set run.
"Without widening the intervals" stays if the median log width at CV 0.75 is not larger than with exact inputs on both
random-truth seeds. "A bounded count moves in opposite directions" stays if bounded `tau1` counts rise from CV 0 to 0.25
on fitted truths (seed 0) and fall from CV 0 to 0.75 on both random-truth seeds. The ordering statement stays if rank
correlation at CV 0.75 is at least 0.6 on both random-truth seeds.
- **Definitions for the new experiments (recorded 26 November 2026, before any of them ran).**
  *R11:* the Dalla Man control is run through the same pipeline as every other replica (coordinate trace fit, search
  rectangle, converged profiles) in place of the exact-domain code of the earlier control. One parameter distribution and
  one random stream, the same sampler as that control; sensor noise is the subject's own, as in the other replicas; fat
  and fibre are set to zero in the fitted model because the Dalla Man gut takes only the carbohydrate load. The
  pseudo-true `tau1` is the polished estimate on the noise-free output.
  *R13:* only the logged carbohydrate given to the fit is replaced; the truth and the noise are unchanged.
  *R14:* gaps are hours since the previous logged meal of any kind. The comparison is with the same subjects using all
  their meals; for the iAUC it is made at the primary box.
  *R15:* a subject's basal glucose is the median over their meals of the mean glucose in the 30 minutes before the meal,
  used in the fitted model's basal term, insulin-secretion threshold and starting state.
  *R16:* the lag is first order with a fixed time constant of 10 minutes (not the generator's per-subject delay), applied
  inside the fitted model. It is run on the noise-free and noisy Dalla Man replicas only. `p2` is not freed.
  *Window sweep:* iAUC at 60, 90 and 120 minutes, primary box; 180 minutes is the main run. If any `k_e` or `k_a`
  interval is bounded at a shorter window, the statement "at windows from 60 to 180 minutes" is replaced by the counts.

## Change record

- **28 November 2026, after the runs; no rule or threshold changed.** The rules script stopped at R11 because the
  noise-free Dalla Man sweeps have profiles classed bounded although no grid point lies below the threshold: without
  noise those profiles are narrower than the grid spacing (`dm_clean`: 1 profile; `dm_clean_lag`: 10). The stored
  endpoints of such a profile are inverted and are not an interval. R11 and R16 read only the point estimates of the
  noise-free sweeps (the pseudo-true value), so the script now skips the interval check for those two loads. It still
  applies to every sweep whose intervals are read. No interval, coverage, or bounded count of a noise-free sweep may be
  reported.

## Stage 4: checks asked for by the second mock review

Recorded 9 December 2026, before any of these sweeps was run or opened. They answer the review in
`REPORTS/mock_review_tmlr_2026-12-09.md`. All sweeps are the converged protocol; names are in `evaluation.manifest`
(`stage4_sweeps`). Sweeps run on the authors' machine, not on the pods; results are gitignored as before.

- **R20. Does the converged protocol agree with direct solves at the truth?** Sweeps `fit0.0_s0` (estimated noise, exact
  carbohydrate) and `fit0.0_s0_noise0.25` (a quarter of the noise). For each subject and each of `tau1` and `p`, the excess
  of the profile at the true value is read off the stored grid and also computed directly (L-BFGS-B, other coordinates
  free, started at the estimate and at the truth). The converged protocol "agrees" at a noise level if the grid reading
  exceeds the cutoff 1.92 in no more subjects than the direct solve plus two (of 45), for both coordinates. If it
  agrees at the estimated noise and not at a quarter of it, the paper states that coverage counts hold at the estimated
  noise only and gives both counts. If it does not agree at the estimated noise, the corrected (direct-solve) counts are
  reported next to every coverage count of Section 5.4 and the abstract's wording is changed to match them.
- **R21. Variances re-estimated per fit.** Sweeps `rand0.0_s0_final`, `rand0.25_s0_final` and `rand0.75_s0_final`
  (`noise_source = final`: the noise model is rebuilt from the residuals of the fit being profiled). If `tau1` coverage
  at CV 0.75 is at least 36 of 45 (80%), the paper says that the undercoverage under logging error comes from fixing the
  variances, and the abstract is changed to say so. Otherwise the paper says that re-estimating the variances does not
  restore coverage. Independently, "the intervals do not widen" is kept only if the median log width at CV 0.75 is below
  1.2 times the width at CV 0 under re-estimation; otherwise the sentence says they widen when the variances are
  re-estimated and not when fixed. The earlier-protocol sandwich-variance check (A24) is reported as such, whatever it shows.
- **R22. Two more random-truth seeds.** Sweeps `rand{0.0,0.25,0.75}_s{2,3}`. Every statement of R19 is re-evaluated over
  four seeds. "Close to nominal with exact inputs" stays only if `tau1` covers in at least 41 of 45 on every seed; else
  the counts per seed are given and the phrase is dropped. "Coverage falls with logging error" stays only if coverage at
  CV 0.75 is below the exact-input coverage on every seed. "Bounded counts fall from CV 0 to 0.75 on random truths"
  stays only if it holds on every seed. Otherwise each is replaced by the range over seeds.
- **R23. Dalla Man generator.** Sweeps `dm_clean_s1` and `dm_cgm_s1` (a second draw of generator parameters, stream seed 1)
  and `dm_cgm_cv0.25` (seed 0 with logged carbohydrate error of CV 0.25). The 33-minute median shift is restated as a
  range over the two draws; it is kept as "tens of minutes" only if the median absolute difference between the
  pseudo-true Bergman `tau1` and the generator's `tau1` exceeds 15 minutes on both draws. Coverage of the pseudo-true
  value with and without logging error is reported, and no claim is made about their order unless the counts differ by
  more than five of 45.
- **R24. A positive control for the held-out iAUC (new analysis A27).** On the random-truth replicas of seeds 0 and 1, both
  rates are set to the true value times a factor m in {1.25, 1.5, 2, 3} (clipped to the box), `S_I` is refitted on the
  training folds as for the corners, and the held-out iAUC, peak time and trace errors are divided by the reference error
  as in Table 3, with bootstrap intervals over subjects. "Held-out area error does not reveal wrong rates" stays as
  written if the median iAUC ratio at m = 2 is at most 1.10 on both seeds. If it is above 1.10 at some m at or below 2,
  the statement names the smallest such m on each seed as the size of rate error the held-out area detects. Intervals for
  every ratio of Table 3 are added whatever they show.
- **R25. The S_I bias on the exact-model replica.** The signed log error of `S_I` on `rand0.0_s0` and `rand0.0_s1` is
  tabulated by tercile of the true `S_I`, by whether the `tau1` estimate is on the wall of the box, and by tercile of the
  subject's number of meals. Reporting only: the sentence "cause not established" is replaced by a named cause only if one
  of these splits moves the median bias by at least 0.1 in log units between its extreme groups.
- **R26. The ordering claim.** The abstract and conclusion state which truth set the correlation 0.9 belongs to, and add the
  fitted-truth value, whatever else is found.

- **9 December 2026, R25 extended after one look at stored numbers; no threshold changed.** After R25 was written, the
  median signed log error of `S_I` on the exact-input iAUC replicas was read from the stored sweeps at three sensor-noise
  scales (`iauc_rep_exact`, `iauc_rep_noise0.5`, `iauc_rep_noise0.25`): -0.20, -0.01 and +0.05. That is a split by sensor
  noise, which R25 did not list, and it moves the bias by more than 0.1, so the rule's own criterion names sensor noise
  as the cause. To test the mechanism (the iAUC keeps only the positive part of the excursion, so noise inflates it),
  `evaluation/iauc_rectification.py` (A29) measures the ratio of the observed iAUC to the noise-free iAUC at the same
  three scales. The tercile and meal-count splits on the trace replicas were also read (bias -0.07 to -0.16 within
  groups, no split above 0.1 that held on both seeds) and are not reported as a cause. The paper says which of these was
  planned and which was added.
- **9 December 2026, A27 inputs.** A27 (`evaluation/converged_at_truth.py`) takes the sweeps `fit0.0_s0` and
  `fit0.0_s0_noise0.25`. It was smoke-tested on one subject of `fit0.0_s0` (excess at the true value 0.12 on the grid and
  0.06 directly for `p`) before the full run; that subject is included in the full run.
- **9 December 2026, R23 code fix before any valid R23 result.** The first `dm_clean_s1` and `dm_cgm_s1` runs drew the
  same Dalla Man parameters as seed 0, because the generator seeded its draw by subject alone; their pseudo-true values
  equal those of `dm_clean`, so they were a second noise draw, not a second parameter draw. `dm_cgm_cv0.25` failed
  because the generator refused any logging error. `dm_generator.sample_parameters` now takes a draw number (draw 0 is
  the unchanged stream of every earlier run; the replica seed selects it), and the Dalla Man replica now accepts a
  logging error, applied to the logged load after the generator has used the true load. The three result directories
  were moved out of `results/` and the three sweeps are rerun. R23 itself is unchanged.

## Stage 5: checks asked for by the third mock review (written 10 December 2026, before any of these numbers were read)

The third review (`REPORTS/mock_review_tmlr_2026-12-10.md`) asked for the analyses below. Those marked *stored* use
results already on disk; those marked *new run* need sweeps that had not been run when this section was written.

- **R27. The tied-rate boundary (stored).** For every converged trace-coordinate sweep used in the paper (real CGMacros,
  `rand{0,0.25,0.75}_s{0..3}`, `fit{0,0.25,0.75}_s0`), count the estimates on the boundary `p = tau1^2 / 4` and the
  interval endpoints reached while the inner optimum sits on that boundary. Recompute bounded counts and coverage with
  the cutoff of a 50:50 mixture of chi-square(0) and chi-square(1), 1.353, as well as 1.921. The paper keeps its
  coverage statements if random-truth exact-input coverage of `tau1` at the mixture cutoff stays at or above 38 of 45
  on every seed, and the real-data bounded statements if the bounded count of `p` changes by at most 5 subjects;
  otherwise the affected sentence reports both cutoffs.
- **R28. Ranking against model-free features (stored plus simulation of the stored replicas).** For random truths
  (seeds 0 to 3, CV 0, 0.25, 0.75) and fitted truths (seed 0), compute the probability that a random pair of subjects is
  ordered the same way by the estimate and by the truth (concordance, from Kendall's tau), for `tau1_hat` and for two
  features that use no model and no carbohydrate value: each subject's median time to the glucose peak and median
  excursion centroid over its replica meals. The ranking sentence of the abstract and discussion stays only if the
  concordance of `tau1_hat` at CV 0.75 exceeds that of the better feature on at least 3 of the 4 seeds; otherwise it
  says that a model-free feature ranks subjects at least as well.
- **R29. Pooled coverage (stored).** Coverage of `tau1` and `p` pooled over seeds 0 to 3 at each CV, with a bootstrap
  interval that resamples subjects (all seeds of a subject together). Reporting only.
- **R30. Fisher information at a tight tolerance (new run if it takes under five minutes).** Recompute the iAUC Fisher
  spectrum at relative and absolute tolerance 1e-10 for every CGMacros subject. The sentence on the eigenvalues stays if
  the median relative change of each eigenvalue from the published tolerance is under 10% and the median cosine with
  the exchange tangent changes by under 0.01; otherwise the smallest eigenvalue is described as unresolved and the
  section rests on the alignment and the profiles.
- **R31. Diagnosis groups in CGMacros (stored).** Real-data `tau1` and `p` bounded counts, and `S_I` and `tau1`
  estimates, split by the dataset's diagnosis group. Reporting only; the medication fields of the release are listed.
- **R32. The meal-gap filter (stored).** Count the subjects that keep at least 10 meals after the 4 h and 6 h filters and
  recompute the bounded share of `tau1` among them. Reporting only.
- **R33. Direction of the logging-error shift (new run).** Two random-truth seed-0 trace sweeps at CV 0.75: (a) a
  multiplier with median one (`exp(N(0, s^2))`, s^2 = log(1 + CV^2)) instead of mean one; (b) the same mean-one error
  applied only to meals whose multiplier is below one (under-logging only) and (c) above one (over-logging only). The
  under-logging explanation is kept as the main one if the median signed log error of `tau1` falls below half its
  mean-one value in (a); the over-logging explanation (a peak that slower absorption can lower) is named if (c) gives at
  least two thirds of the mean-one shift and (b) at most one third.
- **R34. An error-aware likelihood (new run).** The trace likelihood with a per-meal lognormal carbohydrate multiplier of
  known CV integrated out by Gauss-Hermite quadrature (7 nodes), on random truths seed 0 at CV 0.25 and 0.75. The paper
  says it restores coverage if `tau1` coverage at CV 0.75 is at least 38 of 45, partly if it rises by at least 10
  subjects, and otherwise that it does not help.
- **R35. More seeds (new run).** Random-truth seeds 4 to 9 at CV 0, 0.25 and 0.75. The four-seed statements are
  re-evaluated over ten seeds with the R22 criteria.
