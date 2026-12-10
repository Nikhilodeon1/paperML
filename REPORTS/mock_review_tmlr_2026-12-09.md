# Second mock TMLR review (9 December 2026)

A fresh reviewer agent read the 29-page manuscript (PDF only, no code) and recommended **major revision**, moderate to
high confidence. Its findings were checked against the code and stored results before acting. This file records each
point, whether it held, and what was done. Decision rules R20 to R26 (`REPORTS/decision_rules_2026-11-26.md`, Stage 4)
were written before the new runs.

## Points that held, and the response

| Point | Response |
| --- | --- |
| C1. The converged 29-point protocol was never compared with direct solves at the truth; D.6 used the earlier 15-point protocol. | A27 (`evaluation/converged_at_truth.py`) on `fit0.0_s0` and the new quarter-noise sweep `fit0.0_s0_noise0.25`. Agrees at the estimated noise; overstates in 4 subjects at a quarter of the noise. Main text and D.6 (Table `tab:attruth`). |
| C2. Fixed noise variances; no re-estimation or sandwich baseline. | Sweeps `rand{0,0.25,0.75}_s0_final` (noise rebuilt at the final estimate): coverage unchanged. The earlier-protocol sandwich check (A24) is now reported. Limitations and D.6. |
| C3. No positive control for the held-out iAUC test; no intervals on Table 3 ratios. | A28 (`evaluation/heldout_dose_response.py`): rates set to truth x m, m up to 3; iAUC ratio flat, trace and peak ratios rise. Bootstrap intervals added to every fit ratio of Table 3. |
| C4. Abstract states coverage without the exact-model qualifier. | Abstract now says "in simulations that use the fitted model itself". |
| C5. Unexplained S_I bias on the exact-model replica. | Explained: it vanishes at lower sensor noise, and A29 (`evaluation/iauc_rectification.py`) measures the iAUC inflation from the positive part (26%, 11%, 4%). The split by noise was added after the rule was written; recorded. |
| C6. The ranking claim depends on the spread of the truths. | Abstract and conclusion now say so. |
| S. More random-truth seeds. | Seeds 2 and 3 at CV 0, 0.25, 0.75. "Close to nominal" and "coverage falls" hold on all four; width grows by 0.02 on one seed, so "do not widen" became "stay about as narrow" with the range. |
| S. Second Dalla Man draw and Dalla Man with logging error. | Sweeps `dm_clean_s1`, `dm_cgm_s1`, `dm_cgm_cv0.25` (after a code fix; see the change record). |
| S. Table 8 does not say what "met" means. | Caption now says each row is the claim the plan expected. |
| S. Contribution 1 crosses windows and boxes that were not crossed. | Wording now says which window each box range was run at. |
| S. "Cannot disagree with what was computed" overstated. | Reworded. |
| D. Abstract uses undefined terms. | iAUC and "bounded" defined; "pinned to wrong extremes" replaced. |

## Points that did not hold

- Table 14 versus Table 10: Table 14 is the earlier 15-point protocol and is labelled as such in D.6.
- "88 - 72 = 16 but the text says 15": the 15 is the median of per-subject differences, not a difference of medians.
- MSE 9.2e6 versus MAE 3025: the text already explains the loss scale as the squared MAE.

## Not done

- A Dalla Man-on-Dalla-Man replica (needs a Dalla Man fit on the trace).
- Moving the experiments table into the main text (page budget).
- Simplifying the prose of Sections 5.3 and 5.4 beyond the edits above (left to the authors' read-through).
