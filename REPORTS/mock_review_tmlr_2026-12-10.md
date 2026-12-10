# Third mock review (TMLR), 10 December 2026: dispositions

The full review was written by a fresh reviewer agent that saw only the compiled PDF. This file records what was
done about each point. Rules R27 to R35 in `decision_rules_2026-11-26.md` were written before any of the new
numbers were read; their outcomes are in `rule_outcomes_stage5.md`.

## Critical

- **B-C1 (fitted model not written down).** Done. Appendix B gives the full vector field, the fasting and glycogen
  indicators, the meal input, cortisol, the initial state, and states that no extra term depends on Q1 or Q2, so
  Proposition 2 holds for the integrated field. Table 5 now has symbols, meanings and units.
- **B-C2 (overgeneralized title).** Done. Title narrowed to "Held-Out Area Prediction". Contribution 1 states that
  held-out trace and peak-time errors respond to rate errors. Related work adds the sloppiness novelty paragraph.

## Major

- **B-M1 (thin replica statistics).** Partly done. Pooled four-seed coverage with subject-clustered intervals (R29)
  and a per-seed table (Table `tab:seeds`, seeds 0 to 3) are in the paper; causal wording removed. Seeds 4 to 9 at
  three CVs are coded (pod 5) and not yet run (R35).
- **B-M2 (boundary cutoffs).** Done (R27). Estimates on the equal-rate boundary are counted; with the mixture cutoff
  1.35 exact-carbohydrate tau1 coverage is 41 to 43 of 45 on every seed, real-data counts change by at most one.
  Coverage statements kept.
- **B-M3 (Fisher below solver precision).** Done (R30, kept). At 1e-10 the smallest eigenvalue changes by a median
  of 3% (one subject 96%, eigenvalue near zero); the weak direction's cosine moves by at most 0.002.
- **B-M4 (errors-in-variables mechanism).** Partly done. Calibration formula given; Carroll et al. cited. Median-one,
  under-only and over-only logging error (R33) and the error-aware likelihood with 7-node Gauss-Hermite
  integration (R34) are coded and tested, and queued for pod 5.
- **B-M5 (ranking claim unsupported).** Done (R28, sentence not kept). Concordance against model-free peak time and
  centroid: tau1-hat wins clearly at CV 0 and 0.25, but at 0.75 it beats the better feature on 2 of 4 seeds. The
  abstract, Section 5.3, discussion and conclusion now say so.
- **B-M6 (medication confounding).** Done (R31). Results by HbA1c group reported; the release lists no medications.
- **B-M7 (Section 4 predictions).** Done. Proposition 1 restated for the signed area of the linearized system;
  iAUC rectification and the centroid confound with S_I discussed; residue experiment objective named, with the
  residue-0 baseline.
- **B-M8 (Dalla Man control).** Partly done. Generator distribution specified in Appendix B. The Dalla Man
  self-replica is not run.
- **B-M9 (pre-registration).** Done. All ten outcomes, including the gradient-diagnostic rows (H6, H10) with their
  thresholds and numbers, are in the plan table; exploratory intervals are called descriptive.
- **B-M10 (fitted-truth design).** Not run. Fitted truths from the trace fit remain future work; the text reports
  the result for the two truth sets as observed.
- **B-M11 (noise model).** Partly done. Fallback count reported (0 of 45). Pilot and final noise parameters are
  reported and explain the identical coverage counts. Sensor-resolution noise not simulated.
- **B-M12 (related work).** Done. Hovorka, Schiavon, ReplayBG, Self and Liang, Carroll et al., Simpson and
  Maclaren, Transtrum et al. added and verified.

## Minor

Items 1 to 25: done, except item 9 (the iAUC ratio of the S_I-only fit is not stored; the header is spelled out), item 12 (Wilcoxon statistics not added), item 13 (time origin left as is), and item 16
(the symbol p is kept; m and n are kept with their definitions). Item 22: the 4x box result is reported in Table 2.
