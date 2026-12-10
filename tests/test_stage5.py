"""Stage 5 (decision rules R27 to R35): the boundary re-reader, the logging-error variants and the error-aware likelihood."""
import math

import numpy as np
import pytest

from evaluation import stage5


def _row(values, truth=1.0):
    grid = list(np.exp(np.linspace(-2.0, 2.0, len(values))))
    return {"box": {"x": (-2.0, 2.0)},
            "profiles": {"x": {"grid": grid, "profile": list(values), "n_in_box": len(values), "truth": truth,
                               "classification": {"reference": min(values)}}}}


def test_interval_reader_closes_only_where_the_profile_crosses():
    row = _row([5.0, 3.0, 1.0, 0.0, 1.0, 3.0, 5.0])
    wide = stage5.interval_at(row, "x", stage5.CUTOFF)
    narrow = stage5.interval_at(row, "x", stage5.MIXTURE_CUTOFF)
    assert wide["bounded"] and narrow["bounded"]
    assert narrow["low"] > wide["low"] and narrow["high"] < wide["high"]
    flat = stage5.interval_at(_row([0.5, 0.2, 0.0, 0.3, 4.0]), "x", stage5.CUTOFF)
    assert flat["low"] is None and flat["high"] is not None and not flat["bounded"]


def test_mixture_cutoff_is_half_the_chi_square_quantile():
    from scipy.stats import chi2
    assert stage5.MIXTURE_CUTOFF == pytest.approx(0.5 * chi2.ppf(0.90, 1))
    assert stage5.CUTOFF == pytest.approx(0.5 * chi2.ppf(0.95, 1))


def test_boundary_test_uses_the_real_pole_line():
    log_tau = 4.0
    assert stage5.on_boundary((0.0, log_tau, 2 * log_tau - math.log(4.0)))
    assert not stage5.on_boundary((0.0, log_tau, 2 * log_tau - math.log(4.0) - 0.01))


def test_concordance_is_one_for_the_same_order_and_half_for_none():
    assert stage5.concordance([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert stage5.concordance([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(0.0)


def test_logging_error_variants_share_one_draw():
    from evaluation.subject_source import _replica_cached
    unit = "CGMacros-001"
    base = ("cgmacros", 10, unit, 0, False, 0.75, None, "random")
    def logged(mode):
        records = _replica_cached(*base, 1.0, 0.0, "", 0.0, "", "", mode)[0]
        return np.array([r["carbs_g"] for r in records])
    exact = np.array([r["carbs_g"] for r in _replica_cached("cgmacros", 10, unit, 0, False, 0.0, None, "random")[0]])
    mean_one, median_one = logged(""), logged("median")
    under, over = logged("under"), logged("over")
    s2 = math.log1p(0.75 ** 2)
    assert np.allclose(median_one, mean_one * math.exp(0.5 * s2))
    assert np.all(under <= exact + 1e-9) and np.all(over >= exact - 1e-9)
    assert np.allclose(np.minimum(mean_one, exact), under) and np.allclose(np.maximum(mean_one, exact), over)


def test_error_aware_likelihood_tends_to_the_exact_one():
    """With a tiny logging CV the quadrature average is the published likelihood."""
    import jax.numpy as jnp
    from evaluation import manifest
    from evaluation.subject_source import get_subject, window_for
    from personalization.objectives import ObjectiveSpec, build_objective, observed_values
    from personalization.subject_loss import base_params, subject_arrays
    from personalization.noise_model import NoiseModel

    config = {**manifest.profile_sweeps()["rand0.0_s0"], "limit": 1}
    subject = get_subject(config, "CGMacros-001")
    records = list(subject.records)[:6]
    window = window_for(subject)
    noise = NoiseModel(sigma={"trace": 8.0}, rho=0.5, innovation_sigma=7.0, whitened=True)
    objectives = [build_objective(ObjectiveSpec(name="trace", lam=0.0, normalization="nll", window=window,
                                                parameterization="coords", carb_error_cv=cv),
                                  base_params(subject.profile), subject_arrays(records),
                                  observed_values(records, window), noise=noise)
                  for cv in (0.0, 1e-4, 0.75)]
    theta = jnp.asarray([math.log(1e-3), math.log(60.0), math.log(800.0)])
    exact, tiny, wide = (float(o.loss(theta)) for o in objectives)
    assert math.isfinite(wide)
    assert tiny == pytest.approx(exact, rel=1e-3)
