"""Stage 4 (decision rules R20 to R25): macro names, the Dalla Man draws, and the at-truth summary."""
import re

from evaluation import dm_generator, stage4


def test_macro_words_have_no_digits():
    for words in (stage4.CV_WORD, stage4.SEED_WORD, stage4.FACTOR_WORD):
        for word in words.values():
            assert re.fullmatch(r"[A-Za-z]+", word), word


def test_dalla_man_draw_zero_is_the_earlier_stream_and_draw_one_differs():
    from evaluation.a27_misspecified_dalla_man import _sample_dm_params
    assert dm_generator.sample_parameters("CGMacros-001") == _sample_dm_params("CGMacros-001")
    assert dm_generator.sample_parameters("CGMacros-001", 0) == dm_generator.sample_parameters("CGMacros-001")
    assert dm_generator.sample_parameters("CGMacros-001", 1) != dm_generator.sample_parameters("CGMacros-001")


def test_at_truth_agreement_rule(monkeypatch):
    """R20: the grid agrees if it puts no more than two more subjects above the cutoff than the direct solve."""
    from evaluation import converged_at_truth as ct

    def rows(grid, direct):
        return {f"s{i}": {"sweep": "x", "coordinates": {c: {"truth_in_box": True, "grid": g, "direct": d}
                                                         for c in ct.COORDINATES}}
                for i, (g, d) in enumerate(zip(grid, direct))}

    monkeypatch.setattr(ct, "largest_matching", lambda *_: rows([3.0, 3.0, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]))
    assert ct.summarize({"sweep": "x"})["log_tau1"]["agrees"]
    monkeypatch.setattr(ct, "largest_matching", lambda *_: rows([3.0, 3.0, 3.0, 0.1], [0.1, 0.1, 0.1, 0.1]))
    summary = ct.summarize({"sweep": "x"})["log_tau1"]
    assert not summary["agrees"] and summary["grid_overstates"] == 3
