"""What the stored CGMacros glucose traces are made of: sensor, interpolation, and meal types.

Reads the distributed archive (read-only) with the loader's own rules and writes `workshop/data_audit.json`, which the
workshop papers quote. A stored trace is the average of the released 1-minute rows in 5-minute bins around each meal.

Run:  python -m evaluation.cgmacros_audit        # needs the CGMacros archive (see data_paths.py)
"""
from __future__ import annotations

import collections
import csv
import io
import json
import zipfile
from datetime import datetime

import numpy as np

from evaluation.cgmacros import _PRE, _WINDOW, _ZIP, _f, load_subject
from evaluation.cohort_data import load_cohort
from evaluation.results_io import ROOT

OUT = ROOT / "workshop" / "data_audit.json"
HALF_BIN = 2.5


def audit() -> dict:
    archive = zipfile.ZipFile(_ZIP)
    names = {n.split("/")[-1].replace(".csv", ""): n for n in archive.namelist() if n.endswith(".csv") and "CGMacros-" in n}
    cohort = load_cohort("cgmacros", min_meals=10)
    out = collections.Counter(subjects=len(cohort))
    types: collections.Counter = collections.Counter()
    linear = finite_triples = 0
    for subject in cohort:
        raw = archive.read(names[subject.subject_id])
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8", "replace"))))
        values = {c: np.array([np.nan if _f(r.get(c)) is None else _f(r.get(c)) for r in rows]) for c in ("Dexcom GL", "Libre GL")}
        have = {c: int(np.isfinite(v).sum()) for c, v in values.items()}
        out["subjects_dexcom"] += have["Dexcom GL"] >= 0.5 * have["Libre GL"]
        dexcom = values["Dexcom GL"]
        second = np.abs(dexcom[2:] - 2 * dexcom[1:-1] + dexcom[:-2])          # zero inside a linear segment
        finite_triples += int(np.isfinite(second).sum())
        linear += int((second[np.isfinite(second)] <= 1e-6).sum())

        stamps, from_libre, kinds = [], [], {}
        for r in rows:
            try:
                when = datetime.strptime(r["Timestamp"].strip(), "%Y-%m-%d %H:%M:%S")
            except (ValueError, KeyError):
                continue
            dex, libre = _f(r.get("Dexcom GL")), _f(r.get("Libre GL"))
            if dex is not None or libre is not None:
                stamps.append(when.timestamp())
                from_libre.append(dex is None)
            if (_f(r.get("Carbs")) or 0) > 0:
                kinds[when] = (r.get("Meal Type") or "").strip().lower()
        stamps, from_libre = np.array(stamps), np.array(from_libre)
        meals = [m for m in load_subject(raw, subject.subject_id) if m.real_iauc() is not None]
        if len(meals) != subject.n_meals:
            raise RuntimeError(f"{subject.subject_id}: {len(meals)} meals in the archive, {subject.n_meals} stored")
        for meal in meals:
            offset = (stamps - meal.t.timestamp()) / 60.0
            window = (offset >= -_PRE - HALF_BIN) & (offset < _WINDOW + HALF_BIN)
            other = int(from_libre[window].sum())
            out["meals"] += 1
            out["windows_with_libre"] += other > 0
            out["windows_mostly_libre"] += other > window.sum() / 2
            label = kinds[meal.t]
            types["snack" if label.startswith("snack") else label] += 1
    if set(types) != {"breakfast", "lunch", "dinner", "snack"}:
        raise RuntimeError(f"unexpected meal labels: {dict(types)}")
    return {**{k: int(v) for k, v in out.items()}, "meal_types": dict(types),
            "dexcom_linear_triples_pct": 100.0 * linear / finite_triples}


def main() -> int:
    result = audit()
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
