"""Build the single-file AAAI submission of one venue from `paper_<venue>.tex`.

The AAAI kit requires one .tex file with no \\input, so this script inlines every macro the paper uses (the generated
result macros of the main manuscript and the numbers of the workshop figures), copies the style files, the figures and a
bibliography made of verified entries, and compiles with pdflatex and bibtex.

Run:  python workshop/build.py caleai|b2e            # writes workshop/build/<venue>/Anonymous.tex and .pdf
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VENUES = ("caleai", "b2e")
KIT = HERE / "AuthorKit27"
NAME = "Anonymous"
KEYS = ("zeevi2015personalized", "berry2020human", "bergman1979", "dallaman2007", "raue2009structural",
        "yamaoka1978statistical", "cutler1978theory", "das2025cgmacros", "gutierrezosuna2025cgmacros",
        "cobelli1980parameter", "miao2011identifiability", "wieland2021structural", "gutenkunst2007universally",
        "erdos2024leveraging", "eisenberg2014determining", "boxenbaum1998flipflop")
DIGITS = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
          "8": "Eight", "9": "Nine"}
FORMAT = {"WindowMin": ".0f", "MealGrams": ".0f", "PairTauOne": ".0f", "IaucSurfaceRange": ".0f", "IaucRangeOverNoise": ".2f",
          "IaucNoiseSd": ".0f", "TraceNoiseSd": ".1f", "PairIaucSpreadPct": ".1f", "PairPeakTimeSpread": ".0f",
          "PairPeakGlucoseSpread": ".1f", "PairTraceMaxDiff": ".1f", "PairPA": ".0f", "PairPB": ".0f", "PairPC": ".0f",
          "PvpRhoIauc": ".2f", "PvpRhoPeak": ".2f", "PvpRhoTrace": ".2f"}


def word(key: str) -> str:
    """Macro names contain letters only: `AbsorbPinned07` becomes `AbsorbPinnedZeroSeven`."""
    return re.sub(r"\d", lambda m: DIGITS[m.group()], key)


def figure_macros() -> dict[str, str]:
    numbers = json.loads((HERE / "figure_numbers.json").read_text(encoding="utf-8"))
    out = {}
    for key, value in numbers.items():
        if key.startswith("Absorb"):
            text = f"{value:.2f}" if key.startswith("AbsorbMedian") else f"{int(value)}"
        elif key.startswith(("SweepAll", "RealIauc", "SweepCalBounded")):
            text = f"{float(value):.0f}"
        elif key.startswith(("Seed", "Sys", "Final")):
            text = f"{float(value):.0f}"
        elif key.startswith("Chrono"):
            text = f"${float(value):.0f}$"
        elif key.startswith(("SweepSigma",)):
            text = f"{float(value):.1f}"
        elif key.startswith("Eig"):
            mantissa, exponent = f"{float(value):.1e}".split("e")
            text = f"${mantissa}\\times10^{{{int(exponent)}}}$"
        else:
            text = format(float(value), FORMAT.get(key, ".2f"))
        out["fig" + word(key)] = text
    return out


def result_macros() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ("results_macros.tex", "amendment16_macros.tex", "amendment17_macros.tex"):
        text = (ROOT / "paper" / name).read_text(encoding="utf-8")
        for m in re.finditer(r"\\(?:new|provide)command\{\\(res[A-Za-z]+)\}\{(.*?)\}\s*(?:%.*)?$", text, re.M):
            out.setdefault(m.group(1), m.group(2))
    return out


def workshop_numbers() -> dict:
    path = HERE / "ws_numbers.json"
    if not path.exists():
        raise SystemExit("run `python workshop/ws_numbers.py [--draft]` first")
    return json.loads(path.read_text(encoding="utf-8"))


def output_name() -> str:
    """Draft numbers can only ever produce Draft.pdf, which `package.py` refuses to package."""
    return "Draft" if workshop_numbers()["draft"] else "Anonymous"


def flatten(src: str) -> str:
    used = sorted(set(re.findall(r"\\((?:res|fig|ws)[A-Za-z]+)", src)))
    available = {**result_macros(), **figure_macros(), **workshop_numbers()["macros"]}
    missing = [name for name in used if name not in available]
    if missing:
        raise SystemExit("macros missing: " + ", ".join(missing))
    lines = ["% Numbers of the paper, generated from the stored results (inlined: the kit allows a single source file)."]
    lines += [f"\\newcommand{{\\{name}}}{{{available[name]}}}" for name in used]
    return src.replace("%%MACROS%%", "\n".join(lines))


def cited_keys(source: str) -> set[str]:
    return {k.strip() for group in re.findall(r"\\cite[a-z]*(?:\[[^\]]*\])*\{([^}]*)\}", source) for k in group.split(",")}


def bibliography(source: str) -> str:
    """The verified entries this source cites; a citation outside KEYS stops the build."""
    cited = cited_keys(source)
    if cited - set(KEYS):
        raise SystemExit("cited but not in KEYS: " + ", ".join(sorted(cited - set(KEYS))))
    source = (ROOT / "paper" / "references.bib").read_text(encoding="utf-8")
    blocks = re.split(r"\n(?=@\w+\s*\{)", source)
    chosen = [b for b in blocks if any(re.match(rf"@\w+\s*\{{\s*{k}\s*,", b) for k in cited)]
    found = {re.match(r"@\w+\s*\{\s*([^,\s]+)", b).group(1) for b in chosen}
    if found != cited:
        raise SystemExit("bibliography entries missing: " + ", ".join(sorted(cited - found)))
    return "\n".join(chosen)


def source_of(venue: str) -> str:
    return (HERE / f"paper_{venue}.tex").read_text(encoding="utf-8")


def build_dir(venue: str) -> Path:
    return HERE / "build" / venue


def venue_argument(argv=None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("venue", choices=VENUES)
    return ap.parse_args(argv).venue


def main(argv=None) -> int:
    venue = venue_argument(argv)
    BUILD = build_dir(venue)
    if BUILD.exists():
        shutil.rmtree(BUILD, ignore_errors=True)       # a viewer or shell may hold the folder open on Windows
    (BUILD / "figures").mkdir(parents=True, exist_ok=True)
    for style in ("aaai2027.sty", "aaai2027.bst"):
        shutil.copy(KIT / style, BUILD / style)
    name = output_name()
    source = source_of(venue)
    for figure in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{figures/(\w+)\}", source):     # only what is used
        shutil.copy(HERE / "figures" / f"{figure}.pdf", BUILD / "figures" / f"{figure}.pdf")
    (BUILD / "refs.bib").write_text(bibliography(source), encoding="utf-8")
    (BUILD / f"{name}.tex").write_text(flatten(source), encoding="utf-8")
    for command in (["pdflatex", "-interaction=nonstopmode", f"{name}.tex"], ["bibtex", name],
                    ["pdflatex", "-interaction=nonstopmode", f"{name}.tex"], ["pdflatex", "-interaction=nonstopmode", f"{name}.tex"]):
        result = subprocess.run(command, cwd=BUILD, capture_output=True, text=True)
        if result.returncode and command[0] == "pdflatex":
            print(result.stdout[-2500:])
            return 1
    print("built", BUILD / f"{name}.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
