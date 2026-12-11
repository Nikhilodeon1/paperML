"""Refresh only the Stage 5 macros in paper/rerun_macros.tex, keeping every other line.

The full `python -m evaluation.rerun_macros` takes about 70 minutes; when only `results/stage5_outcomes.json` changed,
this gives the same file in seconds, because rerun_macros writes stage5.macros() into the same sorted list.

    python -m evaluation.merge_stage5_macros
"""
from __future__ import annotations

import re

from evaluation import stage5
from evaluation.rerun_macros import OUT

LINE = re.compile(r"\\providecommand\{\\([A-Za-z]+)\}\{\}\\renewcommand\{\\\1\}\{(.*)\}$")


def main() -> int:
    header, macros = [], {}
    for line in OUT.read_text(encoding="utf-8").splitlines():
        m = LINE.match(line)
        if m:
            macros[m.group(1)] = m.group(2)
        elif line.strip():
            header.append(line)
    new = stage5.macros()
    added = sorted(set(new) - set(macros))
    changed = sorted(k for k in new if k in macros and macros[k] != new[k])
    macros.update(new)
    lines = header + [f"\\providecommand{{\\{k}}}{{}}\\renewcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(macros)} macros; {len(added)} added, {len(changed)} changed: {changed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
