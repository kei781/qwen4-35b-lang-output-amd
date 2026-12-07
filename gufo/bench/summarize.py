#!/usr/bin/env python3
"""Markdown summary of leak_eval.py result files.

    python3 gufo/bench/summarize.py leak_eval.json [more.json ...]
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from leak_eval import analyze, summarize  # noqa: E402


def pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def num(x: float | None, nd: int = 1) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def main() -> int:
    print("| run | setting | arm | responses | with Han/Kana/other | Han chars | Kana chars | other | non-ASCII Latin (resp / chars) | CJK 。、・ (resp / chars) | glued Latin (resp / total) | decode tok/s median | draft acceptance |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    ratios = []
    for path in sys.argv[1:]:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for name, s in data["settings"].items():
            # Re-analyze stored texts so older result files get every metric.
            for r in s["runs"]:
                for arm in ("off", "on"):
                    r[arm]["analysis"] = analyze(r[arm]["text"])
            for arm in ("off", "on"):
                a = summarize(s["runs"], arm)
                label = "off" if arm == "off" else data["profile"]
                print(f"| {Path(path).stem} | {name} | {label} | {a['responses']} | "
                      f"{a['responses_with_cross_script_leak']} ({pct(a['leak_rate'])}) | {a['han_chars']} | "
                      f"{a['kana_chars']} | {a['other_script_chars']} | "
                      f"{a['responses_with_latin_ext']} / {a['latin_ext_chars']} | "
                      f"{a['responses_with_cjk_punct']} / {a['cjk_punct_chars']} | "
                      f"{a['responses_with_latin_glued']} / {a['latin_glued_total']} | "
                      f"{num(a['decode_tps_median'])} | {pct(a['draft_acceptance_mean'])} |")
            on, off = s["on"]["decode_tps_median"], s["off"]["decode_tps_median"]
            pairs = [r["on"]["decode_tps"] / r["off"]["decode_tps"] for r in s["runs"]
                     if r["on"]["decode_tps"] and r["off"]["decode_tps"]]
            ratios.append((Path(path).stem, name, on / off if on and off else None,
                           statistics.median(pairs) if pairs else None,
                           s["identical_pairs"], len(s["runs"]),
                           s.get("identical_pair_tps_ratio_median")))
    print()
    print("| run | setting | median tok/s on/off | median paired on/off | identical pairs | identical-pair on/off |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    for stem, name, r1, r2, same, n, r3 in ratios:
        print(f"| {stem} | {name} | {num(r1, 3)} | {num(r2, 3)} | {same}/{n} | {num(r3, 3)} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
