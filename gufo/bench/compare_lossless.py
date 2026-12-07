#!/usr/bin/env python3
"""Compare greedy outputs of two leak_eval.py runs (for example DFlash2 vs
autoregressive SPEC=off) arm by arm.

    python3 gufo/bench/compare_lossless.py dflash2.json ar.json [--setting greedy]

Speculative decoding is lossless when every greedy output matches the
autoregressive one byte for byte; with the mask on, the target verifies drafts
against the masked distribution, so the masked arm must match too.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def first_diff(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--setting", default="greedy")
    ap.add_argument("--arms", default="off,on", help="arms to compare (off, on)")
    args = ap.parse_args()
    ra = {r["prompt_index"]: r for r in json.loads(Path(args.a).read_text())["settings"][args.setting]["runs"]}
    rb = {r["prompt_index"]: r for r in json.loads(Path(args.b).read_text())["settings"][args.setting]["runs"]}
    common = sorted(set(ra) & set(rb))
    summary = {}
    for arm in args.arms.split(","):
        same = 0
        diffs = []
        for i in common:
            ta, tb = ra[i][arm]["text"], rb[i][arm]["text"]
            if ta == tb:
                same += 1
            else:
                d = first_diff(ta, tb)
                diffs.append({"prompt_index": i, "first_diff_char": d, "len_a": len(ta), "len_b": len(tb),
                              "a": ta[max(0, d - 20): d + 30], "b": tb[max(0, d - 20): d + 30]})
        summary[arm] = {"compared": len(common), "identical": same, "diffs": diffs}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
