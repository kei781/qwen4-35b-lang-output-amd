#!/usr/bin/env python3
"""A/B leak and throughput audit for gufo's language policy (lang_policy).

Each prompt runs with `"lang_policy": "off"` and with the profile (default
"ko") on the same server, back to back and in alternating order, so both arms
share the server's load and thermal state. Greedy runs are paired: when the
mask never fires, both arms write the same text and the throughput difference
is the policy's overhead. Sampled runs use the same seed in both arms.

    python3 gufo/bench/leak_eval.py --url http://127.0.0.1:8002 \
        --prompts gufo/bench/prompts_ko_blog.json --out results.json \
        [--sampled-seeds 1 2] [--max-tokens 768]

Only the Python standard library is used. No API key is sent unless
--api-key-env names an environment variable that holds one.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import time
import urllib.request
from pathlib import Path

HAN = re.compile(r"[㐀-䶿一-鿿豈-﫿\U00020000-\U0003FFFF]")
KANA = re.compile(r"[぀-ヿㇰ-ㇿｦ-ﾟ]")
OTHER = re.compile(r"[Ѐ-ԯ֐-ۿऀ-෿฀-໿က-႟]")
# Greek letters except the policy's technical symbols (mu, Omega, pi, Delta, Sigma).
GREEK = re.compile(r"[Ͱ-Ͽ]")
GREEK_OK = set("μΩπΔΣ")
# A lowercase Latin word glued to Hangul ("magical한"): same-script for the
# policy (Latin is allowed), reported separately.
LATIN_GLUED = re.compile(r"[A-Za-z]*[a-z]{2,}(?=[가-힣])")
# Latin letters beyond ASCII (Vietnamese "đủ", "é", fullwidth Latin): allowed
# by `ko` (Latin script), refused by `ko-strict`.
LATIN_EXT = re.compile("[\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u024F\u1E00-\u1EFF\uFF21-\uFF3A\uFF41-\uFF5A]")
# CJK-only sentence punctuation (ideographic comma/full stop, katakana middle dot).
CJK_PUNCT = re.compile("[\u3001\u3002\u30FB\uFF61\uFF64\uFF65]")


def analyze(text: str) -> dict:
    greek = [c for c in GREEK.findall(text) if c not in GREEK_OK]
    return {
        "han": len(HAN.findall(text)),
        "kana": len(KANA.findall(text)),
        "other_script": len(OTHER.findall(text)) + len(greek),
        "latin_glued": LATIN_GLUED.findall(text),
        "latin_ext": len(LATIN_EXT.findall(text)),
        "cjk_punct": len(CJK_PUNCT.findall(text)),
        "hangul": len(re.findall(r"[가-힣]", text)),
        "samples": sorted(set(HAN.findall(text) + KANA.findall(text) + OTHER.findall(text) + greek))[:20],
    }


def chat(url: str, model: str, system: str, prompt: str, policy: str, max_tokens: int,
         temperature: float, seed: int | None, api_key: str | None, timeout: float) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
        "lang_policy": policy,
        # Separate arms must not reuse each other's continuation state.
        "cache_prompt": False,
    }
    if temperature > 0:
        body["top_p"] = 0.95
        body["top_k"] = 20
    if seed is not None:
        body["seed"] = seed
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=headers)
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read())
    wall = time.monotonic() - t0
    msg = data["choices"][0]["message"]
    usage = data.get("usage", {})
    return {
        "text": msg.get("content") or "",
        "finish_reason": data["choices"][0].get("finish_reason"),
        "wall_s": wall,
        "completion_tokens": usage.get("completion_tokens"),
        "decode_tps": usage.get("completion_tokens_per_second"),
        "draft_tokens": usage.get("draft_tokens"),
        "draft_accepted": usage.get("draft_tokens_accepted"),
    }


def summarize(runs: list[dict], arm: str) -> dict:
    rs = [r[arm] for r in runs]
    leak = [r for r in rs if r["analysis"]["han"] + r["analysis"]["kana"] + r["analysis"]["other_script"] > 0]
    tps = [r["decode_tps"] for r in rs if r["decode_tps"]]
    acc = [r["draft_accepted"] / r["draft_tokens"] for r in rs if r.get("draft_tokens")]
    return {
        "responses": len(rs),
        "responses_with_cross_script_leak": len(leak),
        "leak_rate": len(leak) / len(rs) if rs else 0.0,
        "han_chars": sum(r["analysis"]["han"] for r in rs),
        "kana_chars": sum(r["analysis"]["kana"] for r in rs),
        "other_script_chars": sum(r["analysis"]["other_script"] for r in rs),
        "responses_with_latin_glued": sum(1 for r in rs if r["analysis"]["latin_glued"]),
        "latin_glued_total": sum(len(r["analysis"]["latin_glued"]) for r in rs),
        "responses_with_latin_ext": sum(1 for r in rs if r["analysis"].get("latin_ext")),
        "latin_ext_chars": sum(r["analysis"].get("latin_ext", 0) for r in rs),
        "responses_with_cjk_punct": sum(1 for r in rs if r["analysis"].get("cjk_punct")),
        "cjk_punct_chars": sum(r["analysis"].get("cjk_punct", 0) for r in rs),
        "completion_tokens": sum(r["completion_tokens"] or 0 for r in rs),
        "decode_tps_median": statistics.median(tps) if tps else None,
        "decode_tps_mean": statistics.fmean(tps) if tps else None,
        "draft_acceptance_mean": statistics.fmean(acc) if acc else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8002")
    ap.add_argument("--model", default="Qwen4-35B-A3B-UNCENSORED")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="ko")
    ap.add_argument("--only-on", action="store_true",
                    help="run only the profile arm (compare against an earlier run's off arm)")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--greedy", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--sampled-seeds", type=int, nargs="*", default=[])
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()
    spec = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
    prompts = spec["prompts"][: args.limit or None]
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None

    settings = []
    if args.greedy:
        settings.append(("greedy", 0.0, None))
    settings += [(f"sampled-seed{s}", args.temperature, s) for s in args.sampled_seeds]
    results: dict = {"profile": args.profile, "max_tokens": args.max_tokens, "settings": {}}
    for name, temperature, seed in settings:
        runs = []
        for i, prompt in enumerate(prompts):
            arms = ["off", args.profile] if i % 2 == 0 else [args.profile, "off"]
            if args.only_on:
                arms = [args.profile]
            run = {"prompt_index": i}
            for arm in arms:
                r = chat(args.url, args.model, spec["system"], prompt, arm, args.max_tokens,
                         temperature, seed, api_key, args.timeout)
                r["analysis"] = analyze(r["text"])
                run["on" if arm != "off" else "off"] = r
            if args.only_on:
                run["off"] = run["on"]
            run["identical_text"] = run["on"]["text"] == run["off"]["text"]
            runs.append(run)
            a, b = run["off"], run["on"]
            print(f"[{name}] #{i:02d} off: han={a['analysis']['han']} kana={a['analysis']['kana']} "
                  f"tps={a['decode_tps']:.1f} | on: han={b['analysis']['han']} kana={b['analysis']['kana']} "
                  f"tps={b['decode_tps']:.1f} | same={run['identical_text']}", flush=True)
        paired = [r["on"]["decode_tps"] / r["off"]["decode_tps"] for r in runs
                  if r["identical_text"] and r["on"]["decode_tps"] and r["off"]["decode_tps"]]
        results["settings"][name] = {
            "temperature": temperature,
            "seed": seed,
            "off": summarize(runs, "off"),
            "on": summarize(runs, "on"),
            "identical_pairs": sum(1 for r in runs if r["identical_text"]),
            "identical_pair_tps_ratio_median": statistics.median(paired) if paired else None,
            "identical_pair_tps_ratio_mean": statistics.fmean(paired) if paired else None,
            "runs": runs,
        }
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, s in results["settings"].items():
        print(name, json.dumps({k: v for k, v in s.items() if k != "runs"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
