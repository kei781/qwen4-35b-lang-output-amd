# gufo port: AMD Strix Halo (gfx1151) + Qwen4-35B-A3B + DFlash2

This directory ports the UTF-8 byte-level DFA of `native/qwen4_policy.hpp`
(originally a CUDA/Strata add-on) to [gufo](https://github.com/gufo-org/gufo)
as built by the `qwen4-35b-strix-halo` scripts (gufo `c4724bfc` + strix-halo
patches `a0e1c9da2ec5`) for Ryzen AI Max+ 395 / Radeon 8060S (`gfx1151`),
serving Qwen4-35B-A3B `Q8_0-I4R128` with the RadixArk DFlash2 drafter.

> 한국어 요약: Qwen4가 한국어 글에 한자/가나를 섞는 문제(예: `楽し지지`, `访하는`)를
> gufo 샘플러 단계에서 막는 옵트인 마스크입니다. 원본과 같은 UCD 17 바이트 DFA를
> 쓰며(원본과 상태·토큰 전수 비교 0 불일치), 마스크는 금지 토큰을 잘라내기만 하므로
> DFlash2 검증은 "마스크된 타깃 분포" 기준으로 그대로 무손실입니다.
> `GUFO_LANG_POLICY=ko`(서버 기본값) 또는 요청 필드 `"lang_policy": "ko" | "off"`로 켜고 끕니다.
> 영어 단어가 한국어에 붙는 누출(`magical한`)은 라틴 문자를 허용해야 하므로 이 마스크의 범위 밖입니다.

## What it does

- **Opt-in.** Nothing changes unless the server sets `GUFO_LANG_POLICY=<profile>`
  or a request sends `"lang_policy": "<profile>"`. A request can always opt out
  with `"lang_policy": "off"`; an unknown profile is HTTP 400
  (`invalid_lang_policy`), and an unknown `GUFO_LANG_POLICY` stops the server at
  load.
- **Profiles** are the 15 upstream UCD 17.0.0 profiles (`ko`, `en`, `ja`,
  `zh-Hans`, `ru`, ...), generated into `lang_policy_tables.inc` by
  [`tools/gen_lang_policy_tables.py`](tools/gen_lang_policy_tables.py) from
  `qwen4_lang_policy/ucd.py`. `ko` allows Hangul, Latin, Common (ASCII,
  digits, punctuation, symbols, emoji) and CJK punctuation; it bans Han, Kana,
  Cyrillic, Greek prose and every other script, plus C0/C1 controls and bidi
  overrides.
- **Grammar requests keep only the grammar.** Tool calls and
  `response_format` JSON schemas are already constrained by gufo's grammar
  engine; the language policy is dropped for those requests (as the original
  abstains on structured output).
- Special tokens (`<think>`, `</think>`, `<tool_call>`, `<|im_end|>`) are
  written as their ASCII text and are therefore allowed between characters;
  a stop token cannot end the response inside a UTF-8 character.

## How it is wired into gufo

| Piece | Where | Notes |
| --- | --- | --- |
| DFA + per-state masks | `src/runtime/sampling/lang_policy.{hpp,cpp}` | Port of `ByteDfa::build` / `CompiledPolicy::compile`. For Qwen4's 248,320-token vocabulary `ko` has 135 states (2 roots + 133 partial-character states), 6.9 MiB of packed masks, compiled in ~46 ms at load. |
| Request state | `SamplerState` (`sampling.{hpp,cpp}`) | The DFA state advances in `Accept`; `AllowsToken`, `CanSelectArgmax`, `NeedsConstraintMask`, `CachedConstraintBitmask`, greedy/top-k/top-p/candidate distributions all read the policy mask exactly as they read a JSON grammar's. |
| Binding | `TextModelRunner::BindLanguagePolicy`, scheduler `Submit` | Compiled once per profile from the runner's constraint vocabulary (token bytes from the GGUF tokenizer). |
| API | `sampling_request.hpp` | `"lang_policy": "off" \| "<profile>"`; the generation trace records `language_policy`. |

No new HIP kernel was needed. gufo already runs JSON/tool grammars through
speculative decoding, and the policy reuses that path:

1. **Greedy fast path (the original's "Theorem 4").** The GPU computes the
   raw argmax of each verification row; `CanSelectArgmax` accepts it when the
   DFA allows it, because the masked argmax equals the raw argmax whenever the
   raw argmax is allowed. Only on the first forbidden argmax are the remaining
   rows downloaded and selected exactly on the host with the mask.
2. **Sampled verification.** The per-state packed bitmask (`TokenBitmask`,
   32 tokens per word) is uploaded per row into gufo's pinned
   `verification_allowed_masks_`, and gufo's HIP `VerificationCandidates`
   kernel masks the candidate top-k on the GPU; the host then proves the
   top-k (`TryDistributionFromCandidates`) or falls back to the full row.
3. **Drafter proposals.** A request with a policy is "constrained", so
   `FitDflash2Block` refits each DFlash2 block to the DFA: a draft the mask
   refuses is replaced by the best admitted candidate of the drafter's top-16
   (greedy) or the proposal is renormalized over admitted candidates
   (sampled), and the block ends where nothing is admitted.

**DFlash2 stays lossless.** The mask only prunes: the target distribution at
every verified position is the raw distribution renormalized over the tokens
the DFA allows in the state reached by the drafted prefix, which is exactly
what non-speculative decoding with the same mask samples from. Drafts are
proposals only, so refitting them changes acceptance, never the output.
Unlike the CUDA original, Margin-Aware MTHR (the `+2.0` Hangul boost) is not
ported: it rewrites logits instead of pruning them, and would have to be
replicated on every verification path to keep losslessness.

## Verification

- **Exhaustive equivalence with the original.**
  [`tests/lang_policy_check.cpp`](tests/lang_policy_check.cpp) compiles this
  repository's `native/qwen4_policy.hpp` and the gufo port on the real Qwen4
  vocabulary ([`tests/dump_gguf_vocab.py`](tests/dump_gguf_vocab.py)) and
  compares `is_allowed` and `advance_token` for every (state, token) pair:
  `ko` 33,523,200 pairs, `en` 30,791,680, `ja` 46,684,160, `ru` 39,979,520,
  `zh-Hans` 36,751,360 — **0 mismatches**, identical state counts.
- **Live A/B** on gfx1151 — see [Results](#results).

## Results

RESULTS_PLACEHOLDER

## Build and run

```bash
# 1. patch a COPY of a built qwen4-35b-strix-halo checkout and build it (incremental, ~2 min with ccache)
STRIX=~/qwen4-35b-strix-halo WORK=~/gufo-langtest ./gufo/scripts/build.sh
# 2. serve it on 127.0.0.1:8002 in its own container (one session)
WORK=~/gufo-langtest MODEL=~/models/Qwen4-35B-A3B-Q8_0-I4R128.gguf \
DRAFT=~/models/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf GUFO_LANG_POLICY=ko \
./gufo/scripts/run-langtest.sh
# 3. per request
curl -s 127.0.0.1:8002/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen4-35B-A3B-UNCENSORED", "lang_policy": "ko",
  "messages": [{"role": "user", "content": "제주도 여행 코스를 추천해 주세요."}],
  "chat_template_kwargs": {"enable_thinking": false}}'
# 4. audits
python3 gufo/bench/leak_eval.py --url http://127.0.0.1:8002 --prompts gufo/bench/prompts_ko_blog.json \
  --out leak.json --sampled-seeds 1 2
python3 gufo/bench/compare_lossless.py leak_dflash2.json leak_ar.json   # after a SPEC=off run
```

The patch (`patches/gufo-lang-policy.diff`, 11 files) applies with `git apply`
on top of the strix-halo patched gufo tree; regenerate the table with
`python3 gufo/tools/gen_lang_policy_tables.py > src/runtime/sampling/lang_policy_tables.inc`.

## Limitations

- **Same-script leaks are out of scope.** English words glued to Korean
  (`magical한`, `juicy한`) are Latin, which `ko` must allow for names, code
  and acronyms (`API를`, `Python은`). They are counted separately
  (`latin_glued`) and not masked.
- `ko` follows the upstream profile and allows CJK punctuation (`。`, `、`,
  `「」`); a stricter Korean profile would have to drop them.
- Masking can push the model to romanize a word it wanted to write in Han or
  Kana (for example `Shibuya` instead of `시부야` when asked about Tokyo).
- Live tests used one session (`--sessions 1`); the batched decode path shares
  the same `PrepareDecode`/`FinishDecode` code but was not measured.
