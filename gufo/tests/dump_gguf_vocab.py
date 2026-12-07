#!/usr/bin/env python3
"""Dump a GGUF tokenizer's token bytes (and one profile's codepoint classes).

    python3 gufo/tests/dump_gguf_vocab.py MODEL.gguf vocab.bin [--gguf-py DIR]
        [--classes ko classes.bin]

vocab.bin: u32 count, then per token: u8 type (GGUF token type), u32 length,
bytes. Normal tokens are decoded from GPT-2 byte-level BPE; control and
user-defined tokens keep their literal text, as gufo's QwenTokenizer does.
classes.bin: 0x110000 bytes, the profile's codepoint classes.
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path


def gpt2_byte_decoder() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--gguf-py", default=None)
    ap.add_argument("--classes", nargs=2, metavar=("PROFILE", "OUT"))
    args = ap.parse_args()
    if args.gguf_py:
        sys.path.insert(0, args.gguf_py)
    import gguf  # noqa: PLC0415

    class KvReader(gguf.GGUFReader):
        # Only the key-value fields are read; tensor types (I4R128) may be
        # unknown to gguf-py.
        def _build_tensors(self, *_args, **_kwargs):
            self.tensors = []

    reader = KvReader(args.model)
    tokens_field = reader.fields["tokenizer.ggml.tokens"]
    types_field = reader.fields.get("tokenizer.ggml.token_type")
    tokens = [bytes(tokens_field.parts[i]).decode("utf-8") for i in tokens_field.data]
    types = [int(types_field.parts[i][0]) for i in types_field.data] if types_field else [1] * len(tokens)
    dec = gpt2_byte_decoder()
    with open(args.out, "wb") as f:
        f.write(struct.pack("<I", len(tokens)))
        for text, ty in zip(tokens, types):
            if ty in (3, 4):
                raw = text.encode("utf-8")
            elif len(text) == 6 and text.startswith("<0x") and text.endswith(">"):
                raw = bytes([int(text[3:5], 16)])
            else:
                raw = bytes(dec[c] for c in text) if all(c in dec for c in text) else text.encode("utf-8")
            f.write(struct.pack("<BI", ty, len(raw)))
            f.write(raw)
    print(f"tokens={len(tokens)} control={sum(t == 3 for t in types)} user={sum(t == 4 for t in types)}")
    if args.classes:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from gen_lang_policy_tables import profile_classes  # noqa: PLC0415
        cls, roots = profile_classes(args.classes[0])
        Path(args.classes[1]).write_bytes(bytes(cls))
        print(f"classes profile={args.classes[0]} roots={roots}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
