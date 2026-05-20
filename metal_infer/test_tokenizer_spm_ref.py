#!/usr/bin/env python3
"""Reference encoding via HuggingFace AutoTokenizer for the same test strings.
Run this and diff against ./test_tokenizer_spm output IDs."""
import os
from transformers import AutoTokenizer

SNAP = os.path.expanduser(
    '~/.cache/huggingface/hub/'
    'models--mlx-community--Mixtral-8x7B-Instruct-v0.1-4bit/'
    'snapshots/4e8f70450ccdfa3a4b9a4133eaa0d88e43882383'
)

TESTS = [
    "Hello",
    "Hello, world!",
    "The capital of France is",
    "Paris",
    " Paris",
    "[INST] What is 2+2? [/INST]",
    "The quick brown fox jumps over the lazy dog.",
    "한국어 테스트",
]

def main():
    tok = AutoTokenizer.from_pretrained(SNAP, use_fast=True)
    for s in TESTS:
        ids = tok.encode(s, add_special_tokens=True)
        decoded = tok.decode(ids, skip_special_tokens=True)
        print(f"INPUT  : {s}")
        print(f"IDS({len(ids)}): {' '.join(str(i) for i in ids)}")
        print(f"DECODE : {decoded}")
        print()

if __name__ == '__main__':
    main()
