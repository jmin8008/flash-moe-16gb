#!/usr/bin/env python3
"""Export Mixtral (LLaMA-style SentencePiece BPE) tokenizer.json to flash-moe BPES binary.

Differences from the Qwen3 export_tokenizer.py:
- Magic is "BPES" instead of "BPET" (SentencePiece variant; consumer must use tokenizer_spm.h).
- Merges in Mixtral tokenizer.json are SPACE-JOINED STRINGS ('▁ t'), not list pairs.
- Vocab strings contain '▁' (U+2581) word-start markers; bytes are encoded as '<0xNN>'.
- No GPT-2 byte_to_unicode mapping; the C side reads vocab UTF-8 directly.

Binary format (little-endian):
  Header:
    magic       "BPES" (4 bytes)
    version     uint32 = 1
    vocab_size  uint32
    num_merges  uint32
    num_added   uint32
  Vocab section (sorted by token_id):
    For each entry: uint32 id, uint16 str_len, char[str_len]
  Merges section (ordered, index 0 = highest priority):
    For each entry: uint16 len_a, char[len_a], uint16 len_b, char[len_b]
  Added tokens section (special tokens to recognize on encode):
    For each entry: uint32 id, uint16 str_len, char[str_len]
"""
import json
import os
import struct
import sys

DEFAULT_SRC = (
    os.path.expanduser('~/.cache/huggingface/hub/'
                       'models--mlx-community--Mixtral-8x7B-Instruct-v0.1-4bit/'
                       'snapshots/4e8f70450ccdfa3a4b9a4133eaa0d88e43882383/tokenizer.json')
)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SRC
    dst = sys.argv[2] if len(sys.argv) > 2 else 'tokenizer.bin'

    with open(src, 'r', encoding='utf-8') as f:
        t = json.load(f)

    model = t['model']
    assert model.get('type') == 'BPE', f'expected BPE model, got {model.get("type")}'

    vocab: dict = model['vocab']             # str -> int
    merges_raw = model['merges']             # list of "a b" strings
    added: list = t.get('added_tokens', [])  # list of {id, content, special, ...}

    sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])

    merges = []
    for ms in merges_raw:
        a, sep, b = ms.partition(' ')
        if sep != ' ':
            raise ValueError(f'merge entry has no space separator: {ms!r}')
        merges.append((a, b))

    with open(dst, 'wb') as f:
        f.write(b'BPES')
        f.write(struct.pack('<I', 1))
        f.write(struct.pack('<I', len(sorted_vocab)))
        f.write(struct.pack('<I', len(merges)))
        f.write(struct.pack('<I', len(added)))

        for tok_str, tok_id in sorted_vocab:
            b = tok_str.encode('utf-8')
            if len(b) > 0xFFFF:
                raise ValueError(f'vocab token too long: {tok_str!r}')
            f.write(struct.pack('<I', tok_id))
            f.write(struct.pack('<H', len(b)))
            f.write(b)

        for a, b in merges:
            ab = a.encode('utf-8')
            bb = b.encode('utf-8')
            f.write(struct.pack('<H', len(ab)))
            f.write(ab)
            f.write(struct.pack('<H', len(bb)))
            f.write(bb)

        for tok in added:
            content = tok['content']
            cb = content.encode('utf-8')
            f.write(struct.pack('<I', tok['id']))
            f.write(struct.pack('<H', len(cb)))
            f.write(cb)

    sz = os.path.getsize(dst)
    print(f'Wrote {dst}:')
    print(f'  Vocab:        {len(sorted_vocab)} entries')
    print(f'  Merges:       {len(merges)} rules')
    print(f'  Added tokens: {len(added)} entries')
    print(f'  File size:    {sz / 1024 / 1024:.2f} MB')


if __name__ == '__main__':
    main()
