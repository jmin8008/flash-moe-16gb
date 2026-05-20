#!/usr/bin/env python3
"""Export vocab.bin for flash-moe `infer` from a HuggingFace tokenizer.

Format (matches load_vocab in infer.m):
    uint32 num_entries
    uint32 max_id
    For each id 0..num_entries-1:
        uint16 byte_len
        char[byte_len]  # decoded UTF-8 string for that single token id

Usage: export_vocab.py <hf_model_dir_or_tokenizer_dir> [output.bin]
"""
import struct
import sys
from pathlib import Path

from transformers import AutoTokenizer


def main():
    if len(sys.argv) < 2:
        print("usage: export_vocab.py <model_dir> [output.bin]", file=sys.stderr)
        sys.exit(2)
    model_dir = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "vocab.bin"

    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    vocab_size = len(tok.get_vocab())
    max_id = max(tok.get_vocab().values())
    num_entries = max_id + 1

    print(f"vocab_size={vocab_size}, max_id={max_id}, writing {num_entries} entries")

    with open(out_path, "wb") as f:
        f.write(struct.pack("<II", num_entries, max_id))
        for tid in range(num_entries):
            try:
                s = tok.decode([tid], skip_special_tokens=False)
            except Exception:
                s = ""
            data = s.encode("utf-8")
            if len(data) > 65535:
                data = data[:65535]
            f.write(struct.pack("<H", len(data)))
            f.write(data)

    print(f"wrote {out_path} ({Path(out_path).stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
