"""Download MLX 4-bit Qwen3-235B-A22B-Instruct-2507 from HF with resume.
Total ~120 GB across 26 safetensors shards."""
import sys
from huggingface_hub import snapshot_download

LOCAL_DIR = "/Users/open/workspace/flash-moe/metal_infer/qwen3_235b_src"

path = snapshot_download(
    repo_id="mlx-community/Qwen3-235B-A22B-Instruct-2507-4bit",
    local_dir=LOCAL_DIR,
    allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt", "*.jinja"],
    max_workers=4,
)
print(f"DONE: {path}", flush=True)
