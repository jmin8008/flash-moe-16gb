"""Download MLX 4-bit Qwen3-30B-A3B-Thinking-2507 from HF with resume.
Total ~17.18GB across 4 safetensors shards."""
import sys
from huggingface_hub import snapshot_download

LOCAL_DIR = "/Users/open/workspace/flash-moe/metal_infer/qwen3_30b_src"

path = snapshot_download(
    repo_id="mlx-community/Qwen3-30B-A3B-Thinking-2507-4bit",
    local_dir=LOCAL_DIR,
    allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt", "*.jinja"],
    max_workers=4,
)
print(f"DONE: {path}", flush=True)
