"""StreamedQuantizedSwitchLinear: drop-in replacement for mlx-lm's
QuantizedSwitchLinear that reads K active experts from disk per call instead
of holding all N experts as a stacked mx.array.

Storage format: flash-moe `packed_experts/layer_*.bin` — each file holds the
full 128-expert (gate, up, down) stack for one layer in the layout described
by `layout.json`. Per E0 verification, this is binary-compatible with mlx's
4-bit affine quantization (uint32-packed weight, bf16 scales/biases,
group_size=64).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np


_NP_FROM_DTYPE = {"U32": np.uint32, "I32": np.int32, "F16": np.uint16,
                   "BF16": np.uint16, "F32": np.float32, "U16": np.uint16, "U8": np.uint8}
_MX_FROM_DTYPE = {"F16": mx.float16, "BF16": mx.bfloat16, "F32": mx.float32}


class SafetensorsExpertReader:
    """Maps safetensors tensor names to (path, abs_offset, size, shape, dtype)
    by parsing all `*.safetensors` headers in a directory once.

    Designed for streaming reads of the K active rows of a stacked MoE expert
    tensor. Unlike the packed-experts format, safetensors does not place
    W/S/B for one projection adjacent on disk — each tensor lives in its own
    contiguous block, possibly in different shard files. So per call we
    issue 3 preads per active expert (W, S, B), parallelized via the shared
    `StreamedQuantizedSwitchLinear._io_pool`.
    """

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self.tensor_map: dict[str, tuple[Path, int, int, list, str]] = {}
        self._fds: dict[Path, int] = {}
        for st in sorted(self.model_dir.glob("*.safetensors")):
            self._parse(st)

    def _parse(self, path: Path):
        with open(path, "rb") as f:
            hl = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(hl))
        data_start = 8 + hl
        for name, info in h.items():
            if name == "__metadata__":
                continue
            o0, o1 = info["data_offsets"]
            self.tensor_map[name] = (path, data_start + o0, o1 - o0,
                                     info["shape"], info["dtype"])

    def get_info(self, name: str):
        if name not in self.tensor_map:
            raise KeyError(f"tensor not found: {name}")
        return self.tensor_map[name]

    def fd(self, path: Path) -> int:
        if path not in self._fds:
            self._fds[path] = os.open(str(path), os.O_RDONLY)
        return self._fds[path]

    def close(self):
        for fd in self._fds.values():
            try: os.close(fd)
            except OSError: pass
        self._fds.clear()


class SafetensorsStreamedSwitchLinear(nn.Module):
    """Streamed projection that pread's from raw safetensors files.

    Use this when packed_experts/ extraction is impossible (e.g. 235B on a
    16 GB device with limited disk). Auto-detects float16 vs bfloat16
    scale/bias dtype from the safetensors header.
    """

    def __init__(self, reader: SafetensorsExpertReader, prefix: str,
                 group_size: int, bits: int):
        super().__init__()
        self._reader = reader
        # prefix e.g. "model.layers.0.mlp.switch_mlp.gate_proj"
        self._w_info = reader.get_info(f"{prefix}.weight")
        self._s_info = reader.get_info(f"{prefix}.scales")
        self._b_info = reader.get_info(f"{prefix}.biases")

        # weight shape is [E, out, in/(32/bits)]
        wp, _, w_sz, w_shape, w_dt = self._w_info
        if w_dt != "U32":
            raise ValueError(f"weight dtype must be U32 (packed), got {w_dt}")
        if len(w_shape) != 3:
            raise ValueError(f"expected weight shape [E,out,in/8], got {w_shape}")

        self._num_experts = w_shape[0]
        self.out_dim = w_shape[1]
        self.group_size = group_size
        self.bits = bits
        # in_dim: each uint32 packs (32/bits) values
        self.in_dim = w_shape[2] * (32 // bits)

        # per-expert byte sizes
        self._w_row_bytes = w_sz // self._num_experts
        self._s_row_bytes = self._s_info[2] // self._num_experts
        self._b_row_bytes = self._b_info[2] // self._num_experts
        # per-expert numpy shapes
        self._w_row_shape = tuple(w_shape[1:])
        self._s_row_shape = tuple(self._s_info[3][1:])
        self._b_row_shape = tuple(self._b_info[3][1:])
        self._s_dtype_str = self._s_info[4]
        # mlx target dtype for view
        if self._s_dtype_str not in ("F16", "BF16"):
            raise ValueError(f"scales dtype {self._s_dtype_str} unsupported")
        self._mx_sb_dtype = _MX_FROM_DTYPE[self._s_dtype_str]

    @property
    def num_experts(self) -> int:
        return self._num_experts

    @property
    def input_dims(self) -> int:
        return self.in_dim

    @property
    def output_dims(self) -> int:
        return self.out_dim

    def _read_row(self, info, row_bytes: int, expert_idx: int) -> bytes:
        path, abs_off, _, _, _ = info
        fd = self._reader.fd(path)
        return os.pread(fd, row_bytes, abs_off + expert_idx * row_bytes)

    def _load_stack(self, unique_experts: Sequence[int]):
        K = len(unique_experts)
        W_np = np.empty((K, *self._w_row_shape), dtype=np.uint32)
        S_np = np.empty((K, *self._s_row_shape), dtype=np.uint16)
        B_np = np.empty((K, *self._b_row_shape), dtype=np.uint16)

        def fill(i_e):
            i, e = i_e
            wb = self._read_row(self._w_info, self._w_row_bytes, e)
            sb = self._read_row(self._s_info, self._s_row_bytes, e)
            bb = self._read_row(self._b_info, self._b_row_bytes, e)
            W_np[i] = np.frombuffer(wb, dtype=np.uint32).reshape(*self._w_row_shape)
            S_np[i] = np.frombuffer(sb, dtype=np.uint16).reshape(*self._s_row_shape)
            B_np[i] = np.frombuffer(bb, dtype=np.uint16).reshape(*self._b_row_shape)

        if K == 1:
            fill((0, unique_experts[0]))
        else:
            list(StreamedQuantizedSwitchLinear._io_pool().map(
                fill, list(enumerate(unique_experts))))

        W = mx.array(W_np)
        S = mx.array(S_np).view(self._mx_sb_dtype)
        B = mx.array(B_np).view(self._mx_sb_dtype)
        return W, S, B

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False):
        flat = [int(v) for v in indices.flatten().tolist()]
        unique = sorted(set(flat))
        remap = {e: i for i, e in enumerate(unique)}
        small_indices = mx.array(
            np.array([remap[e] for e in flat], dtype=np.int32).reshape(indices.shape),
            dtype=mx.uint32,
        )
        W, S, B = self._load_stack(unique)
        return mx.gather_qmm(
            x, W, S, B,
            rhs_indices=small_indices, transpose=True,
            group_size=self.group_size, bits=self.bits, sorted_indices=False,
        )


class SafetensorsStreamedSwitchGLU(nn.Module):
    """SwitchGLU replacement that streams every projection from safetensors."""

    def __init__(self, reader: SafetensorsExpertReader, layer_idx: int,
                 group_size: int, bits: int, activation: nn.Module | None = None):
        super().__init__()
        if activation is None:
            from mlx_lm.models.switch_layers import SwiGLU
            activation = SwiGLU()
        prefix = f"model.layers.{layer_idx}.mlp.switch_mlp"
        self.gate_proj = SafetensorsStreamedSwitchLinear(reader, f"{prefix}.gate_proj", group_size, bits)
        self.up_proj = SafetensorsStreamedSwitchLinear(reader, f"{prefix}.up_proj", group_size, bits)
        self.down_proj = SafetensorsStreamedSwitchLinear(reader, f"{prefix}.down_proj", group_size, bits)
        self.activation = activation

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        do_sort = bool(indices.size >= 64)
        if do_sort:
            from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort
            x, idx, inv_order = _gather_sort(x, indices)
        else:
            idx = indices
            inv_order = None

        x_up = self.up_proj(x, idx, sorted_indices=do_sort)
        x_gate = self.gate_proj(x, idx, sorted_indices=do_sort)
        x = self.down_proj(self.activation(x_up, x_gate), idx, sorted_indices=do_sort)

        if do_sort:
            from mlx_lm.models.switch_layers import _scatter_unsort
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)


@dataclass
class LayoutInfo:
    expert_size: int
    num_experts: int
    hidden: int
    moe_intermediate: int
    group_size: int
    bits: int
    components: dict  # name -> {offset, size}

    @classmethod
    def load(cls, layout_path: str | Path) -> "LayoutInfo":
        d = json.loads(Path(layout_path).read_text())
        return cls(
            expert_size=d["expert_size"],
            num_experts=d["num_experts"],
            hidden=d["hidden"],
            moe_intermediate=d["moe_intermediate"],
            group_size=d["group_size"],
            bits=d["bits"],
            components={c["name"]: c for c in d["components"]},
        )


class StreamedQuantizedSwitchLinear(nn.Module):
    """Streams one projection (gate_proj | up_proj | down_proj) for one MoE layer.

    Construction takes the file holding all experts of *one layer* and a
    projection name. Each `__call__` pread()s only the K experts named by
    `indices`, builds a K-row stacked `mx.array`, and routes through
    `mx.gather_qmm`.

    Parameters live ENTIRELY off-array — no `mx.array` weights are stored.
    The `os` file descriptor is the only persistent resource.
    """

    def __init__(self, file_path: str | Path, layout: LayoutInfo, proj_name: str):
        super().__init__()
        if proj_name not in ("gate_proj", "up_proj", "down_proj"):
            raise ValueError(f"unknown proj_name {proj_name!r}")

        self._file_path = str(file_path)
        self._layout = layout
        self._proj = proj_name
        self._fd = os.open(self._file_path, os.O_RDONLY)

        # Shapes per Qwen3 MoE convention:
        # gate/up: out = moe_intermediate, in = hidden
        # down:    out = hidden,           in = moe_intermediate
        if proj_name == "down_proj":
            self.out_dim = layout.hidden
            self.in_dim = layout.moe_intermediate
        else:
            self.out_dim = layout.moe_intermediate
            self.in_dim = layout.hidden

        c = layout.components
        self._w_off = c[f"{proj_name}.weight"]["offset"]
        self._w_sz = c[f"{proj_name}.weight"]["size"]
        self._s_off = c[f"{proj_name}.scales"]["offset"]
        self._s_sz = c[f"{proj_name}.scales"]["size"]
        self._b_off = c[f"{proj_name}.biases"]["offset"]
        self._b_sz = c[f"{proj_name}.biases"]["size"]
        self.group_size = layout.group_size
        self.bits = layout.bits

        # cache shape constants
        self._w_shape = (self.out_dim, self.in_dim // 8)
        self._sb_shape = (self.out_dim, self.in_dim // layout.group_size)

    @property
    def num_experts(self) -> int:
        return self._layout.num_experts

    @property
    def input_dims(self) -> int:
        return self.in_dim

    @property
    def output_dims(self) -> int:
        return self.out_dim

    def close(self):
        if self._fd is not None and self._fd >= 0:
            os.close(self._fd)
            self._fd = -1

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- Streaming load ----

    # Class-level thread pool: GIL releases during os.pread, so a small pool
    # gives real parallelism on the SSD queue. Sized for typical K=8 active
    # experts × 3 projections per layer.
    _IO_POOL: concurrent.futures.ThreadPoolExecutor | None = None
    _POOL_LOCK = threading.Lock()

    @classmethod
    def _io_pool(cls) -> concurrent.futures.ThreadPoolExecutor:
        with cls._POOL_LOCK:
            if cls._IO_POOL is None:
                # 16 workers covers worst case (K=8 × 3 projs interleaved) without
                # oversubscribing; M4 SSD handles ~8-16 parallel reads efficiently.
                cls._IO_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=16, thread_name_prefix="moe-io"
                )
            return cls._IO_POOL

    def _load_one_fused(self, expert_idx: int):
        """One pread covering W + S + B contiguously for one expert/projection.

        layout.json places the three components contiguously inside an expert
        tile, so a single read from `_w_off` through `_b_off + _b_sz` covers
        all three. Saves 2 syscalls per expert per projection (3x → 1x).
        """
        base = expert_idx * self._layout.expert_size
        start = self._w_off
        end = self._b_off + self._b_sz
        blob = os.pread(self._fd, end - start, base + start)
        w_end = self._w_sz
        s_start = self._s_off - start
        s_end = s_start + self._s_sz
        b_start = self._b_off - start
        b_end = b_start + self._b_sz
        w = np.frombuffer(blob, dtype=np.uint32, count=self._w_sz // 4,
                          offset=0).reshape(self._w_shape)
        s = np.frombuffer(blob, dtype=np.uint16, count=self._s_sz // 2,
                          offset=s_start).reshape(self._sb_shape)
        b = np.frombuffer(blob, dtype=np.uint16, count=self._b_sz // 2,
                          offset=b_start).reshape(self._sb_shape)
        return w, s, b

    # Backward-compat alias.
    _load_one = _load_one_fused

    def _load_stack(self, unique_experts: Sequence[int]):
        """Read the requested experts in parallel and return stacked mx.arrays [K_unique, ...].

        Note: scales/biases are stored as float16 by mlx-lm's quantization (the
        Qwen3-30B weights were originally fp16-source). Earlier code viewed
        the same bits as bfloat16 — same byte pattern, completely different
        values, which silently corrupted output until end-to-end generation
        revealed the bug.
        """
        K = len(unique_experts)
        Ws = np.empty((K, *self._w_shape), dtype=np.uint32)
        Ss = np.empty((K, *self._sb_shape), dtype=np.uint16)
        Bs = np.empty((K, *self._sb_shape), dtype=np.uint16)

        def load_into(i_e):
            i, e = i_e
            w, s, b = self._load_one_fused(e)
            Ws[i] = w
            Ss[i] = s
            Bs[i] = b

        if K == 1:
            load_into((0, unique_experts[0]))
        else:
            pool = self._io_pool()
            list(pool.map(load_into, enumerate(unique_experts)))

        W = mx.array(Ws)
        S = mx.array(Ss).view(mx.float16)
        B = mx.array(Bs).view(mx.float16)
        return W, S, B

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False):
        # Single-token decode path: indices.shape is (B, K). Multi-token (e.g. prompt)
        # gives (B, T, K). We collapse to a flat list.
        flat = [int(v) for v in indices.flatten().tolist()]

        unique = sorted(set(flat))
        remap = {e: i for i, e in enumerate(unique)}
        small_indices = mx.array(
            np.array([remap[e] for e in flat], dtype=np.int32).reshape(indices.shape),
            dtype=mx.uint32,
        )

        W, S, B = self._load_stack(unique)
        out = mx.gather_qmm(
            x,
            W,
            S,
            B,
            rhs_indices=small_indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            sorted_indices=False,  # remapped indices not necessarily sorted
        )
        return out


class MmapStreamedSwitchLinear(nn.Module):
    """Streaming variant that slices mmap'd weights instead of pread'ing a packed file.

    Wraps a vanilla `QuantizedSwitchLinear`'s W/S/B mx.arrays (which mlx-lm
    has loaded via safetensors mmap). On each call we slice the K active
    expert rows; only those pages get faulted into RSS. No separate packed
    file format required — works on any mlx-quantized MoE checkpoint.

    Use this when packed_experts/* doesn't exist (e.g. 235B where extraction
    would exceed available disk).
    """

    def __init__(self, full_W: mx.array, full_S: mx.array, full_B: mx.array,
                 group_size: int, bits: int, num_experts: int):
        super().__init__()
        # Underscore prefix keeps these out of mlx's parameter tree, so they
        # don't get re-evaluated as a single bag of params and they don't
        # appear in tree_flatten's structural recursion. The mx.array refs
        # themselves still keep the mmap'd buffers alive.
        self._full_W = full_W
        self._full_S = full_S
        self._full_B = full_B
        self.group_size = group_size
        self.bits = bits
        self._num_experts = num_experts

    @property
    def num_experts(self) -> int:
        return self._num_experts

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False):
        flat = [int(v) for v in indices.flatten().tolist()]
        unique = sorted(set(flat))
        remap = {e: i for i, e in enumerate(unique)}
        small_indices = mx.array(
            np.array([remap[e] for e in flat], dtype=np.int32).reshape(indices.shape),
            dtype=mx.uint32,
        )
        # Take K rows from the mmap'd full stack — only K_unique pages of source
        # get faulted in.
        idx_arr = mx.array(np.array(unique, dtype=np.int32))
        W = self._full_W[idx_arr]
        S = self._full_S[idx_arr]
        B = self._full_B[idx_arr]

        return mx.gather_qmm(
            x, W, S, B,
            rhs_indices=small_indices, transpose=True,
            group_size=self.group_size, bits=self.bits, sorted_indices=False,
        )


class MmapStreamedSwitchGLU(nn.Module):
    """Replacement for SwitchGLU that wraps an existing vanilla SwitchGLU's
    weights with `MmapStreamedSwitchLinear`s."""

    def __init__(self, vanilla_switchglu: nn.Module, num_experts: int):
        super().__init__()
        v = vanilla_switchglu
        gp, up, dp = v.gate_proj, v.up_proj, v.down_proj
        gs = gp.group_size
        bits = gp.bits
        self.gate_proj = MmapStreamedSwitchLinear(gp["weight"], gp["scales"], gp["biases"],
                                                   gs, bits, num_experts)
        self.up_proj = MmapStreamedSwitchLinear(up["weight"], up["scales"], up["biases"],
                                                 gs, bits, num_experts)
        self.down_proj = MmapStreamedSwitchLinear(dp["weight"], dp["scales"], dp["biases"],
                                                   gs, bits, num_experts)
        self.activation = v.activation

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x = mx.expand_dims(x, (-2, -3))
        do_sort = bool(indices.size >= 64)
        if do_sort:
            from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort
            x, idx, inv_order = _gather_sort(x, indices)
        else:
            idx = indices
            inv_order = None

        x_up = self.up_proj(x, idx, sorted_indices=do_sort)
        x_gate = self.gate_proj(x, idx, sorted_indices=do_sort)
        x = self.down_proj(self.activation(x_up, x_gate), idx, sorted_indices=do_sort)

        if do_sort:
            from mlx_lm.models.switch_layers import _scatter_unsort
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)


class StreamedSwitchGLU(nn.Module):
    """Drop-in for mlx-lm's SwitchGLU using three StreamedQuantizedSwitchLinear."""

    def __init__(self, file_path: str | Path, layout: LayoutInfo,
                 activation: nn.Module | None = None):
        super().__init__()
        if activation is None:
            from mlx_lm.models.switch_layers import SwiGLU
            activation = SwiGLU()
        self.gate_proj = StreamedQuantizedSwitchLinear(file_path, layout, "gate_proj")
        self.up_proj = StreamedQuantizedSwitchLinear(file_path, layout, "up_proj")
        self.down_proj = StreamedQuantizedSwitchLinear(file_path, layout, "down_proj")
        self.activation = activation

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        # mirror mlx-lm SwitchGLU: prepend two unit dims to x
        x = mx.expand_dims(x, (-2, -3))
        # decode-path: do_sort = indices.size >= 64. For decode (K=8), do_sort=False.
        do_sort = bool(indices.size >= 64)
        if do_sort:
            from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort
            x, idx, inv_order = _gather_sort(x, indices)
        else:
            idx = indices
            inv_order = None

        x_up = self.up_proj(x, idx, sorted_indices=do_sort)
        x_gate = self.gate_proj(x, idx, sorted_indices=do_sort)
        x = self.down_proj(self.activation(x_up, x_gate), idx, sorted_indices=do_sort)

        if do_sort:
            from mlx_lm.models.switch_layers import _scatter_unsort
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)
