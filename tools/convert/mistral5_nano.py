"""Read Nano NVFP4 expert tensors in place, including the MTP predictor.

The source is the sojufx consolidated safetensors layout. No device packing or
requantization here. Each matrix owns three independent, possibly unaligned
ranges. Only unpack_row reads payload data, for offline numerical checks.
"""
from dataclasses import dataclass
import math

import torch

from tools.convert.sources.safetensors import SafetensorsSource, TensorInfo


@dataclass(frozen=True)
class ExpertMatrix:
    name: str
    packed: TensorInfo
    scales: TensorInfo
    multiplier: TensorInfo


def check_ranges(extents):
    by_file = {}
    for info in extents:
        by_file.setdefault(info.file, []).append((info.offset, info.offset + info.bytes))
    for file, ranges in by_file.items():
        end = 0
        for start, stop in sorted(ranges):
            if start < end:
                raise ValueError(f"{file}: overlapping tensors at byte {start}")
            end = stop


def expert_matrix(source: SafetensorsSource, name: str, rows: int, columns: int) -> ExpertMatrix:
    if rows <= 0 or columns <= 0 or columns % 16:
        raise ValueError(f"{name}: invalid NVFP4 matrix dimensions")

    def extent(suffix, dtype, shape, size):
        key = name + suffix
        info = source.describe(key)
        if (info.dtype, info.shape, info.bytes) != (dtype, shape, size):
            raise ValueError(f"{key}: expected {dtype} {shape} in {size} bytes, got {info}")
        return info

    matrix = ExpertMatrix(
        name,
        extent(".weight", "U8", (rows, columns // 2), rows * columns // 2),
        extent(".weight_scale", "F8_E4M3", (rows, columns // 16), rows * columns // 16),
        extent(".weight_scale_2", "F32", (1,), 4),
    )
    check_ranges((matrix.packed, matrix.scales, matrix.multiplier))
    return matrix


def unpack_row(source: SafetensorsSource, matrix: ExpertMatrix, row: int) -> torch.Tensor:
    rows, stride = matrix.packed.shape
    if not 0 <= row < rows:
        raise IndexError(row)
    data = source.read_flat(matrix.name + ".weight", row * stride, (row + 1) * stride)
    blocks = matrix.scales.shape[1]
    scales = source.read_flat(matrix.name + ".weight_scale", row * blocks, (row + 1) * blocks).double()
    multiplier = source.read_flat(matrix.name + ".weight_scale_2").item()
    if not math.isfinite(multiplier) or multiplier < 0 or not torch.isfinite(scales).all() or (scales < 0).any():
        raise ValueError(f"{matrix.name}: invalid NVFP4 scale")
    codes = torch.stack((data & 15, data >> 4), dim=1).flatten().long()
    levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    values = levels[codes & 7] * (1 - 2 * (codes >> 3))
    return values * scales.repeat_interleave(16) * multiplier


def expert_prefixes(pattern, mtp_layers):
    """Match compact runtime block numbers to Megatron sublayer indices."""
    from tools.convert.mistral5_gguf import parse_pattern

    position = 0
    for block, spec in enumerate(parse_pattern(pattern)):
        if spec["ffn"] == "moe":
            yield block, f"layers.{position}"
            position += 1
        position += 1
    if mtp_layers not in (0, 1):
        raise ValueError("expected at most one predictor layer")
    if mtp_layers:
        yield None, "mtp_layers.0"


def validate_inventory(names, pattern, mtp_layers, experts):
    """Check all six entries per expert without reading any shard."""
    remaining = {name for name in names if ".experts." in name}
    for _, prefix in expert_prefixes(pattern, mtp_layers):
        for index in range(experts):
            for part in ("w1", "w2"):
                for suffix in ("weight", "weight_scale", "weight_scale_2"):
                    name = f"{prefix}.experts.{index}.{part}.{suffix}"
                    if name not in remaining:
                        raise ValueError(f"missing routed tensor {name}")
                    remaining.remove(name)
    if remaining:
        raise ValueError(f"unexpected routed tensor {min(remaining)}")


def inspect_checkpoint(root, *, index_only=False):
    """Validate the NVFP4 expert layout. Full mode checks every shard header."""
    import json

    index_path = root / "consolidated.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(index_path)
    params = json.loads((root / "params.json").read_text(encoding="utf-8"))
    quant = params["quantization"]
    if not (params["converted"]["PackNvfp4RoutedExperts"] is True
            and quant["routed_experts_qformat"] == "nvfp4"
            and quant["routed_experts_block_size_in"] == 16
            and quant["routed_experts_scale_format"] == "float8_e4m3fn"
            and quant["routed_experts_global_scale_format"] == "float32_multiplier"):
        raise ValueError("unsupported Nano expert quantization")
    moe = params["moe"]
    pattern = params["hybrid_layer_pattern"]
    mtp = params["mtp"]["n_layers"]
    count = moe["num_experts"]
    latent, width = moe["expert_latent_dim"], moe["expert_hidden_dim"]
    if (len(pattern), count, latent, width, mtp) != (72, 512, 768, 4096, 1):
        raise ValueError("unexpected Nano expert geometry")
    prefixes = list(expert_prefixes(pattern, mtp))
    if len(prefixes) != 29 or params["n_layers"] != len(pattern):
        raise ValueError("unexpected Nano expert layer count")
    with SafetensorsSource(index_path) as source:
        validate_inventory(source.weight_map, pattern, mtp, count)
        from tools.convert.mistral5_nano_layout import check_layout
        layout = check_layout(source, params, index_only=index_only)
        size = 0
        if not index_only:
            check_ranges(source.describe(name) for name in source.weight_map)
            for _, prefix in prefixes:
                for index in range(count):
                    for part, rows, columns in (("w1", width, latent), ("w2", latent, width)):
                        matrix = expert_matrix(source, f"{prefix}.experts.{index}.{part}", rows, columns)
                        size += matrix.packed.bytes + matrix.scales.bytes + matrix.multiplier.bytes
        return dict(**layout, tensors=len(source.weight_map), experts=len(prefixes) * count,
                    expert_bytes=None if index_only else size, headers_checked=not index_only)


def tekken_vocabulary(data):
    """Encode the native byte ranks in the existing Mistral5 vocabulary resource."""
    import base64
    import struct

    config = data["config"]
    special = data["special_tokens"]
    vocab = data["vocab"]
    size = config["default_vocab_size"]
    if (len(special) != config["default_num_special_tokens"] or size != len(special) + len(vocab)
            or config["version"] != "v15"):
        raise ValueError("unexpected Tekken version or token counts")
    for group in (special, vocab):
        if any(token["rank"] != rank for rank, token in enumerate(group)):
            raise ValueError("non-contiguous Tekken token ranks")
    if len({t["token_str"] for t in special}) != len(special):
        raise ValueError("duplicate Tekken special token")
    if [t["token_str"] for t in special[1:3]] != ["<s>", "</s>"]:
        raise ValueError("unexpected Tekken BOS/EOS ids")

    # The runtime reverses GPT-2 byte-to-Unicode, including bytes outside UTF-8.
    extra = iter(range(256, 512))
    chars = [chr(i if 33 <= i <= 126 or 161 <= i <= 172 or i >= 174 else next(extra))
             for i in range(256)]
    output = bytearray(struct.pack("<I", size))

    def append(text):
        encoded = text.encode("utf-8")
        output.extend(struct.pack("<I", len(encoded)))
        output.extend(encoded)

    for token in special:
        append(token["token_str"])
    seen = set()
    for token in vocab:
        raw = base64.b64decode(token["token_bytes"], validate=True)
        if not raw or raw in seen:
            raise ValueError("empty or duplicate Tekken token")
        seen.add(raw)
        append("".join(chars[b] for b in raw))
    if any(bytes([i]) not in seen for i in range(256)):
        raise ValueError("incomplete Tekken byte alphabet")
    return bytes(output)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--index-only", action="store_true", help="Do not require the payload shards")
    args = parser.parse_args()
    print(json.dumps(inspect_checkpoint(args.root, index_only=args.index_only)))
