"""DeepSeek-V4.1 metadata-only artifact over an unchanged llama.cpp-layout GGUF split.

Targets the llama.cpp `deepseek41` GGUF layout (for example Unsloth's
DeepSeek-V4.1-Flash-1214 "UD" quants): every tensor keeps its own stored format, chosen
per tensor by the quantizer, and is read in place from the original shards. The entry
file holds only the directory, tokenizer/template resources, the Engram token map and the
expert/Engram extents (a few MiB); dense parameters are directory objects inside external
file records that point at the GGUF shards. No weight byte is copied, widened or
requantized; BF16 vectors are widened exactly at load time by the native model.

The Engram table is the `per_layer_token_embd` tensor (rows of every Engram layer
concatenated in layer order, absolute head offsets in `ple.head_offsets`), either inside the
split or in a standalone table file (`--engram`, the counterpart of llama.cpp `--ple FILE`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import uuid
from pathlib import Path

from tools.artifact.formats import GGUF_FORMATS_BY_TYPE
from tools.artifact.framing import HEADER, MAGIC, PAYLOAD_ALIGNMENT
from tools.artifact.schema import align_up, encode_directory, parse_directory
from .deepseek_v41 import SQRT_SOFTPLUS_GATING, text_config
from .sources.gguf_file import GGUFFile, GGUFShards, TensorInfo

ARCH = "deepseek41."
MAX_OUTPUT_BYTES = 256 * 1024 * 1024  # metadata artifact only
# Stored formats the native DeepSeek path decodes exactly (dense projections, experts, rows).
DENSE_TYPES = {8, 13, 14}            # Q8_0, Q5_K, Q6_K (attention, shared experts, head, engram_kv)
EXPERT_TYPES = {13, 16, 17, 18, 21, 22, 29, 39}  # Q5_K IQ2_XXS IQ2_XS IQ3_XXS IQ3_S IQ2_S IQ1_M MXFP4
ENGRAM_TYPES = {8, 13, 14, 20}       # Q8_0, Q5_K, Q6_K, IQ4_NL rows of 256 values
FLOAT_TYPES = {0, 30}                # F32, BF16 vectors (BF16 widened exactly on load)
TYPE_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
              14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
              21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 39: "MXFP4"}


def fnv1a64(payload: bytes) -> str:
    value = 14695981039346656037
    for byte in payload:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def reference_primes(layers: int, ngram_size: int, heads: int, vocab: int) -> list[list[int]]:
    """inference/engram.py EngramLayout.from_args: unused primes above vocab-1, drawn in order."""
    seen, result = set(), []
    for _ in range(layers):
        row = []
        for _ in range(ngram_size - 1):
            current = vocab - 1
            for _ in range(heads):
                current += 1
                while not _is_prime(current) or current in seen:
                    current += 1
                seen.add(current)
                row.append(current)
        result.append(row)
    return result


def reference_multipliers(layer_ids, ngram_size: int, compressed_vocab: int):
    """inference/engram.py compute_hash_multipliers (numpy PCG64); None without numpy."""
    try:
        import numpy as np
    except ImportError:
        return None
    bound = max(1, ((2**63 - 1) // compressed_vocab) // 2)
    return [[int(v) * 2 + 1 for v in np.random.default_rng(10007 * layer).integers(
        low=0, high=bound, size=(ngram_size,), dtype=np.int64)] for layer in layer_ids]


class Sources:
    """The split's shards plus an optional standalone Engram table file."""

    def __init__(self, first_shard: Path, engram: Path | None) -> None:
        self.split = GGUFShards(first_shard)
        self.kv = self.split.kv
        self.engram_file = GGUFFile(engram) if engram is not None else None
        self.files: list[GGUFFile] = list(self.split.files)
        if self.engram_file is not None:
            self.files.append(self.engram_file)

    def table(self) -> tuple[GGUFFile, TensorInfo]:
        name = "per_layer_token_embd.weight"
        if self.engram_file is not None:
            return self.engram_file, self.engram_file.info(name)
        return self.split.file(name), self.split.info(name)


def validate(kv: dict, config: dict) -> None:
    if kv.get("general.architecture") != "deepseek41":
        raise ValueError("expected a llama.cpp deepseek41 GGUF")
    layers = config["num_hidden_layers"]
    expected = {
        "block_count": layers, "embedding_length": config["hidden_size"],
        "attention.head_count": config["num_attention_heads"], "attention.head_count_kv": 1,
        "attention.key_length": config["head_dim"], "attention.value_length": config["head_dim"],
        "rope.dimension_count": config["qk_rope_head_dim"],
        "attention.q_lora_rank": config["q_lora_rank"],
        "attention.output_group_count": config["o_groups"],
        "attention.output_lora_rank": config["o_lora_rank"],
        "attention.sliding_window": config["sliding_window"],
        "expert_count": config["n_routed_experts"], "expert_used_count": config["num_experts_per_tok"],
        "expert_feed_forward_length": config["moe_intermediate_size"], "expert_shared_count": 1,
        "expert_gating_func": SQRT_SOFTPLUS_GATING, "expert_weights_norm": True,
        "attention.indexer.head_count": config["index_n_heads"],
        "attention.indexer.key_length": config["index_head_dim"],
        "attention.indexer.top_k": config["index_topk"],
        "attention.indexer.candidate_source_layer": config["candidate_source_layer_id"],
        "attention.indexer.candidate_top_k_blocks": config["candidate_topk_blocks"],
        "attention.indexer.candidate_block_size": config["candidate_block_size"],
        "hyper_connection.count": config["hc_mult"],
        "hyper_connection.sinkhorn_iterations": config["hc_sinkhorn_iters"],
        "ple.ngram_size": config["engram_max_ngram_size"],
        "ple.heads_per_ngram": config["engram_n_heads"],
        "embedding_length_per_layer_input": config["engram_head_dim"],
        "engram.pad_token_id": config["engram_pad_token_id"],
        "engram.compressed_vocab_size": config["engram_compressed_vocab_size"],
        "rope.scaling.original_context_length":
            config["rope_scaling"]["original_max_position_embeddings"],
        "hash_layer_count": 0,
    }
    token_map = kv.get(ARCH + "engram.token_map")
    if ARCH + "engram.compressed_vocab_size" not in kv and token_map:
        # Some GGUFs (AtomicChat GSQ-RCO) omit the key; the token map's range implies it.
        if max(token_map) + 1 != config["engram_compressed_vocab_size"]:
            raise ValueError("engram.token_map range differs from engram_compressed_vocab_size")
        expected.pop("engram.compressed_vocab_size")
    for key, value in expected.items():
        if kv.get(ARCH + key) != value:
            raise ValueError(f"{ARCH + key} is {kv.get(ARCH + key)!r}, config says {value!r}")
    lists = {"attention.compress_ratios": config["compress_ratios"],
             "attention.kv_source_layers": config["kv_source_layer_ids"],
             "attention.indexer.source_layers": config["index_source_layer_ids"],
             "ple.layers": config["engram_layer_ids"]}
    for key, value in lists.items():
        if list(kv.get(ARCH + key, []))[:len(value)] != value:
            raise ValueError(f"{ARCH + key} differs from the config")
    reals = {"expert_weights_scale": config["routed_scaling_factor"],
             "rope.freq_base": config["rope_theta"],
             "attention.compress_rope_freq_base": config["compress_rope_theta"],
             "rope.scaling.factor": config["rope_scaling"]["factor"],
             "rope.scaling.yarn_beta_fast": config["rope_scaling"]["beta_fast"],
             "rope.scaling.yarn_beta_slow": config["rope_scaling"]["beta_slow"],
             "attention.layer_norm_rms_epsilon": config["rms_norm_eps"],
             "hyper_connection.epsilon": config["hc_eps"]}
    for key, value in reals.items():
        stored = float(kv.get(ARCH + key, math.nan))
        if not math.isfinite(stored) or abs(stored - value) > 1e-6 * abs(value):
            raise ValueError(f"{ARCH + key} differs from the config's {value!r}")
    for key in ("swiglu_clamp_exp", "swiglu_clamp_shexp"):
        if any(float(item) != config["swiglu_limit"] for item in kv.get(ARCH + key, [])[:layers]):
            raise ValueError(f"{key} differs from swiglu_limit")


def engram_constants(kv: dict, config: dict, engram_vocab: int) -> dict:
    """Layer-local hash constants from the ple.* keys, checked against inference/engram.py."""
    layer_ids = config["engram_layer_ids"]
    layers, ngram = len(layer_ids), config["engram_max_ngram_size"]
    columns = (ngram - 1) * config["engram_n_heads"]
    rows = config["engram_num_embeddings"]
    multipliers = list(kv[ARCH + "ple.layer_multipliers"])
    sizes = list(kv[ARCH + "ple.head_vocab_sizes"])
    absolute = list(kv[ARCH + "ple.head_offsets"])
    token_map = list(kv[ARCH + "engram.token_map"])
    cvocab = config["engram_compressed_vocab_size"]
    if (len(multipliers) != layers * ngram or len(sizes) != layers * columns
            or len(absolute) != layers * columns or len(token_map) != config["vocab_size"]):
        raise ValueError("ple/engram metadata lengths differ from the configured geometry")
    if min(token_map) < 0 or max(token_map) >= cvocab:
        raise ValueError("engram.token_map holds out-of-range compressed ids")
    primes = [sizes[i * columns:(i + 1) * columns] for i in range(layers)]
    if primes != reference_primes(layers, ngram, config["engram_n_heads"], engram_vocab):
        raise ValueError("ple.head_vocab_sizes differ from the reference prime layout")
    mult = [multipliers[i * ngram:(i + 1) * ngram] for i in range(layers)]
    reference = reference_multipliers(layer_ids, ngram, cvocab)
    if reference is not None and reference != mult:
        raise ValueError("ple.layer_multipliers differ from the reference PCG64 multipliers")
    if max(multipliers) > (2**63 - 1) // cvocab:
        raise ValueError("an Engram multiplier would overflow the hash")
    offsets, begin = [], 0
    for layer in range(layers):
        local, cursor = [], 0
        for column in range(columns):
            if absolute[layer * columns + column] != begin + cursor:
                raise ValueError("ple.head_offsets are not the concatenated per-layer layout")
            local.append(cursor)
            cursor += primes[layer][column]
        if cursor != rows[layer]:
            raise ValueError("Engram prime sums differ from engram_num_embeddings")
        offsets.append(local)
        begin += rows[layer]
    pad = config["engram_pad_token_id"]
    return {"token_map": token_map, "multipliers": mult, "primes": primes, "offsets": offsets,
            "pad_id": token_map[pad], "table_rows": begin}


def parameters(src: Sources, config: dict) -> list[tuple[str, str, tuple[int, ...], tuple[str, ...], str]]:
    """(parameter, tensor, shape, inputs, kind) with kind 'matrix' or 'vector'."""
    hidden, vocab = config["hidden_size"], config["vocab_size"]
    heads, head_dim, hc = config["num_attention_heads"], config["head_dim"], config["hc_mult"]
    mixes = (2 + hc) * hc
    q_rank, o_rank, groups = config["q_lora_rank"], config["o_lora_rank"], config["o_groups"]
    ix_heads, ix_dim = config["index_n_heads"], config["index_head_dim"]
    experts, width = config["n_routed_experts"], config["moe_intermediate_size"]
    out = [("text/token_embedding", "token_embd.weight", (vocab, hidden), (), "matrix"),
           ("text/output_head", "output.weight", (vocab, hidden), ("text/final_hidden",), "matrix"),
           ("text/final_norm", "output_norm.weight", (hidden,), (), "vector")]
    for layer in range(config["num_hidden_layers"]):
        p, s = f"text/layers/{layer}/", f"blk.{layer}."
        for site, stored in (("hc_attention/", "attn"), ("hc_ffn/", "ffn")):
            out.append((p + site + "fn", s + f"hc_{stored}_fn.weight", (mixes, hc * hidden), (), "vector"))
            out.append((p + site + "base", s + f"hc_{stored}_base.weight", (mixes,), (), "vector"))
            out.append((p + site + "scale", s + f"hc_{stored}_scale.weight", (3,), (), "vector"))
        out.append((p + "attention_norm", s + "attn_norm.weight", (hidden,), (), "vector"))
        out.append((p + "ffn_norm", s + "ffn_norm.weight", (hidden,), (), "vector"))
        a = p + "attention/"
        out.append((a + "query_a", s + "attn_q_a.weight", (q_rank, hidden), (p + "attention_input",), "matrix"))
        out.append((a + "kv", s + "attn_kv.weight", (head_dim, hidden), (p + "attention_input",), "matrix"))
        out.append((a + "query_a_norm", s + "attn_q_a_norm.weight", (q_rank,), (), "vector"))
        out.append((a + "kv_norm", s + "attn_kv_a_norm.weight", (head_dim,), (), "vector"))
        out.append((a + "query_b", s + "attn_q_b.weight", (heads * head_dim, q_rank), (a + "query_latent",), "matrix"))
        out.append((a + "output_a", s + "attn_output_a.weight", (groups * o_rank, heads * head_dim // groups),
                    (a + "grouped_output",), "matrix"))
        out.append((a + "output_b", s + "attn_output_b.weight", (hidden, groups * o_rank), (a + "output_latent",), "matrix"))
        out.append((a + "sinks", s + "attn_sinks.weight", (heads,), (), "vector"))
        if layer in config["kv_source_layer_ids"]:
            out.append((a + "compressor/kv", s + "attn_compressor_kv.weight", (head_dim, hidden), (), "vector"))
            if config["compress_ratios"][layer] == 2:
                out.append((a + "compressor/gate", s + "attn_compressor_gate.weight", (head_dim, hidden), (), "vector"))
            out.append((a + "compressor/norm", s + "attn_compressor_norm.weight", (head_dim,), (), "vector"))
            out.append((a + "indexer/key", s + "indexer.attn_k.weight", (ix_dim, head_dim), (), "vector"))
            out.append((a + "indexer/key_norm", s + "indexer.k_norm.weight", (ix_dim,), (), "vector"))
        if layer in config["index_source_layer_ids"]:
            out.append((a + "indexer/query", s + "indexer.attn_q_b.weight", (ix_heads * ix_dim, q_rank), (), "vector"))
            out.append((a + "indexer/weights", s + "indexer.proj.weight", (ix_heads, hidden), (), "vector"))
        m = p + "moe/"
        out.append((m + "router", s + "ffn_gate_inp.weight", (experts, hidden), (), "vector"))
        out.append((m + "router_bias", s + "exp_probs_b.bias", (experts,), (), "vector"))
        out.append((m + "shared_gate", s + "ffn_gate_shexp.weight", (width, hidden), (m + "input",), "matrix"))
        out.append((m + "shared_up", s + "ffn_up_shexp.weight", (width, hidden), (m + "input",), "matrix"))
        out.append((m + "shared_down", s + "ffn_down_shexp.weight", (hidden, width), (m + "shared_product",), "matrix"))
        if layer in config["engram_layer_ids"]:
            e = p + "engram/"
            cols = (config["engram_max_ngram_size"] - 1) * config["engram_n_heads"]
            out.append((e + "projection", s + "engram_kv.weight", ((hc + 1) * hidden, cols * config["engram_head_dim"]),
                        (e + "rows",), "matrix"))
            # llama.cpp stores q_weight * k_weight (BF16 x BF16, exact in FP32) as one F32 tensor.
            out.append((e + "gate", s + "engram_gate.weight", (hc, hidden), (), "vector"))
    return out


def prepare(hf_dir: Path, gguf: Path, engram: Path | None):
    raw_config = json.loads((hf_dir / "config.json").read_bytes())
    config = text_config(raw_config)
    src = Sources(gguf, engram)
    validate(src.kv, config)
    constants = engram_constants(src.kv, config, raw_config["text_config"]["engram_vocab_size"])
    config["engram"] = {key: constants[key] for key in ("multipliers", "primes", "offsets", "pad_id")}

    # Dense parameters: objects inside external records over the GGUF data regions.
    owners = {file.path: index for index, file in enumerate(src.files)}
    tensors, unsupported = [], []
    for name, tensor, shape, inputs, kind in parameters(src, config):
        info, owner = src.split.info(tensor), src.split.file(tensor)
        if math.prod(info.shape) != math.prod(shape):
            raise ValueError(f"{tensor}: {info.shape} does not match {shape}")
        if kind == "vector":
            if info.type_id not in FLOAT_TYPES:
                unsupported.append(f"{tensor} {TYPE_NAMES.get(info.type_id, info.type_id)} (expected F32/BF16)")
                continue
            fmt, layout = ("fp32" if info.type_id == 0 else "bf16"), "contiguous_le_v1"
        else:
            if (math.prod(info.shape[:-1]), info.shape[-1]) != shape:
                raise ValueError(f"{tensor}: stored rows {info.shape} do not match {shape}")
            if info.type_id in DENSE_TYPES:
                fmt, layout = GGUF_FORMATS_BY_TYPE[info.type_id].name, "gguf_blocks_v1"
            elif info.type_id in FLOAT_TYPES:
                fmt, layout = ("fp32" if info.type_id == 0 else "bf16"), "contiguous_le_v1"
            else:
                unsupported.append(f"{tensor} {TYPE_NAMES.get(info.type_id, info.type_id)}")
                continue
        tensors.append((name, owners[owner.path], info, list(shape), fmt, layout, inputs))

    # Routed expert banks and the Engram table: extents only.
    def bank(file: GGUFFile, info: TensorInfo, allowed: set[int], row_begin=0, row_end=None, shape=None):
        if info.type_id not in allowed:
            unsupported.append(f"{info.name} {TYPE_NAMES.get(info.type_id, info.type_id)}")
        extent = file.extent(info.name, row_begin, row_end)
        rows = (row_end if row_end is not None else math.prod(info.shape[:-1])) - row_begin
        return {"file": owners[file.path], "offset": extent.offset, "bytes": extent.nbytes,
                "ggml_type": info.type_id, "shape": shape or [rows, info.shape[-1]]}

    experts, layers = [], config["num_hidden_layers"]
    n_exp, hidden, width = config["n_routed_experts"], config["hidden_size"], config["moe_intermediate_size"]
    for layer in range(layers):
        record = {"layer": layer}
        for role in ("gate", "up", "down"):
            name = f"blk.{layer}.ffn_{role}_exps.weight"
            info = src.split.info(name)
            shape = [n_exp, hidden, width] if role == "down" else [n_exp, width, hidden]
            if list(info.shape) != shape:
                raise ValueError(f"{name}: expected {shape}, found {list(info.shape)}")
            record[role] = bank(src.split.file(name), info, EXPERT_TYPES, shape=shape)
        experts.append(record)
    table_file, table = src.table()
    if list(table.shape) != [constants["table_rows"], config["engram_head_dim"]]:
        raise ValueError(f"{table.name}: expected [{constants['table_rows']}, {config['engram_head_dim']}] rows")
    tables, row = [], 0
    for layer, rows in zip(config["engram_layer_ids"], config["engram_num_embeddings"]):
        tables.append({"layer": layer, **bank(table_file, table, ENGRAM_TYPES, row, row + rows)})
        row += rows
    if unsupported:
        raise ValueError("stored formats outside the native DeepSeek kernels:\n  " + "\n  ".join(unsupported))

    used = sorted({t[1] for t in tensors} | {r[role]["file"] for r in experts for role in ("gate", "up", "down")}
                  | {t["file"] for t in tables})
    file_records = []
    for index, file in enumerate(src.files):
        # A metadata-only first shard ends before its aligned data offset.
        header_bytes = min(file.data_offset, file.file_bytes)
        with file.path.open("rb") as stream:
            header = stream.read(header_bytes)
        file_records.append({"path": str(file.path), "bytes": file.file_bytes, "header_bytes": header_bytes,
                             "header_sha256": hashlib.sha256(header).hexdigest(),
                             "header_fnv1a64": fnv1a64(header)})
    storage = {"version": 1, "files": file_records, "experts": experts, "engram": tables}

    tokenizer = json.loads((hf_dir / "tokenizer.json").read_bytes())
    tokenizer_config = json.loads((hf_dir / "tokenizer_config.json").read_bytes())
    tokenizer_config["added_tokens_decoder"] = {
        str(token["id"]): {key: value for key, value in token.items() if key != "id"}
        for token in tokenizer.get("added_tokens", [])}
    resources = {
        "tokenizer.json": (hf_dir / "tokenizer.json").read_bytes(),
        "tokenizer_config.json": json_bytes(tokenizer_config),
        "chat_template.jinja": (hf_dir / "chat_template.jinja").read_bytes(),
        "engram_token_map": struct.pack(f"<{len(constants['token_map'])}i", *constants["token_map"]),
        "gguf_storage.json": json_bytes(storage),
    }
    report = {"architecture": "DeepseekV41ForCausalLM", "name": src.kv.get("general.name"),
              "dense_parameters": len(tensors),
              "dense_bytes": sum(t[2].nbytes for t in tensors),
              "expert_bytes": sum(r[role]["bytes"] for r in experts for role in ("gate", "up", "down")),
              "engram_bytes": sum(t["bytes"] for t in tables),
              "engram_format": TYPE_NAMES.get(table.type_id),
              "engram_file": str(table_file.path),
              "formats": sorted({TYPE_NAMES.get(t[2].type_id, str(t[2].type_id)) for t in tensors}
                                | {TYPE_NAMES.get(r[role]["ggml_type"]) for r in experts
                                   for role in ("gate", "up", "down")}),
              "files": [str(src.files[i].path) for i in used]}
    return config, src, tensors, resources, report


def write(output: Path, config: dict, src: Sources, tensors, resources: dict, report: dict) -> int:
    # Entry payload: resources only, 4096-aligned objects.
    objects, offset, payloads = [], 0, []
    for name, payload in resources.items():
        offset = align_up(offset, PAYLOAD_ALIGNMENT)
        objects.append({"kind": "resource", "id": f"resource/text/{name}", "encoding": "raw_bytes_v1",
                        "offset": offset, "bytes": len(payload)})
        payloads.append((offset, payload))
        offset += len(payload)
    entry_payload = align_up(offset, PAYLOAD_ALIGNMENT)
    if entry_payload > MAX_OUTPUT_BYTES:
        raise ValueError("metadata artifact exceeds its bounded size")
    # External records: only shards that host dense objects, in file order.
    hosting = sorted({t[1] for t in tensors})
    files = [{"path": None, "payload_bytes": entry_payload}]
    begin, logical = entry_payload, {}
    for index in hosting:
        file = src.files[index]
        size = file.file_bytes - file.data_offset
        files.append({"path": str(file.path), "payload_bytes": size,
                      "external": {"offset": file.data_offset, "file_bytes": file.file_bytes}})
        logical[index] = begin
        begin += size
    dense = sorted(tensors, key=lambda t: logical[t[1]] + t[2].offset)
    for name, index, info, shape, fmt, layout, _ in dense:
        objects.append({"kind": "tensor", "id": name, "shape": shape, "format": fmt, "layout": layout,
                        "offset": logical[index] + info.offset, "bytes": info.nbytes})
    components = {"text": {"config": config, "resources": {
        name: f"resource/text/{name}" for name in resources}}}
    bindings = {t[0]: {"object": t[0]} for t in tensors}
    uses = [{"parameter": t[0], "input": item, "activation_policy": "A16Only"} for t in tensors for item in t[6]]
    directory = {"components": components, "objects": objects, "bindings": bindings, "uses": uses,
                 "files": files, "metadata": {"name": str(report.get("name"))},
                 "provenance": {"converter": "deepseek_v41_gguf", "source": report}}
    parse_directory(directory, entry_name=output.name)
    encoded = encode_directory(directory)
    reserve = align_up(HEADER.size + len(encoded), PAYLOAD_ALIGNMENT) - HEADER.size
    encoded += b" " * (reserve - len(encoded))
    start = HEADER.size + reserve
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    temporary = output.with_name(f".{output.name}.tmp")
    with temporary.open("xb") as stream:
        stream.write(HEADER.pack(MAGIC, len(encoded), uuid.uuid4().bytes))
        stream.write(encoded)
        for position, payload in payloads:
            stream.seek(start + position)
            stream.write(payload)
        stream.truncate(start + entry_payload)
    temporary.replace(output)
    return start + entry_payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf-dir", type=Path, required=True,
                        help="release metadata: config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja")
    parser.add_argument("--gguf", type=Path, required=True, help="first shard of the split GGUF")
    parser.add_argument("--engram", type=Path, help="standalone Engram table replacing the split's own")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", action="store_true", help="validate and report without writing")
    arguments = parser.parse_args()
    if not arguments.plan and arguments.output is None:
        parser.error("--output is required unless --plan is selected")
    config, src, tensors, resources, report = prepare(arguments.hf_dir, arguments.gguf, arguments.engram)
    print(json.dumps(report, indent=2), flush=True)
    if not arguments.plan:
        size = write(arguments.output, config, src, tensors, resources, report)
        print(f"wrote {arguments.output} ({size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
