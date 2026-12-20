"""DeepSeek-V4.1 configuration and source validation before native conversion.

Adapted from iamwavecut/ninfer-all tools/convert/deepseek_v41.py at
7c80f1553e41c207eff762073f74822accdc832b (Apache-2.0; see LICENSE).
Modified for Lightning-Infer: bounded external GGUF sources, standard-library
metadata validation and strict integer compression ratios. No weights are copied
or requantized, and this module does not yet expose a runnable conversion recipe.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .sources.gguf_file import FileExtent, GGUFFile, GGUFShards, TensorInfo

ARCHITECTURES = ("DeepseekV41ForCausalLM",)
SQRT_SOFTPLUS_GATING = 4


def _positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name}: expected a positive integer")
    return value


def text_config(source: dict) -> dict:
    """DeepSeek-V4.1-Flash's text config, normalised for src/models/deepseek_v41."""

    if source.get("architectures") != list(ARCHITECTURES):
        raise ValueError(f"unsupported DeepSeek architecture {source.get('architectures')!r}")
    text = source.get("text_config")
    if not isinstance(text, dict) or text.get("model_type") != "deepseek_v41_text":
        raise ValueError("expected DeepSeek-V4.1's text_config")
    if text.get("hidden_act") != "silu" or text.get("attention_bias"):
        raise ValueError("DeepSeek-V4.1 uses SwiGLU and no attention biases")
    if (text.get("scoring_func") != "sqrtsoftplus" or text.get("topk_method") != "noaux_tc"
            or text.get("norm_topk_prob") is not True or text.get("n_shared_experts") != 1):
        raise ValueError("DeepSeek-V4.1 routes by sqrt-softplus scores with a selection bias, "
                         "renormalised, beside one shared expert")
    if text.get("tie_word_embeddings") is not False:
        raise ValueError("DeepSeek-V4.1's output head is untied from its token table")
    rope = text.get("rope_scaling") or {}
    if rope.get("rope_type") != "yarn":
        raise ValueError("DeepSeek-V4.1's compressed blocks rotate with YaRN")
    out = {"architectures": list(ARCHITECTURES), "model_type": "deepseek_v41"}
    for key in ("hidden_size", "vocab_size", "num_hidden_layers", "max_position_embeddings",
                "num_attention_heads", "head_dim", "qk_rope_head_dim", "q_lora_rank",
                "o_lora_rank", "o_groups", "sliding_window", "moe_intermediate_size",
                "n_routed_experts", "num_experts_per_tok", "index_n_heads", "index_head_dim",
                "index_topk", "candidate_topk_blocks", "candidate_block_size", "hc_mult",
                "hc_sinkhorn_iters", "engram_max_ngram_size", "engram_n_heads",
                "engram_head_dim"):
        out[key] = _positive_integer(text.get(key), key)
    if text.get("num_key_value_heads") != 1:
        raise ValueError("DeepSeek-V4.1's attention shares one key/value latent")
    layers = out["num_hidden_layers"]
    ratios = text.get("compress_ratios")
    if not isinstance(ratios, list) or len(ratios) < layers:
        raise ValueError("compress_ratios must name every block")
    # Entries past the backbone's blocks belong to the DSpark drafter, which is not converted.
    if any(type(ratio) is not int for ratio in ratios[:layers]):
        raise ValueError("compress_ratios must be integers")
    out["compress_ratios"] = list(ratios[:layers])
    if any(ratio not in (0, 1, 2) for ratio in out["compress_ratios"]):
        raise ValueError("compression ratios other than 0, 1 and 2 are not implemented")
    for key in ("kv_source_layer_ids", "index_source_layer_ids", "engram_layer_ids",
                "engram_num_embeddings"):
        value = text.get(key)
        if not isinstance(value, list) or any(type(item) is not int or item < 0 for item in value):
            raise ValueError(f"{key} must be a list of non-negative integers")
        out[key] = list(value)
    out["candidate_source_layer_id"] = int(text.get("candidate_source_layer_id", -1))
    out["engram_pad_token_id"] = int(text["engram_pad_token_id"])
    out["engram_compressed_vocab_size"] = _positive_integer(text.get("engram_compressed_vocab_size"),
                                               "engram_compressed_vocab_size")
    for key in ("rms_norm_eps", "hc_eps", "swiglu_limit", "routed_scaling_factor",
                "rope_theta", "compress_rope_theta"):
        out[key] = float(text[key])
    out["rope_scaling"] = {"factor": float(rope["factor"]),
                           "beta_fast": float(rope["beta_fast"]),
                           "beta_slow": float(rope["beta_slow"]),
                           "original_max_position_embeddings":
                               _positive_integer(rope["original_max_position_embeddings"],
                                    "original_max_position_embeddings")}
    out["tie_word_embeddings"] = False
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if key in source:
            out[key] = source[key]
    return out


def validate(gguf: GGUFShards, config: dict) -> None:
    """The GGUF's architecture metadata against the release's config.json."""

    kv = gguf.kv
    if kv.get("general.architecture") != "deepseek41":
        raise ValueError(f"{gguf.files[0].path}: expected a DeepSeek-V4.1 (deepseek41) GGUF")
    prefix = "deepseek41."
    layers = config["num_hidden_layers"]
    expected = {
        "block_count": layers,
        "embedding_length": config["hidden_size"],
        "attention.head_count": config["num_attention_heads"],
        "attention.head_count_kv": 1,
        "attention.key_length": config["head_dim"],
        "attention.value_length": config["head_dim"],
        "rope.dimension_count": config["qk_rope_head_dim"],
        "attention.q_lora_rank": config["q_lora_rank"],
        "attention.output_group_count": config["o_groups"],
        "attention.output_lora_rank": config["o_lora_rank"],
        "attention.sliding_window": config["sliding_window"],
        "expert_count": config["n_routed_experts"],
        "expert_used_count": config["num_experts_per_tok"],
        "expert_feed_forward_length": config["moe_intermediate_size"],
        "expert_shared_count": 1,
        "expert_gating_func": SQRT_SOFTPLUS_GATING,
        "expert_weights_norm": True,
        "attention.indexer.head_count": config["index_n_heads"],
        "attention.indexer.key_length": config["index_head_dim"],
        "attention.indexer.top_k": config["index_topk"],
        "attention.candidate_block_size": config["candidate_block_size"],
        "attention.candidate_topk_blocks": config["candidate_topk_blocks"],
        "attention.candidate_source_layer_id": config["candidate_source_layer_id"],
        "hyper_connection.count": config["hc_mult"],
        "hyper_connection.sinkhorn_iterations": config["hc_sinkhorn_iters"],
        "engram_head_dim": config["engram_head_dim"],
        "engram_n_heads": config["engram_n_heads"],
        "engram_max_ngram_size": config["engram_max_ngram_size"],
        "engram_pad_token_id": config["engram_pad_token_id"],
        "rope.scaling.original_context_length":
            config["rope_scaling"]["original_max_position_embeddings"],
    }
    for key, value in expected.items():
        if kv.get(prefix + key) != value:
            raise ValueError(f"{gguf.files[0].path}: {prefix + key} is {kv.get(prefix + key)!r}, the config's "
                             f"{value!r}")
    lists = {
        "attention.compress_ratios": config["compress_ratios"],
        "kv_source_layer_ids": config["kv_source_layer_ids"],
        "index_source_layer_ids": config["index_source_layer_ids"],
        "engram.layer_ids": config["engram_layer_ids"],
        "engram.num_embeddings": config["engram_num_embeddings"],
    }
    for key, value in lists.items():
        stored = list(kv.get(prefix + key, []))
        if stored[:len(value)] != value:
            raise ValueError(f"{gguf.files[0].path}: {prefix + key} differs from the config")
    reals = {
        "expert_weights_scale": config["routed_scaling_factor"],
        "rope.freq_base": config["rope_theta"],
        "attention.compress_rope_freq_base": config["compress_rope_theta"],
        "rope.scaling.factor": config["rope_scaling"]["factor"],
        "rope.scaling.yarn_beta_fast": config["rope_scaling"]["beta_fast"],
        "rope.scaling.yarn_beta_slow": config["rope_scaling"]["beta_slow"],
        "attention.layer_norm_rms_epsilon": config["rms_norm_eps"],
        "hyper_connection.epsilon": config["hc_eps"],
    }
    for key, value in reals.items():
        stored = float(kv.get(prefix + key, math.nan))
        if not math.isfinite(stored) or abs(stored - value) > 1e-6 * abs(value):
            raise ValueError(f"{gguf.files[0].path}: {prefix + key} differs from the config's {value!r}")
    if kv.get(prefix + "expert_scoring_func") != "sqrtsoftplus":
        raise ValueError(f"{gguf.files[0].path}: expected sqrt-softplus expert scores")
    for key in ("swiglu_clamp_exp", "swiglu_clamp_shexp"):
        if any(float(item) != config["swiglu_limit"] for item in kv.get(prefix + key, [])[:layers]):
            raise ValueError(f"{gguf.files[0].path}: {key} differs from swiglu_limit")


def engram_constants(gguf: GGUFShards, config: dict) -> dict:
    """Validate the release's integer hash tensors without reading any table rows."""

    layers = len(config["engram_layer_ids"])
    ngram_size = config["engram_max_ngram_size"]
    columns = (ngram_size - 1) * config["engram_n_heads"]
    shapes = {"engram_token_map.weight": (config["vocab_size"],),
              "engram_multipliers.weight": (layers, ngram_size),
              "engram_primes.weight": (layers, columns),
              "engram_offsets.weight": (layers, columns)}
    values = {}
    for name, shape in shapes.items():
        info = gguf.info(name)
        expected_type = 26 if name == "engram_token_map.weight" else 27
        if info.shape != shape or info.type_id != expected_type:
            raise ValueError(f"{name}: expected type {expected_type}, shape {shape}")
        values[name] = gguf.integers(name)
    token_map = values["engram_token_map.weight"]
    multipliers = values["engram_multipliers.weight"]
    primes = values["engram_primes.weight"]
    offsets = values["engram_offsets.weight"]
    if (min(token_map) < 0 or max(token_map) >= config["engram_compressed_vocab_size"]
            or min(multipliers) <= 0 or min(primes) <= 0 or min(offsets) < 0):
        raise ValueError("the Engram hash tensors hold out-of-range values")
    if max(multipliers) > (2**63 - 1) // config["engram_compressed_vocab_size"]:
        raise ValueError("an Engram multiplier would overflow the hash")
    table_rows = config["engram_num_embeddings"]
    if len(table_rows) != layers:
        raise ValueError("one Engram table size is required per Engram layer")
    for layer, rows in enumerate(table_rows):
        begin = layer * columns
        if any(offset + prime > rows for offset, prime in
               zip(offsets[begin:begin + columns], primes[begin:begin + columns])):
            raise ValueError("an Engram hash column addresses rows past its table")
    pad_token = config["engram_pad_token_id"]
    if not 0 <= pad_token < len(token_map):
        raise ValueError("engram_pad_token_id is outside the vocabulary")
    return {"token_map": list(token_map),
            "multipliers": [list(multipliers[begin:begin + ngram_size])
                            for begin in range(0, len(multipliers), ngram_size)],
            "primes": [list(primes[begin:begin + columns])
                       for begin in range(0, len(primes), columns)],
            "offsets": [list(offsets[begin:begin + columns])
                        for begin in range(0, len(offsets), columns)],
            "pad_id": token_map[pad_token]}


@dataclass(frozen=True, slots=True)
class StoredRows:
    info: TensorInfo
    extent: FileExtent


@dataclass(frozen=True, slots=True)
class ExpertRecord:
    gate: StoredRows
    up: StoredRows
    down: StoredRows

    @property
    def nbytes(self) -> int:
        return self.gate.extent.nbytes + self.up.extent.nbytes + self.down.extent.nbytes


class GGUFExperts:
    """Exact per-expert extents; each role retains its own stored block format."""

    def __init__(self, source: GGUFShards, config: dict) -> None:
        self.source = source
        self.layers = config["num_hidden_layers"]
        self.experts = config["n_routed_experts"]
        self.hidden = config["hidden_size"]
        self.width = config["moe_intermediate_size"]
        self.banks = {}
        for layer in range(self.layers):
            for role in ("gate", "up", "down"):
                name = f"blk.{layer}.ffn_{role}_exps.weight"
                info = source.info(name)
                shape = ((self.experts, self.hidden, self.width) if role == "down"
                         else (self.experts, self.width, self.hidden))
                if info.shape != shape or info.format.elements == 1:
                    raise ValueError(f"{name}: expected a stored block bank of shape {shape}")
                self.banks[layer, role] = name

    def record(self, layer: int, expert: int) -> ExpertRecord:
        if not 0 <= layer < self.layers or not 0 <= expert < self.experts:
            raise ValueError("expert address is outside the model")
        selected = {}
        for role in ("gate", "up", "down"):
            name = self.banks[layer, role]
            rows = self.hidden if role == "down" else self.width
            selected[role] = StoredRows(self.source.info(name),
                                        self.source.extent(name, expert * rows, (expert + 1) * rows))
        return ExpertRecord(**selected)


class GGUFEngram:
    """Address IQ4_NL rows in the original table file, without a 103-GiB copy."""

    def __init__(self, source: GGUFFile, config: dict) -> None:
        self.source = source
        self.tables = {}
        layer_ids = config["engram_layer_ids"]
        row_counts = config["engram_num_embeddings"]
        if len(layer_ids) != len(row_counts):
            raise ValueError("one Engram table size is required per Engram layer")
        for layer, rows in zip(layer_ids, row_counts):
            name = f"blk.{layer}.engram_embd.weight"
            info = source.info(name)
            if info.type_id != 20 or info.shape != (rows, config["engram_head_dim"]):
                raise ValueError(f"{name}: expected IQ4_NL table with {rows} rows")
            self.tables[layer] = name

    def row(self, layer: int, row: int) -> FileExtent:
        name = self.tables[layer]
        return self.source.extent(name, row, row + 1)

