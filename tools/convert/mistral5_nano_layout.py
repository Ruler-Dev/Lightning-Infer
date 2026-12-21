"""Native Megatron sublayers to Mistral 5 text parameters, without reading weights."""
import math

from tools.convert.mistral5_gguf import parameters, parse_pattern


def text_config(params):
    p = params
    m, g, ix = p["moe"], p["gdp"], p["dsa"]
    wide = p["residual"]["wide_residual"]
    if not (p["layer_naming_convention"] == "megatron" and p["nope"] == "nope"
            and p["n_kv_heads"] == 1 and p["ffn_type"] == "squared_relu"
            and m["renorm_strategy"] == "NORMALIZED_SIGMOID" and m["router_bias_space"] == "score"
            and m["num_shared_experts"] == 1 and m["expert_latent_rms_norm"]
            and m["shortcut_moe_pos1"] and g["decay"]["activation"] == "softplus"
            and g["output_gate"] == "mamba2" and p["mtp"]["is_moe"]):
        raise ValueError("unsupported Nano text architecture")
    return {
        "architecture": "Mistral5ForCausalLM", "variant": "nano",
        "vocab_size": p["vocab_size"], "hidden_size": p["dim"],
        "context_length": p["max_position_embeddings"], "rms_norm_eps": p["norm_eps"],
        "blocks": parse_pattern(p["hybrid_layer_pattern"]),
        "wide_residual": {"count": wide["num_residuals"], "max_forget": wide["retention"]["max_forget"]},
        "gdp": {"qk_heads": g["n_qk_heads"], "qk_head_dim": g["qk_head_dim"],
                "v_heads": g["n_v_heads"], "v_head_dim": g["v_head_dim"],
                "conv_kernel": g["conv_kernel_size"], "householder": g["num_householder"],
                "decay_lower_bound": g["decay"]["lower_bound"]},
        "attention": {"heads": p["n_heads"], "key_length": p["head_dim"], "value_length": p["head_dim"]},
        "index": {"heads": ix["n_heads"], "head_dim": ix["head_dim"], "top_k": ix["topk"]},
        "moe": {"experts": m["num_experts"], "used": m["num_experts_per_tok"],
                "latent": m["expert_latent_dim"], "width": m["expert_hidden_dim"],
                "weight_scale": m["routed_scale"], "router_bias_space": m["router_bias_space"],
                "clamp_scale": p["squared_relu_tanh_clamp_scale"]},
        "dense_ffn_width": p["hidden_dim"], "mtp_layers": p["mtp"]["n_layers"],
        "mtp_shortcut": p["mtp"]["shortcut_moe"],
        "tokenizer": {"special_count": 1000, "bos_token_id": 1, "eos_token_id": 2},
    }


_GLOBAL = {
    "token_embedding": "tok_embeddings.weight", "output_head": "output.weight",
    "final_norm": "norm.weight", "final_read": "wide_residual_readout.read_logit",
    "mtp/projection": "mtp_linear.weight", "mtp/head_norm": "mtp_norm.weight",
    "mtp/embedding_norm": "mtp_norm_e.weight", "mtp/hidden_norm": "mtp_norm_h.weight",
}

_LAYER = {
    "mixer_norm": "attention_norm.weight", "ffn_norm": "ffn_norm.weight",
    "dense/up": "ffn.ffn.w1.weight", "dense/down": "ffn.ffn.w2.weight",
    "moe/shortcut_norm": "shortcut_moe_pre_norm.weight",
    "moe/shortcut_read": "shortcut_moe_reader.read_logit",
    "moe/router": "gate.weight", "moe/router_bias": "router_biases",
    "moe/latent_down": "routed_expert_down_proj.weight", "moe/latent_up": "routed_expert_up_proj.weight",
    "moe/latent_norm": "routed_expert_norm.weight",
    "moe/shared_up": "shared_experts.w1.weight", "moe/shared_down": "shared_experts.w2.weight",
    "gdp/beta": "attention.w_beta.weight", "gdp/decay": "attention.w_decay.weight",
    "gdp/gate": "attention.wo_gate.weight", "gdp/output_norm": "attention.o_norm.weight",
    "gdp/a_log": "attention.decay.A_log", "gdp/dt_bias": "attention.decay.dt_bias",
    "gdp/query_conv": "attention.q_conv1d.weight", "gdp/key_conv": "attention.k_conv1d.weight",
    "gdp/value_conv": "attention.v_conv1d.weight",
    "attention/index/query": "attention.indexer.wq_b.weight",
    "attention/index/key": "attention.indexer.wk.weight",
    "attention/index/weights": "attention.indexer.weights_proj.weight",
    "attention/index/query_norm": "attention.indexer.q_input_norm.weight",
    "attention/index/query_norm_bias": "attention.indexer.q_input_norm.bias",
    "attention/index/key_norm": "attention.indexer.k_norm.weight",
    "attention/index/key_norm_bias": "attention.indexer.k_norm.bias",
}
for mixer in ("gdp", "attention"):
    for role, proj in zip(("query", "key", "value", "output"), "qkvo"):
        _LAYER[f"{mixer}/{role}"] = f"attention.w{proj}.weight"
for site, native in (("attn", "attention"), ("ffn", "ffn")):
    _LAYER[site + "_read"] = native + "_connection.reader.read_logit"
    _LAYER[site + "_write"] = native + "_connection.writer.write_logit"
    _LAYER[site + "_retain"] = native + "_connection.writer.discount.retention_logit"


def dense_bindings(config):
    """Yield runtime name, source key and logical shape, including MTP."""
    positions = []
    position = 0
    for block in config["blocks"]:
        positions.append(position)
        position += 1 + (block["ffn"] == "moe")
    for name, _, shape, _ in parameters(config):
        tail = name.removeprefix("text/")
        if tail in _GLOBAL:
            key = _GLOBAL[tail]
        elif tail.startswith("mtp/"):
            key = "mtp_layers.0." + _LAYER[tail[4:]]
        else:
            _, index, role = tail.split("/", 2)
            key = f"layers.{positions[int(index)]}." + _LAYER[role]
        yield name, key, shape
    if config["mtp_shortcut"]:
        yield "text/mtp/moe/shortcut_norm", "mtp_layers.0.shortcut_moe_pre_norm.weight", (config["hidden_size"],)


def vision_shapes(params):
    v = params["vision_encoder"]
    d, inner, patch = v["hidden_size"], v["intermediate_size"], v["patch_size"]
    hidden = params["dim"]
    yield "patch_merger.merging_layer.weight", (d, d * v["spatial_merge_size"] ** 2)
    yield "pre_mm_projector_norm.weight", (d,)
    yield "vision_encoder.ln_pre.weight", (d,)
    yield "vision_encoder.patch_conv.weight", (d, v["num_channels"], patch, patch)
    yield "vision_language_adapter.w_in.weight", (hidden, d)
    yield "vision_language_adapter.w_out.weight", (hidden, hidden)
    for layer in range(v["num_hidden_layers"]):
        prefix = f"vision_encoder.transformer.layers.{layer}."
        for role in "qkvo":
            yield prefix + f"attention.w{role}.weight", (d, d)
        for role in ("attention_norm", "ffn_norm"):
            yield prefix + role + ".weight", (d,)
        for i in (1, 2, 3):
            yield prefix + f"feed_forward.w{i}.weight", (d, inner) if i == 2 else (inner, d)


def check_layout(source, params, *, index_only):
    """Match native names and, if available, the weight and scale headers."""
    config = text_config(params)
    keys = set(source.weight_map)
    vision = dict(vision_shapes(params))
    for key, shape in vision.items():
        if key not in keys:
            raise ValueError(f"missing vision tensor {key}")
        if not index_only:
            info = source.describe(key)
            if info.shape != shape or info.dtype != "BF16" or info.bytes != 2 * math.prod(shape):
                raise ValueError(f"{key}: expected {shape} BF16, got {info}")
    core = {key for key in keys - vision.keys() if ".experts." not in key}
    bound = set()
    scale_count = 0
    for name, key, shape in dense_bindings(config):
        if key not in core or key in bound:
            raise ValueError(f"{name}: missing or duplicate source {key}")
        bound.add(key)
        if not index_only:
            info = source.describe(key)
            dtype = "F32" if key.endswith(".router_biases") else "BF16"
            if info.shape != shape or info.dtype != dtype or info.bytes != math.prod(shape) * (4 if dtype == "F32" else 2):
                raise ValueError(f"{name}: expected {shape} {dtype}, got {info}")
        scaled = (name.startswith("text/mtp/projection") or name.endswith(("/moe/shared_up", "/moe/shared_down",
                  "/dense/up", "/dense/down", "/attention/query", "/attention/key", "/attention/value",
                  "/attention/output", "/attention/index/query")))
        if scaled:
            scale_key = key.removesuffix("weight") + "qscale_weight"
            if scale_key not in core:
                raise ValueError(f"{name}: missing {scale_key}")
            bound.add(scale_key)
            scale_count += 1
            if not index_only:
                info = source.describe(scale_key)
                dims = (shape[0], shape[1] // 32)
                if info.shape != dims or info.dtype != "F32" or info.bytes != 4 * math.prod(dims):
                    raise ValueError(f"{name}: invalid scale tensor {info}")
    if core - bound:
        raise ValueError(f"unmapped text tensor {min(core - bound)}")
    return dict(blocks=len(config["blocks"]), attention_blocks=sum(b["mixer"] == "attention" for b in config["blocks"]),
                dense_tensors=len(bound) - scale_count, scale_tensors=scale_count, vision_tensors=len(vision))
