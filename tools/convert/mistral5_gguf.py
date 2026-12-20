"""Mistral 5 metadata-only artifact over an unchanged DwarfStar-layout GGUF.

Targets the `mistral5` GGUF layout written by DwarfStar's `gguf-tools/mistral5_convert.py`
(for example `antirez/mistral-5-flash-gguf`). Every tensor keeps its stored format and is read
in place: dense parameters are directory objects inside one external file record over the
GGUF data region, routed expert stacks are byte extents in `gguf_storage.json`. The entry file
holds the directory, the model config derived from the GGUF keys and the Tekken vocabulary
(a few MiB). No weight byte is copied, widened or requantized.

The BF16 vision encoder that release files append as a second GGUF directory at the next
64 KiB boundary is located and recorded (`vision` in the storage record) but not bound here.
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
from .sources.gguf_file import GGUFFile, TensorInfo

ARCH = "mistral5."
MAX_OUTPUT_BYTES = 256 * 1024 * 1024  # metadata artifact only
DENSE_TYPES = {8}            # Q8_0 projections, token embedding, output head
EXPERT_TYPES = {0, 10, 16, 39}  # F32 (synthetic test models), Q2_K, IQ2_XXS, MXFP4 expert stacks
FLOAT_TYPES = {0, 30}        # F32, BF16
TYPE_NAMES = {0: "F32", 1: "F16", 8: "Q8_0", 10: "Q2_K", 16: "IQ2_XXS", 30: "BF16", 39: "MXFP4"}
VISION_ALIGNMENT = 64 * 1024


def fnv1a64(payload: bytes) -> str:
    value = 14695981039346656037
    for byte in payload:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def parse_pattern(pattern: str) -> list[dict]:
    """DwarfStar config_validate_mistral5_model: the string lists sub-layers, not blocks.

    `M` (recurrent gated-delta mixer) or `*` (attention) opens a block; an `E` directly after
    it is that block's MoE. `-` is a block with only a dense FFN.
    """
    blocks, position = [], 0
    while position < len(pattern):
        char = pattern[position]
        if char in "M*":
            block = {"mixer": "gdp" if char == "M" else "attention", "ffn": None}
            if position + 1 < len(pattern) and pattern[position + 1] == "E":
                block["ffn"] = "moe"
                position += 1
        elif char == "-":
            block = {"mixer": None, "ffn": "dense"}
        else:
            raise ValueError(f"hybrid_layer_pattern: unexpected {char!r} at {position}")
        blocks.append(block)
        position += 1
    return blocks


def text_config(kv: dict) -> dict:
    def key(name: str, kind=int):
        value = kv.get(ARCH + name)
        if type(value) is not kind and not (kind is float and type(value) is int):
            raise ValueError(f"{ARCH + name} is missing or is not {kind.__name__}")
        return value

    if kv.get("general.architecture") != "mistral5":
        raise ValueError("expected a DwarfStar mistral5 GGUF")
    blocks = parse_pattern(key("hybrid_layer_pattern", str))
    if len(blocks) != key("block_count"):
        raise ValueError("hybrid_layer_pattern does not describe block_count blocks")
    if key("attention.head_count_kv") != 1:
        raise ValueError("only one KV head is supported")
    if key("expert_shared_count") != 1:
        raise ValueError("only one shared expert is supported")
    if key("router_bias_space", str) != "logit":
        raise ValueError("only the logit router bias space is supported")
    if key("nextn_predict_layers") not in (0, 1):
        raise ValueError("at most one MTP layer is supported")
    tokens = kv.get("tokenizer.ggml.tokens")
    if (kv.get("tokenizer.ggml.model") != "gpt2" or kv.get("tokenizer.ggml.pre") != "tekken"
            or not isinstance(tokens, list) or kv.get("tokenizer.ggml.merges") != []):
        raise ValueError("expected a Tekken vocabulary (gpt2 model, tekken pre, empty merges)")
    return {
        "architecture": "Mistral5ForCausalLM",
        "variant": kv.get(ARCH + "variant"),
        "vocab_size": len(tokens),
        "hidden_size": key("embedding_length"),
        "context_length": key("context_length"),
        "rms_norm_eps": key("attention.layer_norm_rms_epsilon", float),
        "blocks": blocks,
        "wide_residual": {"count": key("wide_residual.count"),
                          "max_forget": key("wide_residual.max_forget", float)},
        "gdp": {"qk_heads": key("gdp.qk_head_count"), "qk_head_dim": key("gdp.qk_head_dim"),
                "v_heads": key("gdp.v_head_count"), "v_head_dim": key("gdp.v_head_dim"),
                "conv_kernel": key("gdp.conv_kernel"), "householder": key("gdp.num_householder"),
                "decay_lower_bound": key("gdp.decay_lower_bound", float)},
        "attention": {"heads": key("attention.head_count"), "key_length": key("attention.key_length"),
                      "value_length": key("attention.value_length")},
        "index": {"heads": key("dsa.head_count"), "head_dim": key("dsa.head_dim"),
                  "top_k": key("dsa.top_k")},
        "moe": {"experts": key("expert_count"), "used": key("expert_used_count"),
                "latent": key("expert_latent_dim"), "width": key("expert_feed_forward_length"),
                "weight_scale": key("expert_weight_scale", float),
                "clamp_scale": key("squared_relu_tanh_clamp_scale", float)},
        "dense_ffn_width": key("feed_forward_length"),
        "mtp_layers": key("nextn_predict_layers"),
        "tokenizer": {"special_count": kv.get("tokenizer.ggml.tekken_special_count"),
                      "bos_token_id": kv.get("tokenizer.ggml.bos_token_id"),
                      "eos_token_id": kv.get("tokenizer.ggml.eos_token_id")},
    }


def attention_parameters(p: str, s: str, c: dict) -> list:
    """Softmax attention with its sparse index; shared by the blocks and the MTP layer."""
    hidden = c["hidden_size"]
    a, ix = c["attention"], c["index"]
    q_width = a["heads"] * a["key_length"]
    return [
        (p + "query", s + "attn_q.weight", (q_width, hidden), "matrix"),
        (p + "key", s + "attn_k.weight", (a["key_length"], hidden), "matrix"),
        (p + "value", s + "attn_v.weight", (a["value_length"], hidden), "matrix"),
        (p + "output", s + "attn_output.weight", (hidden, a["heads"] * a["value_length"]), "matrix"),
        (p + "index/query", s + "idx_wq_b.weight", (ix["heads"] * ix["head_dim"], hidden), "matrix"),
        (p + "index/key", s + "idx_wk.weight", (ix["head_dim"], hidden), "matrix"),
        (p + "index/weights", s + "idx_weights.weight", (ix["heads"], hidden), "matrix"),
        (p + "index/query_norm", s + "idx_q_norm.weight", (hidden,), "vector"),
        (p + "index/query_norm_bias", s + "idx_q_norm.bias", (hidden,), "vector"),
        (p + "index/key_norm", s + "idx_k_norm.weight", (ix["head_dim"],), "vector"),
        (p + "index/key_norm_bias", s + "idx_k_norm.bias", (ix["head_dim"],), "vector"),
    ]


def moe_parameters(p: str, s: str, c: dict) -> list:
    hidden, m = c["hidden_size"], c["moe"]
    return [
        (p + "router", s + "ffn_gate_inp.weight", (m["experts"], hidden), "vector"),
        (p + "router_bias", s + "ffn_exp_probs_b", (m["experts"],), "vector"),
        (p + "latent_down", s + "moe_down_proj.weight", (m["latent"], hidden), "matrix"),
        (p + "latent_norm", s + "moe_up_norm.weight", (m["latent"],), "vector"),
        (p + "latent_up", s + "moe_up_proj.weight", (hidden, m["latent"]), "matrix"),
        (p + "shared_up", s + "ffn_up_shexp.weight", (m["width"], hidden), "matrix"),
        (p + "shared_down", s + "ffn_down_shexp.weight", (hidden, m["width"]), "matrix"),
    ]


def parameters(c: dict) -> list[tuple[str, str, tuple[int, ...], str]]:
    """(parameter, tensor, shape, kind): 'matrix' rows are [out, in]; 'vector' is native float."""
    hidden, vocab, streams = c["hidden_size"], c["vocab_size"], c["wide_residual"]["count"]
    g = c["gdp"]
    qk, v = g["qk_heads"] * g["qk_head_dim"], g["v_heads"] * g["v_head_dim"]
    steps = g["householder"]
    out = [("text/token_embedding", "token_embd.weight", (vocab, hidden), "matrix"),
           ("text/output_head", "output.weight", (vocab, hidden), "matrix"),
           ("text/final_norm", "output_norm.weight", (hidden,), "vector"),
           ("text/final_read", "output_wide_read.weight", (streams,), "vector")]

    def residual(p: str, s: str, site: str) -> None:
        for role in ("read", "write", "retain"):
            out.append((p + f"{site}_{role}", s + f"{site}_{role}.weight", (streams,), "vector"))

    for index, block in enumerate(c["blocks"]):
        p, s = f"text/blocks/{index}/", f"blk.{index}."
        if block["mixer"] is not None:
            out.append((p + "mixer_norm", s + "attn_norm.weight", (hidden,), "vector"))
            residual(p, s, "attn")
        if block["mixer"] == "gdp":
            m = p + "gdp/"
            out += [(m + "query", s + "gdp_q.weight", (qk, hidden), "matrix"),
                    (m + "key", s + "gdp_k.weight", (steps * qk, hidden), "matrix"),
                    (m + "value", s + "gdp_v.weight", (steps * v, hidden), "matrix"),
                    (m + "beta", s + "gdp_beta.weight", (steps * g["qk_heads"], hidden), "matrix"),
                    (m + "decay", s + "gdp_decay.weight", (g["qk_heads"], hidden), "matrix"),
                    (m + "gate", s + "gdp_gate.weight", (v, hidden), "matrix"),
                    (m + "output", s + "gdp_out.weight", (hidden, v), "matrix"),
                    (m + "query_conv", s + "gdp_q_conv.weight", (qk, g["conv_kernel"]), "vector"),
                    (m + "key_conv", s + "gdp_k_conv.weight", (steps * qk, g["conv_kernel"]), "vector"),
                    (m + "value_conv", s + "gdp_v_conv.weight", (steps * v, g["conv_kernel"]), "vector"),
                    (m + "a_log", s + "gdp_a_log.weight", (g["qk_heads"],), "vector"),
                    (m + "dt_bias", s + "gdp_dt_bias.weight", (g["qk_heads"],), "vector"),
                    (m + "output_norm", s + "gdp_o_norm.weight", (v,), "vector")]
        elif block["mixer"] == "attention":
            out += attention_parameters(p + "attention/", s, c)
        if block["ffn"] is not None:
            out.append((p + "ffn_norm", s + "ffn_norm.weight", (hidden,), "vector"))
            residual(p, s, "ffn")
        if block["ffn"] == "dense":
            out += [(p + "dense/up", s + "ffn_up.weight", (c["dense_ffn_width"], hidden), "matrix"),
                    (p + "dense/down", s + "ffn_down.weight", (hidden, c["dense_ffn_width"]), "matrix")]
        elif block["ffn"] == "moe":
            out += [(p + "moe/shortcut_norm", s + "moe_sc_norm.weight", (hidden,), "vector"),
                    (p + "moe/shortcut_read", s + "moe_sc_read.weight", (streams,), "vector")]
            out += moe_parameters(p + "moe/", s, c)
    if c["mtp_layers"]:
        p, s = "text/mtp/", "mtp."
        out += [(p + "projection", s + "eh_proj.weight", (hidden, 2 * hidden), "matrix"),
                (p + "embedding_norm", s + "enorm.weight", (hidden,), "vector"),
                (p + "hidden_norm", s + "hnorm.weight", (hidden,), "vector"),
                (p + "head_norm", s + "shared_head_norm.weight", (hidden,), "vector"),
                (p + "mixer_norm", s + "attn_norm.weight", (hidden,), "vector"),
                (p + "ffn_norm", s + "ffn_norm.weight", (hidden,), "vector")]
        out += attention_parameters(p + "attention/", s, c)
        out += moe_parameters(p + "moe/", s, c)
    return out


def find_vision(file: GGUFFile) -> dict | None:
    """The appended vision GGUF: next 64 KiB boundary after the last language tensor."""
    end = file.data_offset + max(info.offset + info.nbytes for info in file.tensors.values())
    offset = align_up(end, VISION_ALIGNMENT)
    if offset + 4 > file.file_bytes:
        return None
    with file.path.open("rb") as stream:
        stream.seek(offset)
        if stream.read(4) != b"GGUF":
            return None
    return {"offset": offset, "bytes": file.file_bytes - offset}


def prepare(gguf: Path):
    file = GGUFFile(gguf)
    config = text_config(file.kv)
    named = parameters(config)
    wanted = {tensor for _, tensor, _, _ in named}
    moe_blocks = [i for i, block in enumerate(config["blocks"]) if block["ffn"] == "moe"]
    stacks = {f"blk.{i}.ffn_{role}_exps.weight" for i in moe_blocks for role in ("up", "down")}
    if config["mtp_layers"]:
        stacks |= {"mtp.ffn_up_exps.weight", "mtp.ffn_down_exps.weight"}
    unknown = sorted(set(file.tensors) - wanted - stacks)
    missing = sorted((wanted | stacks) - set(file.tensors))
    if unknown or missing:
        raise ValueError(f"tensor table differs from the config: unbound {unknown[:8]}, missing {missing[:8]}")

    tensors, unsupported = [], []
    for name, tensor, shape, kind in named:
        info = file.info(tensor)
        if kind == "vector":
            if math.prod(info.shape) != math.prod(shape):
                raise ValueError(f"{tensor}: {info.shape} does not match {shape}")
            if info.type_id not in FLOAT_TYPES:
                unsupported.append(f"{tensor} {TYPE_NAMES.get(info.type_id, info.type_id)} (expected F32/BF16)")
                continue
            fmt, layout = ("fp32" if info.type_id == 0 else "bf16"), "contiguous_le_v1"
        else:
            if tuple(info.shape) != shape:
                raise ValueError(f"{tensor}: stored rows {info.shape} do not match {shape}")
            if info.type_id in DENSE_TYPES:
                fmt, layout = GGUF_FORMATS_BY_TYPE[info.type_id].name, "gguf_blocks_v1"
            elif info.type_id in FLOAT_TYPES:
                fmt, layout = ("fp32" if info.type_id == 0 else "bf16"), "contiguous_le_v1"
            else:
                unsupported.append(f"{tensor} {TYPE_NAMES.get(info.type_id, info.type_id)}")
                continue
        tensors.append((name, info, list(shape), fmt, layout))

    m = config["moe"]

    def bank(name: str, shape: list[int]) -> dict:
        info: TensorInfo = file.info(name)
        if list(info.shape) != shape:
            raise ValueError(f"{name}: expected {shape}, found {list(info.shape)}")
        if info.type_id not in EXPERT_TYPES:
            unsupported.append(f"{name} {TYPE_NAMES.get(info.type_id, info.type_id)}")
        extent = file.extent(name)
        if extent.nbytes % shape[0]:
            raise ValueError(f"{name}: the stack is not a whole number of equal experts")
        return {"file": 0, "offset": extent.offset, "bytes": extent.nbytes,
                "expert_bytes": extent.nbytes // shape[0], "ggml_type": info.type_id, "shape": shape}

    def pair(prefix: str) -> dict:
        return {"up": bank(prefix + "ffn_up_exps.weight", [m["experts"], m["width"], m["latent"]]),
                "down": bank(prefix + "ffn_down_exps.weight", [m["experts"], m["latent"], m["width"]])}

    experts = [{"block": index, **pair(f"blk.{index}.")} for index in moe_blocks]
    mtp = pair("mtp.") if config["mtp_layers"] else None
    if unsupported:
        raise ValueError("stored formats outside the native Mistral 5 kernels:\n  " + "\n  ".join(unsupported))

    header_bytes = min(file.data_offset, file.file_bytes)
    with file.path.open("rb") as stream:
        header = stream.read(header_bytes)
    vision = find_vision(file)
    storage = {"version": 1,
               "files": [{"path": str(file.path), "bytes": file.file_bytes, "header_bytes": header_bytes,
                          "header_sha256": hashlib.sha256(header).hexdigest(),
                          "header_fnv1a64": fnv1a64(header)}],
               "experts": experts, "mtp_experts": mtp, "vision": vision}

    # Tekken vocabulary: token strings are GPT-2 byte-to-unicode encoded, one per id.
    tokens = file.kv["tokenizer.ggml.tokens"]
    encoded = [token.encode("utf-8") for token in tokens]
    vocabulary = struct.pack("<I", len(encoded)) + b"".join(
        struct.pack("<I", len(token)) + token for token in encoded)
    resources = {"tekken_vocabulary": vocabulary, "gguf_storage.json": json_bytes(storage)}

    expert_bytes = sum(r[role]["bytes"] for r in experts for role in ("up", "down"))
    report = {"architecture": config["architecture"], "name": file.kv.get("general.name"),
              "variant": config["variant"], "calibration": file.kv.get(ARCH + "calibration"),
              "blocks": len(config["blocks"]),
              "gdp_blocks": sum(b["mixer"] == "gdp" for b in config["blocks"]),
              "attention_blocks": sum(b["mixer"] == "attention" for b in config["blocks"]),
              "moe_blocks": len(moe_blocks),
              "dense_ffn_blocks": sum(b["ffn"] == "dense" for b in config["blocks"]),
              "dense_parameters": len(tensors),
              "dense_bytes": sum(t[1].nbytes for t in tensors),
              "expert_bytes": expert_bytes,
              "expert_pair_bytes": experts[0]["up"]["expert_bytes"] + experts[0]["down"]["expert_bytes"],
              "mtp_expert_bytes": (mtp["up"]["bytes"] + mtp["down"]["bytes"]) if mtp else 0,
              "vision": vision,
              "formats": sorted({TYPE_NAMES.get(t[1].type_id, str(t[1].type_id)) for t in tensors}
                                | {TYPE_NAMES.get(r[role]["ggml_type"]) for r in experts
                                   for role in ("up", "down")}),
              "file": str(file.path)}
    return config, file, tensors, resources, report


def write(output: Path, config: dict, file: GGUFFile, tensors, resources: dict, report: dict) -> int:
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
    size = file.file_bytes - file.data_offset
    files = [{"path": None, "payload_bytes": entry_payload},
             {"path": str(file.path), "payload_bytes": size,
              "external": {"offset": file.data_offset, "file_bytes": file.file_bytes}}]
    for name, info, shape, fmt, layout in sorted(tensors, key=lambda t: t[1].offset):
        objects.append({"kind": "tensor", "id": name, "shape": shape, "format": fmt, "layout": layout,
                        "offset": entry_payload + info.offset, "bytes": info.nbytes})
    components = {"text": {"config": config, "resources": {
        name: f"resource/text/{name}" for name in resources}}}
    bindings = {t[0]: {"object": t[0]} for t in tensors}
    directory = {"components": components, "objects": objects, "bindings": bindings, "uses": [],
                 "files": files, "metadata": {"name": str(report.get("name"))},
                 "provenance": {"converter": "mistral5_gguf", "source": report}}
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
    parser.add_argument("--gguf", type=Path, required=True, help="the mistral5 GGUF (language part first)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", action="store_true", help="validate and report without writing")
    arguments = parser.parse_args()
    if not arguments.plan and arguments.output is None:
        parser.error("--output is required unless --plan is selected")
    config, file, tensors, resources, report = prepare(arguments.gguf)
    print(json.dumps(report, indent=2), flush=True)
    if not arguments.plan:
        size = write(arguments.output, config, file, tensors, resources, report)
        print(f"wrote {arguments.output} ({size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
