"""DeepSeek-V4.1 native v3 conversion with external, unchanged GGUF expert/table banks.

Parameter mapping and Engram gate derivation are adapted from
iamwavecut/ninfer-all tools/convert/deepseek_v41.py at
7c80f1553e41c207eff762073f74822accdc832b (Apache-2.0; see LICENSE).
Modified for Lightning-Infer: bounded standard-library conversion, per-role
external banks instead of fused/copied experts, and original ggml block layouts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from math import prod
from pathlib import Path
import struct

from tools.artifact.formats import GGUF_FORMATS_BY_TYPE
from tools.artifact.schema import ResourceSpec, TensorSpec
from tools.artifact.writer import ArtifactWriter
from .deepseek_v41 import GGUFEngram, GGUFExperts, engram_constants, text_config, validate
from .sources.gguf_file import FileExtent, GGUFFile, GGUFShards

CHUNK_BYTES = 8 * 1024 * 1024
MAX_OUTPUT_BYTES = 20_000_000_000


def header_fingerprint(payload: bytes) -> str:
    value = 14695981039346656037
    for byte in payload:
        value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def json_bytes(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


@dataclass(frozen=True, slots=True)
class ImportedTensor:
    spec: TensorSpec
    sources: tuple[FileExtent, ...]
    source_types: tuple[int, ...]
    inputs: tuple[str, ...] = ()
    product: bool = False

    def chunks(self):
        if self.product:
            left = float_values(self.sources[0].read(), self.source_types[0])
            right = float_values(self.sources[1].read(), self.source_types[1])
            yield b"".join(struct.pack("<f", first * second) for first, second in zip(left, right))
            return
        extent, = self.sources
        source_type, = self.source_types
        source_word = 2 if source_type in (1, 30) else 4
        with extent.path.open("rb") as source:
            source.seek(extent.offset)
            remaining = extent.nbytes
            while remaining:
                payload = source.read(min(CHUNK_BYTES, remaining))
                if not payload or len(payload) % (source_word if self.spec.format == "fp32" else 1):
                    raise ValueError(f"{extent.path}: truncated source tensor")
                remaining -= len(payload)
                if self.spec.format == "fp32" and source_type != 0:
                    payload = b"".join(struct.pack("<f", value)
                                       for value in float_values(payload, source_type))
                yield payload


def float_values(payload: bytes, source_type: int):
    if source_type == 0:
        return (value for value, in struct.iter_unpack("<f", payload))
    if source_type == 1:
        return (value for value, in struct.iter_unpack("<e", payload))
    if source_type == 30:
        return (struct.unpack("<f", struct.pack("<I", word << 16))[0]
                for word, in struct.iter_unpack("<H", payload))
    raise ValueError(f"expected direct floating values, got GGML type {source_type}")


def parameter_imports(source: GGUFShards, config: dict) -> tuple[ImportedTensor, ...]:
    result = []

    def add(name, tensor, shape, inputs=(), direct=False, product=None):
        names = (tensor,) if product is None else product
        infos = tuple(source.info(item) for item in names)
        for info in infos:
            if prod(info.shape) != prod(shape):
                raise ValueError(f"{info.name}: {info.shape} does not match {shape}")
        if direct:
            if any(info.type_id not in (0, 1, 30) for info in infos):
                raise ValueError(f"{name}: direct parameters must be floating point")
            numeric, layout = "fp32", "contiguous_le_v1"
        else:
            info, = infos
            if (prod(info.shape[:-1]), info.shape[-1]) != shape:
                raise ValueError(f"{tensor}: stored rows do not match {shape}")
            if info.type_id in GGUF_FORMATS_BY_TYPE:
                numeric, layout = GGUF_FORMATS_BY_TYPE[info.type_id].name, "gguf_blocks_v1"
            elif info.type_id in (0, 30):
                numeric, layout = ("fp32" if info.type_id == 0 else "bf16"), "contiguous_le_v1"
            else:
                raise ValueError(f"{tensor}: unsupported matrix type {info.type_id}")
        result.append(ImportedTensor(TensorSpec(name, shape, numeric, layout),
                                     tuple(source.extent(item) for item in names),
                                     tuple(info.type_id for info in infos), tuple(inputs),
                                     product is not None))

    def vector(name, tensor, shape, product=None):
        add(name, tensor, shape, direct=True, product=product)

    hidden, vocab = config["hidden_size"], config["vocab_size"]
    heads, head_dim = config["num_attention_heads"], config["head_dim"]
    hc = config["hc_mult"]
    mixes = (2 + hc) * hc
    query_rank, output_rank, groups = config["q_lora_rank"], config["o_lora_rank"], config["o_groups"]
    index_heads, index_dim = config["index_n_heads"], config["index_head_dim"]
    experts, width = config["n_routed_experts"], config["moe_intermediate_size"]
    add("text/token_embedding", "token_embd.weight", (vocab, hidden))
    add("text/output_head", "output.weight", (vocab, hidden), ("text/final_hidden",))
    vector("text/final_norm", "output_norm.weight", (hidden,))
    for layer in range(config["num_hidden_layers"]):
        stored, parameter = f"blk.{layer}.", f"text/layers/{layer}/"
        for site, prefix in (("attn", "hc_attention/"), ("ffn", "hc_ffn/")):
            vector(parameter + prefix + "fn", stored + f"hc_{site}_fn.weight", (mixes, hc * hidden))
            vector(parameter + prefix + "base", stored + f"hc_{site}_base.weight", (mixes,))
            vector(parameter + prefix + "scale", stored + f"hc_{site}_scale.weight", (3,))
        vector(parameter + "attention_norm", stored + "attn_norm.weight", (hidden,))
        vector(parameter + "ffn_norm", stored + "ffn_norm.weight", (hidden,))
        attention = parameter + "attention/"
        add(attention + "query_a", stored + "attn_q_a.weight", (query_rank, hidden),
            (parameter + "attention_input",))
        add(attention + "kv", stored + "attn_kv.weight", (head_dim, hidden),
            (parameter + "attention_input",))
        vector(attention + "query_a_norm", stored + "attn_q_a_norm.weight", (query_rank,))
        vector(attention + "kv_norm", stored + "attn_kv_a_norm.weight", (head_dim,))
        add(attention + "query_b", stored + "attn_q_b.weight", (heads * head_dim, query_rank),
            (attention + "query_latent",))
        add(attention + "output_a", stored + "attn_output_a.weight",
            (groups * output_rank, heads * head_dim // groups), (attention + "grouped_output",))
        add(attention + "output_b", stored + "attn_output_b.weight", (hidden, groups * output_rank),
            (attention + "output_latent",))
        vector(attention + "sinks", stored + "attn_sinks.weight", (heads,))
        if layer in config["kv_source_layer_ids"]:
            compressor = attention + "compressor/"
            vector(compressor + "kv", stored + "attn_compressor_kv.weight", (head_dim, hidden))
            if config["compress_ratios"][layer] > 1:
                vector(compressor + "gate", stored + "attn_compressor_gate.weight", (head_dim, hidden))
            vector(compressor + "norm", stored + "attn_compressor_norm.weight", (head_dim,))
            vector(attention + "indexer/key", stored + "indexer.attn_k.weight", (index_dim, head_dim))
            vector(attention + "indexer/key_norm", stored + "indexer.k_norm.weight", (index_dim,))
        if layer in config["index_source_layer_ids"]:
            vector(attention + "indexer/query", stored + "indexer.attn_q_b.weight",
                   (index_heads * index_dim, query_rank))
            vector(attention + "indexer/weights", stored + "indexer.proj.weight", (index_heads, hidden))
        moe = parameter + "moe/"
        vector(moe + "router", stored + "ffn_gate_inp.weight", (experts, hidden))
        vector(moe + "router_bias", stored + "exp_probs_b.bias", (experts,))
        add(moe + "shared_gate", stored + "ffn_gate_shexp.weight", (width, hidden), (moe + "input",))
        add(moe + "shared_up", stored + "ffn_up_shexp.weight", (width, hidden), (moe + "input",))
        add(moe + "shared_down", stored + "ffn_down_shexp.weight", (hidden, width),
            (moe + "shared_product",))
        if layer in config["engram_layer_ids"]:
            engram = parameter + "engram/"
            columns = (config["engram_max_ngram_size"] - 1) * config["engram_n_heads"]
            add(engram + "projection", stored + "engram_wkv.weight",
                ((hc + 1) * hidden, columns * config["engram_head_dim"]), (engram + "rows",))
            vector(engram + "gate", None, (hc, hidden),
                   (stored + "engram_q.weight", stored + "engram_k.weight"))
    return tuple(result)


def storage_resource(source: GGUFShards, table: GGUFFile, config: dict) -> dict:
    GGUFExperts(source, config)
    engram = GGUFEngram(table, config)
    files = [*source.files, table]
    records = []
    for file in files:
        with file.path.open("rb") as stream:
            header = stream.read(file.data_offset)
        digest = hashlib.sha256(header).hexdigest()
        records.append({"path": str(file.path), "bytes": file.path.stat().st_size,
                        "header_bytes": file.data_offset, "header_sha256": digest,
                        "header_fnv1a64": header_fingerprint(header)})
    owners = {file.path: index for index, file in enumerate(files)}

    def bank(file, tensor):
        info, extent = file.info(tensor), file.extent(tensor)
        return {"file": owners[extent.path], "offset": extent.offset, "bytes": extent.nbytes,
                "ggml_type": info.type_id, "shape": list(info.shape)}

    layers = []
    for layer in range(config["num_hidden_layers"]):
        roles = {}
        for role in ("gate", "up", "down"):
            tensor = f"blk.{layer}.ffn_{role}_exps.weight"
            roles[role] = bank(source.file(tensor), tensor)
        layers.append({"layer": layer, **roles})
    tables = [{"layer": layer, **bank(table, engram.tables[layer])}
              for layer in config["engram_layer_ids"]]
    return {"version": 1, "files": records, "experts": layers, "engram": tables}


def prepare(hf_dir: Path, gguf_path: Path, engram_path: Path):
    config = text_config(json.loads((hf_dir / "config.json").read_bytes()))
    source, table = GGUFShards(gguf_path), GGUFFile(engram_path)
    validate(source, config)
    constants = engram_constants(source, config)
    config["engram"] = {key: constants[key] for key in ("multipliers", "primes", "offsets", "pad_id")}
    imports = parameter_imports(source, config)
    storage = storage_resource(source, table, config)
    resources = {f"resource/text/{role}": (hf_dir / role).read_bytes()
                 for role in ("tokenizer.json", "tokenizer_config.json")}
    resources["resource/text/chat_template.jinja"] = source.kv["tokenizer.chat_template"].encode("utf-8")
    tokenizer = json.loads(resources["resource/text/tokenizer.json"])
    tokenizer_config = json.loads(resources["resource/text/tokenizer_config.json"])
    tokenizer_config["added_tokens_decoder"] = {str(token["id"]): {key: value for key, value in token.items()
                                                                 if key != "id"}
                                               for token in tokenizer.get("added_tokens", [])}
    resources["resource/text/tokenizer_config.json"] = json_bytes(tokenizer_config)
    resources["resource/text/engram_token_map"] = struct.pack(f"<{len(constants['token_map'])}i",
                                                            *constants["token_map"])
    resources["resource/text/gguf_storage.json"] = json_bytes(storage)
    components = {"text": {"config": config, "resources": {
        name.removeprefix("resource/text/"): name for name in resources}}}
    report = {"architecture": "DeepseekV41ForCausalLM", "native_parameters": len(imports),
              "native_tensor_bytes": sum(output_size(item) for item in imports),
              "resource_bytes": sum(map(len, resources.values())),
              "external_expert_bytes": sum(layer[role]["bytes"] for layer in storage["experts"]
                                           for role in ("gate", "up", "down")),
              "external_engram_bytes": sum(layer["bytes"] for layer in storage["engram"]),
              "external_files": [record["path"] for record in storage["files"]]}
    if report["native_tensor_bytes"] + report["resource_bytes"] >= MAX_OUTPUT_BYTES:
        raise ValueError("output exceeds the authorized 20 GB write budget")
    return components, imports, resources, report


def output_size(item: ImportedTensor) -> int:
    from tools.artifact.layouts import encoded_size
    return encoded_size(item.spec.layout, item.spec.format, item.spec.shape)


def convert(output: Path, components, imports, resources, report):
    bindings = {item.spec.id: {"object": item.spec.id} for item in imports}
    uses = [{"parameter": item.spec.id, "input": input_name, "activation_policy": "A16Only"}
            for item in imports for input_name in item.inputs]
    specs = [ResourceSpec(name, len(payload)) for name, payload in resources.items()]
    specs += [item.spec for item in imports]
    with ArtifactWriter(output, specs, components=components, bindings=bindings, uses=uses,
                        metadata={"name": "DeepSeek-V4.1-Flash-1017-IST-DAS-2.00"},
                        provenance={"converter": "deepseek_v41_artifact", "source": report}) as writer:
        for name, payload in resources.items():
            writer.write_object(name, payload)
        for index, item in enumerate(imports, 1):
            print(f"[{index}/{len(imports)}] {item.spec.id}", flush=True)
            writer.write_object(item.spec.id, item.chunks())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-dir", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--engram", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plan", action="store_true", help="validate and report without copying weight payloads")
    arguments = parser.parse_args()
    if not arguments.plan and arguments.output is None:
        parser.error("--output is required unless --plan is selected")
    prepared = prepare(arguments.hf_dir, arguments.gguf, arguments.engram)
    print(json.dumps(prepared[-1], indent=2), flush=True)
    if not arguments.plan:
        convert(arguments.output, *prepared)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
