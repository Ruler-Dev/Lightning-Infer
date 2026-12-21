"""Build a Nano v3 source artifact over unmodified native NVFP4 shards.

This is a storage artifact for loader and kernel tests. The Flash GGUF runtime
does not execute this layout. No original weight bytes are copied into it.
"""
import argparse
import json
import struct
from pathlib import Path
import uuid

from tools.artifact.framing import HEADER, MAGIC, PAYLOAD_ALIGNMENT
from tools.artifact.schema import align_up, encode_directory, parse_directory
from tools.convert.mistral5_nano import expert_prefixes, inspect_checkpoint, tekken_vocabulary
from tools.convert.mistral5_nano_layout import dense_bindings, text_config, vision_shapes
from tools.convert.sources.safetensors import SafetensorsSource


def source_files(source, entry_bytes):
    files = [{"path": None, "payload_bytes": entry_bytes}]
    bases = {}
    offset = entry_bytes
    for path in sorted(set(source.weight_map.values())):
        size = path.stat().st_size
        bases[path] = offset
        files.append({"path": str(path.resolve()), "payload_bytes": size,
                      "external": {"offset": 0, "file_bytes": size}})
        offset += size
    return files, bases


def directory(source, params, vocabulary, report):
    config = text_config(params)
    tables = list(expert_prefixes(params["hybrid_layer_pattern"], config["mtp_layers"]))
    table_start = align_up(len(vocabulary), PAYLOAD_ALIGNMENT)
    table_bytes = config["moe"]["experts"] * 6 * 8
    entry_bytes = align_up(table_start + table_bytes * len(tables), PAYLOAD_ALIGNMENT)
    offsets = bytearray()
    files, bases = source_files(source, entry_bytes)
    vocab_id = "resource/text/tekken_vocabulary"
    objects = [{"kind": "resource", "id": vocab_id, "encoding": "raw_bytes_v1",
                "offset": 0, "bytes": len(vocabulary)}]
    bindings = {}
    consumed = set()

    def add(name, key):
        if key in consumed:
            raise ValueError(f"duplicate mapping of {key}")
        consumed.add(key)
        info = source.describe(key)
        obj = {"id": name, "offset": bases[info.file] + info.offset, "bytes": info.bytes}
        fmt = {"F32": "fp32", "BF16": "bf16"}[info.dtype]
        obj.update(kind="tensor", shape=list(info.shape), format=fmt, layout="contiguous_le_v1")
        bindings[name] = {"object": name}
        objects.append(obj)

    for name, key, _ in dense_bindings(config):
        add(name, key)
        if key.endswith(".weight"):
            scale = key.removesuffix("weight") + "qscale_weight"
            if source.has(scale):
                add(name + "/qscale", scale)
    # Six little-endian logical offsets per expert. Keep each table local to the
    # entry so startup never has to parse 89,088 independent JSON resources.
    for block, layer in tables:
        owner = "mtp" if block is None else f"blocks/{block}"
        objects.append({"kind": "resource", "id": f"text/{owner}/moe/experts",
                        "encoding": "raw_bytes_v1", "offset": table_start + len(offsets),
                        "bytes": table_bytes})
        for index in range(config["moe"]["experts"]):
            for part in ("w1", "w2"):
                for suffix in ("weight", "weight_scale", "weight_scale_2"):
                    key = f"{layer}.experts.{index}.{part}.{suffix}"
                    info = source.describe(key)
                    consumed.add(key)
                    offsets.extend(struct.pack("<Q", bases[info.file] + info.offset))
    for key, _ in vision_shapes(params):
        add("vision/" + key.replace(".", "/"), key)

    if consumed != source.weight_map.keys():
        raise ValueError("unmapped source tensor")
    config["expert_storage"] = "nano_nvfp4_v1"
    components = {"text": {"config": config, "resources": {"tekken_vocabulary": vocab_id}},
                  "vision": {"config": params["vision_encoder"]}}
    data = {"components": components, "objects": sorted(objects, key=lambda o: o["offset"]),
            "bindings": bindings, "uses": [], "files": files, "metadata": {"name": "mistral5-nano-nvfp4"},
            "provenance": {"converter": "mistral5_nano_artifact", "source": report}}

    return data, table_start, offsets


def write(root, output):
    if output.exists():
        raise FileExistsError(output)
    report = inspect_checkpoint(root)
    params = json.loads((root / "params.json").read_text(encoding="utf-8"))
    tokenizer = json.loads((root / "tekken.json").read_text(encoding="utf-8"))
    if tokenizer["config"]["default_num_special_tokens"] != text_config(params)["tokenizer"]["special_count"]:
        raise ValueError("unexpected Nano special token count")
    vocabulary = tekken_vocabulary(tokenizer)
    if int.from_bytes(vocabulary[:4], "little") != params["vocab_size"]:
        raise ValueError("tokenizer does not match model vocabulary size")
    with SafetensorsSource(root / "consolidated.safetensors.index.json") as source:
        data, table_start, offsets = directory(source, params, vocabulary, report)
    parse_directory(data, entry_name=output.name)
    encoded = encode_directory(data)
    start = align_up(HEADER.size + len(encoded), PAYLOAD_ALIGNMENT)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        stream.write(HEADER.pack(MAGIC, len(encoded), uuid.uuid4().bytes))
        stream.write(encoded)
        stream.seek(start)
        stream.write(vocabulary)
        stream.seek(start + table_start)
        stream.write(offsets)
        stream.truncate(start + data["files"][0]["payload_bytes"])
    return output.stat().st_size


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(f"Wrote {write(args.root, args.output)} bytes")
