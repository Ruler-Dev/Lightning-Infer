"""NVFP4 byte layout, independent scalar decoding and malformed source checks."""
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from tools.convert.mistral5_nano import expert_matrix, unpack_row
from tools.convert.sources.safetensors import SafetensorsSource


class NanoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "fixture.safetensors"
        self.header = {
            "x.weight": dict(dtype="U8", shape=[1, 16], data_offsets=[0, 16]),
            "x.weight_scale": dict(dtype="F8_E4M3", shape=[1, 2], data_offsets=[16, 18]),
            "x.weight_scale_2": dict(dtype="F32", shape=[1], data_offsets=[18, 22]),
        }

    def source(self, scale=0.25):
        header = json.dumps(self.header).encode()
        codes = bytes(range(0x10, 0x100, 0x22)) * 2
        self.file.write_bytes(struct.pack("<Q", len(header)) + header + codes
                              + bytes([0x38, 0x40]) + struct.pack("<f", scale))
        source = SafetensorsSource(self.file)
        self.addCleanup(source.close)
        return source

    def test_external_offsets(self):
        from tools.convert.mistral5_nano_artifact import source_files
        source = self.source()
        files, bases = source_files(source, 4096)
        self.assertEqual(len(files), 2)
        self.assertEqual(bases[self.file], 4096)
        self.assertEqual(files[1]["external"]["file_bytes"], self.file.stat().st_size)
        self.assertEqual(source.bytes_read, 0)

    def test_three_distinct_shards(self):
        from tools.convert.mistral5_nano_artifact import source_files
        index = {}
        root = self.file.parent
        for i, (name, spec) in enumerate(self.header.items()):
            path = root / f"{i}.safetensors"
            start, end = spec["data_offsets"]
            header = json.dumps({name: dict(spec, data_offsets=[0, end - start])}).encode()
            path.write_bytes(struct.pack("<Q", len(header)) + header + bytes([i + 1]) * (end - start))
            index[name] = path.name
        index_path = root / "consolidated.safetensors.index.json"
        index_path.write_text(json.dumps({"weight_map": index}))
        with SafetensorsSource(index_path) as source:
            files, bases = source_files(source, 4096)
            self.assertEqual(len(files), 4)
            matrix = expert_matrix(source, "x", 1, 32)
            stream = bytes(4096) + b"".join(Path(f["path"]).read_bytes() for f in files[1:])
            for i, part in enumerate((matrix.packed, matrix.scales, matrix.multiplier)):
                offset = bases[part.file] + part.offset
                self.assertEqual(stream[offset:offset + part.bytes], bytes([i + 1]) * part.bytes)

    def test_exact_row(self):
        source = self.source()
        matrix = expert_matrix(source, "x", 1, 32)
        self.assertEqual(source.bytes_read, 0)
        values = [0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]
        self.assertEqual(unpack_row(source, matrix, 0).tolist(),
                         [x * scale for scale in (.25, .5) for x in values])
        self.assertEqual(source.bytes_read, 22)
        with self.assertRaises(IndexError):
            unpack_row(source, matrix, 1)

    def test_wrong_format(self):
        self.header["x.weight_scale"]["dtype"] = "U8"
        with self.assertRaisesRegex(ValueError, "weight_scale"):
            expert_matrix(self.source(), "x", 1, 32)

    def test_invalid_multiplier(self):
        source = self.source(float("nan"))
        with self.assertRaises(ValueError):
            unpack_row(source, expert_matrix(source, "x", 1, 32), 0)

    def test_overlapping_scale(self):
        self.header["x.weight_scale"]["data_offsets"] = [14, 16]
        with self.assertRaisesRegex(ValueError, "overlap"):
            expert_matrix(self.source(), "x", 1, 32)

    def test_no_fallback_to_alternate_index(self):
        from tools.convert.mistral5_nano import inspect_checkpoint
        (self.file.parent / "model.safetensors.index.json").write_text("{}")
        with self.assertRaisesRegex(FileNotFoundError, "consolidated"):
            inspect_checkpoint(self.file.parent, index_only=True)

    def test_short_payload(self):
        self.header["x.weight"]["data_offsets"][1] = 15
        with self.assertRaisesRegex(ValueError, "x.weight"):
            expert_matrix(self.source(), "x", 1, 32)


class NanoTokenizerTest(unittest.TestCase):
    def test_duplicate_special(self):
        from tools.convert.mistral5_nano import tekken_vocabulary
        data = {"config": {"version": "v15", "default_num_special_tokens": 3, "default_vocab_size": 3},
                "special_tokens": [{"rank": i, "token_str": text}
                                   for i, text in enumerate(("<s>", "<s>", "</s>"))],
                "vocab": []}
        with self.assertRaisesRegex(ValueError, "duplicate Tekken special"):
            tekken_vocabulary(data)


class NanoIndexTest(unittest.TestCase):
    def test_sublayer_numbers_and_mtp(self):
        from tools.convert.mistral5_nano import expert_prefixes
        self.assertEqual(list(expert_prefixes("M-*EME", 1)),
                         [(2, "layers.2"), (3, "layers.4"), (None, "mtp_layers.0")])

    def test_missing_and_unexpected_expert(self):
        from tools.convert.mistral5_nano import validate_inventory
        keys = {"layers.0.experts.0." + part + suffix
                for part in ("w1", "w2")
                for suffix in (".weight", ".weight_scale", ".weight_scale_2")}
        validate_inventory(keys, "ME", 0, 1)
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_inventory(keys, "ME", 1, 1)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            validate_inventory(keys | {"layers.0.experts.1.w1.weight"}, "ME", 0, 1)


@unittest.skipUnless(os.environ.get("NANO_NVFP4_ROOT"), "requires verified Nano shard 4")
class NanoRealTest(unittest.TestCase):
    def test_native_tensor_plan(self):
        from tools.convert.mistral5_nano import inspect_checkpoint
        report = inspect_checkpoint(Path(os.environ["NANO_NVFP4_ROOT"]), index_only=True)
        self.assertEqual(report["experts"], 14848)
        self.assertEqual(report["blocks"], 44)
        self.assertEqual(report["vision_tensors"], 276)
        self.assertEqual(report["tensors"], 90557)
        self.assertEqual(report["attention_blocks"], 8)
        self.assertFalse(report["headers_checked"])

    def test_full_source(self):
        from tools.convert.mistral5_nano import inspect_checkpoint
        root = Path(os.environ["NANO_NVFP4_ROOT"])
        index = json.loads((root / "consolidated.safetensors.index.json").read_text())
        if not all((root / name).is_file() for name in set(index["weight_map"].values())):
            self.skipTest("requires all four complete Nano shards")
        report = inspect_checkpoint(root)
        self.assertTrue(report["headers_checked"])
        self.assertEqual(report["expert_bytes"], 52546359296)
        self.assertEqual(report["dense_tensors"], 1081)
        self.assertEqual(report["scale_tensors"], 112)

    def test_all_expert_offsets(self):
        from tools.artifact.framing import HEADER, MAGIC, PAYLOAD_ALIGNMENT
        from tools.convert.mistral5_nano_artifact import write
        root = Path(os.environ["NANO_NVFP4_ROOT"])
        index = root / "consolidated.safetensors.index.json"
        with SafetensorsSource(index) as source, tempfile.TemporaryDirectory() as tmp:
            if not all(path.is_file() for path in set(source.weight_map.values())):
                self.skipTest("requires all four complete Nano shards")
            output = Path(tmp) / "nano.infernix"
            write(root, output)
            with self.assertRaises(FileExistsError):
                write(root, output)
            with output.open("rb") as stream:
                magic, length, _ = HEADER.unpack(stream.read(HEADER.size))
                self.assertEqual(magic, MAGIC)
                directory = json.loads(stream.read(length))
                base = ((stream.tell() + PAYLOAD_ALIGNMENT - 1) // PAYLOAD_ALIGNMENT) * PAYLOAD_ALIGNMENT
                logical = directory["files"][0]["payload_bytes"]
                starts = {}
                for shard in directory["files"][1:]:
                    starts[Path(shard["path"])] = logical
                    logical += shard["payload_bytes"]
                objects = {o["id"]: o for o in directory["objects"]}
                params = json.loads((root / "params.json").read_text())
                pattern = params["hybrid_layer_pattern"]
                layers = [(i - pattern[:i].count("E"), i) for i in range(len(pattern) - 1)
                          if pattern[i + 1] == "E"]
                tables = [(f"blocks/{block}", f"layers.{layer}") for block, layer in layers]
                tables.append(("mtp", "mtp_layers.0"))
                self.assertEqual(len(tables), 29)
                for owner, layer in tables:
                    table = objects[f"text/{owner}/moe/experts"]
                    stream.seek(base + table["offset"])
                    encoded = stream.read(table["bytes"])
                    for i in range(512):
                        expected = []
                        for part in ("w1", "w2"):
                            for suffix in ("weight", "weight_scale", "weight_scale_2"):
                                info = source.describe(f"{layer}.experts.{i}.{part}.{suffix}")
                                expected.append(starts[info.file] + info.offset)
                        self.assertEqual(struct.unpack_from("<6Q", encoded, i * 48), tuple(expected))

    def test_layout_rejects_bad_headers(self):
        from unittest.mock import patch
        from tools.convert.mistral5_nano_layout import check_layout
        from tools.convert.sources.safetensors import TensorInfo
        root = Path(os.environ["NANO_NVFP4_ROOT"])
        params = json.loads((root / "params.json").read_text())
        with SafetensorsSource(root / "consolidated.safetensors.index.json") as source:
            key = "vision_encoder.ln_pre.weight"
            shard = source.weight_map.pop(key)
            with self.assertRaisesRegex(ValueError, "missing vision"):
                check_layout(source, params, index_only=True)
            source.weight_map[key] = shard
            bad = TensorInfo(shard, (1,), "F32", 0, 4)
            with patch.object(source, "describe", return_value=bad):
                with self.assertRaisesRegex(ValueError, "patch_merger"):
                    check_layout(source, params, index_only=False)

    def test_mtp_rows_against_scalar_fp64(self):
        root = Path(os.environ["NANO_NVFP4_ROOT"])
        with SafetensorsSource(root / "consolidated.safetensors.index.json") as source:
            for part, rows, columns in (("w1", 4096, 768), ("w2", 768, 4096)):
                matrix = expert_matrix(source, "mtp_layers.0.experts.103." + part, rows, columns)
                for row in (0, rows // 2, rows - 1):
                    actual = unpack_row(source, matrix, row)
                    self.assertEqual(actual.tolist(), self.scalar_row(matrix, row, columns))

    @staticmethod
    def scalar_row(matrix, row, columns):
        def read(info, index, stride):
            with info.file.open("rb") as stream:
                stream.seek(info.offset + index * stride)
                return stream.read(stride)

        data = read(matrix.packed, row, columns // 2)
        scales = read(matrix.scales, row, columns // 16)
        multiplier, = struct.unpack("<f", read(matrix.multiplier, 0, 4))
        expected = []
        for i in range(columns):
            code = data[i // 2] // (16 ** (i % 2)) % 16
            exponent, fraction = divmod(code % 8, 2)
            value = (2 * bool(exponent) + fraction) * 2.0 ** (max(1, exponent) - 2)
            exp, mantissa = divmod(scales[i // 16], 8)
            scale = (8 * bool(exp) + mantissa) * 2.0 ** (max(exp, 1) - 10)
            expected.append((-value if code >= 8 else value) * scale * multiplier)
        return expected
