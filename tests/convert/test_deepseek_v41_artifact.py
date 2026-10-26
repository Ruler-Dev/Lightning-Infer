"""Bounded DeepSeek native imports; no expert payload scans or GPU dependencies."""

import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.convert.deepseek_v41_artifact import ImportedTensor, convert, prepare
from tools.convert.sources.gguf_file import FileExtent, GGUFShards


class DeepSeekArtifactTests(unittest.TestCase):
    def test_original_blocks_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory(prefix="infernix-ds41-convert-") as temporary:
            root = Path(temporary)
            source = root / "source.gguf"
            original = bytes((index * 17) % 256 for index in range(4 * 66))
            source.write_bytes(b"prefix" + original + b"suffix")
            item = ImportedTensor(TensorSpec("text/weight", (2, 512), "gguf_iq2_xxs", "gguf_blocks_v1"),
                                  (FileExtent(source, 6, len(original)),), (16,), ("text/input",))
            path = root / "model.infernix"
            convert(path, {"text": {"config": {}}}, (item,), {}, {})
            with Artifact(path) as artifact:
                self.assertEqual(artifact.read_object("text/weight"), original)
            before = path.read_bytes()
            with self.assertRaises(FileExistsError):
                convert(path, {"text": {"config": {}}}, (item,), {}, {})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(source.read_bytes(), b"prefix" + original + b"suffix")

    def test_direct_bf16_f16_widening_and_gate_product(self):
        with tempfile.TemporaryDirectory(prefix="infernix-ds41-direct-") as temporary:
            root = Path(temporary)
            for source_type, payload, expected in (
                (30, struct.pack("<4H", 0x3F80, 0xC000, 0x8000, 0x0001),
                 struct.pack("<4I", 0x3F800000, 0xC0000000, 0x80000000, 0x00010000)),
                (1, struct.pack("<4e", 1.5, -2.5, 0.0, -0.0), struct.pack("<4f", 1.5, -2.5, 0.0, -0.0)),
                (0, struct.pack("<4I", 0x3F800001, 0xBF800001, 0, 0x80000000),
                 struct.pack("<4I", 0x3F800001, 0xBF800001, 0, 0x80000000)),
            ):
                source = root / f"direct-{source_type}"
                source.write_bytes(payload)
                item = ImportedTensor(TensorSpec("direct", (4,), "fp32", "contiguous_le_v1"),
                                      (FileExtent(source, 0, len(payload)),), (source_type,))
                self.assertEqual(b"".join(item.chunks()), expected)
            left, right = root / "left", root / "right"
            left.write_bytes(struct.pack("<2f", 2.0, 3.0))
            right.write_bytes(struct.pack("<2H", 0x3F00, 0xBE80))
            item = ImportedTensor(TensorSpec("gate", (1, 2), "fp32", "contiguous_le_v1"),
                                  (FileExtent(left, 0, 8), FileExtent(right, 0, 4)), (0, 30), product=True)
            self.assertEqual(b"".join(item.chunks()), struct.pack("<2f", 1.0, -0.75))

    def test_truncated_payload_rejected(self):
        with tempfile.TemporaryDirectory(prefix="infernix-ds41-truncated-") as temporary:
            source = Path(temporary) / "source"
            source.write_bytes(bytes(16))
            item = ImportedTensor(TensorSpec("weight", (4,), "fp32", "contiguous_le_v1"),
                                  (FileExtent(source, 0, 32),), (0,))
            with self.assertRaises(ValueError):
                list(item.chunks())

    @unittest.skipUnless(all(os.environ.get(name) for name in (
        "INFERNIX_DEEPSEEK_HF_DIR", "INFERNIX_DEEPSEEK_GGUF", "INFERNIX_DEEPSEEK_ENGRAM",
        "INFERNIX_DEEPSEEK_ARTIFACT")), "select the actual sources and native artifact explicitly")
    def test_actual_artifact_every_native_payload_matches_the_source(self):
        hf, first, table, path = (Path(os.environ[name]) for name in (
            "INFERNIX_DEEPSEEK_HF_DIR", "INFERNIX_DEEPSEEK_GGUF", "INFERNIX_DEEPSEEK_ENGRAM",
            "INFERNIX_DEEPSEEK_ARTIFACT"))
        components, imports, resources, report = prepare(hf, first, table)
        checked = 0
        with Artifact(path) as artifact:
            self.assertEqual(artifact.directory.components, components)
            self.assertEqual(len(artifact.directory.objects), len(imports) + len(resources))
            for name, expected in resources.items():
                self.assertEqual(artifact.read_object(name), expected, name)
            for item in imports:
                stored = artifact.object(item.spec.id)
                self.assertEqual((stored.shape, stored.format, stored.layout),
                                 (item.spec.shape, item.spec.format, item.spec.layout), item.spec.id)
                cursor = 0
                for expected in item.chunks():
                    self.assertEqual(artifact.read_range(stored.offset + cursor, len(expected)),
                                     expected, item.spec.id)
                    cursor += len(expected)
                self.assertEqual(cursor, stored.bytes, item.spec.id)
                checked += cursor
        self.assertEqual(checked, report["native_tensor_bytes"])

    @unittest.skipUnless(all(os.environ.get(name) for name in (
        "INFERNIX_DEEPSEEK_HF_DIR", "INFERNIX_DEEPSEEK_GGUF", "INFERNIX_DEEPSEEK_ENGRAM")),
        "select the three actual DeepSeek source paths explicitly")
    def test_actual_plan_covers_backbone_and_external_banks(self):
        hf, first, table = (Path(os.environ[name]) for name in (
            "INFERNIX_DEEPSEEK_HF_DIR", "INFERNIX_DEEPSEEK_GGUF", "INFERNIX_DEEPSEEK_ENGRAM"))
        components, imports, resources, report = prepare(hf, first, table)
        self.assertEqual(report["native_parameters"], 882)
        self.assertEqual(report["native_tensor_bytes"], 6440686016)
        self.assertEqual(report["external_expert_bytes"], 132073390080)
        self.assertEqual(report["external_engram_bytes"], 110595290400)
        source = GGUFShards(first)
        covered = {(extent.path, extent.offset) for item in imports for extent in item.sources}
        for name, info in source.tensors.items():
            if info.type_id in (26, 27) or "_exps.weight" in name:
                continue
            extent = source.extent(name)
            self.assertIn((extent.path, extent.offset), covered, name)
        storage = json.loads(resources["resource/text/gguf_storage.json"])
        self.assertEqual(len(storage["files"]), 5)
        self.assertEqual(len(storage["experts"]), 40)
        self.assertEqual([entry["layer"] for entry in storage["engram"]], [1, 14])
        self.assertEqual(components["text"]["config"]["architectures"], ["DeepseekV41ForCausalLM"])


if __name__ == "__main__":
    unittest.main()
