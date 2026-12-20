"""Exact CPU block decoding against the separately installed gguf-py NumPy oracle.

Run with Python 3.11, gguf==0.19.0, numpy and the native test executable argument.
Actual model checks require the three explicit GGUF environment paths documented
in tests/README.md. Generated fixtures are retained under the supplied work folder.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.artifact.formats import GGUF_FORMATS
from tools.convert.sources.gguf_file import GGUFFile, GGUFShards


class BlockDecodingTests(unittest.TestCase):
    executable: Path
    work: Path

    def compare(self, format, encoded, label):
        encoded = np.asarray(encoded, dtype=np.uint8).reshape(-1, format.block_bytes)
        source = self.work / (label + ".blocks")
        destination = self.work / (label + ".f32")
        original = encoded.tobytes()
        source.write_bytes(original)
        with np.errstate(over="ignore", invalid="ignore"):
            expected = gguf.dequantize(encoded, gguf.GGMLQuantizationType(format.ggml_type))
        subprocess.run([str(self.executable), format.name, str(source), str(destination)], check=True)
        actual = np.fromfile(destination, dtype="<f4").reshape(expected.shape)
        expected_bits = expected.astype("<f4").view("<u4")
        actual_bits = actual.view("<u4")
        differing = np.flatnonzero((expected_bits != actual_bits).ravel())
        if differing.size:
            position = int(differing[0])
            self.fail(f"{label}: {differing.size}/{expected.size} bit mismatches; first {position}: "
                      f"expected {expected.ravel()[position]} 0x{expected_bits.ravel()[position]:08x}, "
                      f"actual {actual.ravel()[position]} 0x{actual_bits.ravel()[position]:08x}")
        self.assertEqual(source.read_bytes(), original)
        print(json.dumps({"case": label, "blocks": len(encoded), "values": int(expected.size),
                          "criterion": "all FP32 bits identical", "result": "PASS"}), flush=True)

    def check_synthetic(self, format):
        random = np.random.default_rng(0xD541 + format.ggml_type)
        encoded = random.integers(0, 256, (4096, format.block_bytes), dtype=np.uint8)
        if format.ggml_type == 39:
            encoded[:, 0] = np.arange(len(encoded), dtype=np.uint16).astype(np.uint8)
        else:
            scale_words = random.integers(0, 0x7C00, len(encoded), dtype=np.uint16)
            scale_words |= random.integers(0, 2, len(encoded), dtype=np.uint16) << 15
            scale_words[:12] = [0, 0x8000, 1, 0x8001, 0x3FF, 0x83FF,
                                0x400, 0x8400, 0x3C00, 0xBC00, 0x7BFF, 0xFBFF]
            if format.ggml_type == 29:
                for word_index in range(4):
                    words = encoded[:, 48 + 2 * word_index:50 + 2 * word_index].copy().view("<u2").ravel()
                    words = (words & 0x0FFF) | (((scale_words >> (word_index * 4)) & 15) << 12)
                    encoded[:, 48 + 2 * word_index:50 + 2 * word_index] = words.astype("<u2").view(np.uint8).reshape(-1, 2)
            else:
                encoded[:, :2] = scale_words.astype("<u2").view(np.uint8).reshape(-1, 2)
            if format.ggml_type == 13:
                minima = random.integers(0, 0x7C00, len(encoded), dtype=np.uint16)
                minima |= random.integers(0, 2, len(encoded), dtype=np.uint16) << 15
                encoded[:, 2:4] = minima.astype("<u2").view(np.uint8).reshape(-1, 2)
        self.compare(format, encoded, format.name + "-synthetic")

    def check_real(self, source, label):
        formats = {format.ggml_type: format for format in GGUF_FORMATS.values()}
        files = source.files if isinstance(source, GGUFShards) else (source,)
        cases = {}
        for file in files:
            for name, tensor in file.tensors.items():
                if tensor.type_id not in formats:
                    continue
                cases.setdefault(tensor.type_id, []).append((file, name, tensor))
        self.assertTrue(cases)
        for wire_type, tensors in sorted(cases.items()):
            format = formats[wire_type]
            blocks = []
            for file, name, tensor in (tensors[0], tensors[len(tensors) // 2], tensors[-1]):
                extent = file.extent(name)
                count = extent.nbytes // format.block_bytes
                for block_index in (0, count // 2, count - 1):
                    with file.path.open("rb") as stream:
                        stream.seek(extent.offset + block_index * format.block_bytes)
                        block = stream.read(format.block_bytes)
                    self.assertEqual(len(block), format.block_bytes)
                    blocks.append(np.frombuffer(block, dtype=np.uint8))
            with self.subTest(dataset=label, format=format.name):
                self.compare(format, np.stack(blocks), label + "-" + format.name)

    @unittest.skipUnless(os.environ.get("INFERNIX_DEEPSEEK_GGUF"), "select the actual backbone")
    def test_real_backbone(self):
        self.check_real(GGUFShards(os.environ["INFERNIX_DEEPSEEK_GGUF"]), "backbone")

    @unittest.skipUnless(os.environ.get("INFERNIX_DEEPSEEK_ENGRAM"), "select the actual Engram")
    def test_real_engram(self):
        self.check_real(GGUFFile(os.environ["INFERNIX_DEEPSEEK_ENGRAM"]), "engram")

    @unittest.skipUnless(os.environ.get("INFERNIX_DEEPSEEK_DRAFTER"), "select the actual DSpark drafter")
    def test_real_drafter(self):
        self.check_real(GGUFFile(os.environ["INFERNIX_DEEPSEEK_DRAFTER"]), "drafter")


for selected in GGUF_FORMATS.values():
    def check(self, selected=selected):
        self.check_synthetic(selected)
    setattr(BlockDecodingTests, "test_" + selected.name, check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    BlockDecodingTests.executable = args.executable.resolve(strict=True)
    BlockDecodingTests.work = args.work.resolve()
    BlockDecodingTests.work.mkdir(parents=True, exist_ok=True)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BlockDecodingTests)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
