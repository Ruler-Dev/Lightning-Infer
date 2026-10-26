"""GGUF source framing and exact external-row addressing, without model weights."""

from pathlib import Path
import random
import struct
import tempfile
import unittest
from unittest.mock import patch

from tools.convert.sources.gguf_file import GGUFFile, GGUFShards


def text(value):
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def fixture(path, tensors, metadata=(), *, alignment=32):
    records = [("general.alignment", 4, struct.pack("<I", alignment)), *metadata]
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(records)))
    for key, type_id, value in records:
        header += text(key) + struct.pack("<I", type_id) + value
    payload = bytearray()
    for name, shape, type_id, raw in tensors:
        offset = (len(payload) + alignment - 1) // alignment * alignment
        payload.extend(bytes(offset - len(payload)))
        header += text(name) + struct.pack("<I", len(shape))
        header += struct.pack("<" + "Q" * len(shape), *reversed(shape))
        header += struct.pack("<IQ", type_id, offset)
        payload.extend(raw)
    header.extend(bytes((-len(header)) % alignment))
    path.write_bytes(header + payload)
    return path


def split_metadata(number, count, total):
    return [("split.no", 2, struct.pack("<H", number)),
            ("split.count", 2, struct.pack("<H", count)),
            ("split.tensors.count", 5, struct.pack("<i", total))]


class GGUFFileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)

    def test_stored_rows_for_every_required_format_are_byte_exact(self):
        geometry = {8: (32, 34), 13: (256, 176), 16: (256, 66), 17: (256, 74),
                    18: (256, 98), 19: (256, 50), 20: (32, 18), 22: (256, 82),
                    29: (256, 56), 39: (32, 17)}
        generator = random.Random(1941)
        for type_id, (columns, row_bytes) in geometry.items():
            with self.subTest(type_id=type_id):
                raw = generator.randbytes(6 * row_bytes)
                path = fixture(self.folder / f"{type_id}.gguf",
                               [("experts", (2, 3, columns), type_id, raw)])
                source = GGUFFile(path)
                self.assertEqual(source.info("experts").shape, (2, 3, columns))
                self.assertEqual(source.info("experts").nbytes, len(raw))
                self.assertEqual(source.extent("experts", 2, 5).read(), raw[2 * row_bytes:5 * row_bytes])
                self.assertEqual(source.extent("experts", 3, 3).read(), b"")
                with self.assertRaisesRegex(ValueError, "row range"):
                    source.extent("experts", 0, 7)

    def test_direct_words_and_signed_integer_metadata_remain_exact(self):
        tensors = [("fp32", (2,), 0, struct.pack("<II", 0x80000000, 0x7F800000)),
                   ("fp16", (2,), 1, struct.pack("<HH", 0x8000, 0x7C00)),
                   ("bf16", (2,), 30, struct.pack("<HH", 0x8000, 0x7F80)),
                   ("map", (3,), 26, struct.pack("<iii", -1, 0, 129279)),
                   ("hash", (2, 2), 27, struct.pack("<qqqq", -2**63, 0, 17, 2**63 - 1))]
        source = GGUFFile(fixture(self.folder / "direct.gguf", tensors))
        for name, _, _, raw in tensors:
            self.assertEqual(source.extent(name).read(), raw)
        self.assertEqual(source.integers("map"), (-1, 0, 129279))
        self.assertEqual(source.integers("hash"), (-2**63, 0, 17, 2**63 - 1))
        with self.assertRaisesRegex(ValueError, "expected I32 or I64"):
            source.integers("bf16")

    def test_header_values_and_utf8_frontend_metadata(self):
        metadata = [("name", 8, text("DeepSeek 日本語 italiano")),
                    ("tokens", 9, struct.pack("<IQ", 8, 2) + text("a") + text("è")),
                    ("ids", 9, struct.pack("<IQiii", 5, 3, -1, 0, 1)),
                    ("enabled", 7, struct.pack("<?", True))]
        source = GGUFFile(fixture(self.folder / "meta.gguf", [], metadata))
        self.assertEqual(source.kv["name"], "DeepSeek 日本語 italiano")
        self.assertEqual(source.kv["tokens"], ["a", "è"])
        self.assertEqual(source.kv["ids"], [-1, 0, 1])
        self.assertIs(source.kv["enabled"], True)

    def test_descriptor_index_does_not_read_tensor_payload(self):
        path = fixture(self.folder / "bounded.gguf", [("bank", (1024, 256), 29, bytes(1024 * 56))])
        read_sizes = []
        original_open = Path.open

        class TrackedFile:
            def __init__(self, source):
                self.source = source

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.source.close()

            def tell(self):
                return self.source.tell()

            def read(self, count):
                read_sizes.append(count)
                return self.source.read(count)

        def tracked_open(selected, *args, **kwargs):
            return TrackedFile(original_open(selected, *args, **kwargs))

        with patch.object(Path, "open", tracked_open):
            source = GGUFFile(path)
        self.assertEqual(sum(read_sizes), source.header_bytes)
        with self.assertRaisesRegex(ValueError, "bounded read"):
            source.extent("bank").read(max_bytes=4096)

    def test_rejects_truncated_header_and_payload(self):
        path = self.folder / "bad.gguf"
        path.write_bytes(b"GGUF" + struct.pack("<I", 3))
        with self.assertRaisesRegex(ValueError, "truncated GGUF header"):
            GGUFFile(path)
        fixture(path, [("bank", (2, 256), 29, bytes(112))])
        with path.open("r+b") as output:
            output.truncate(path.stat().st_size - 1)
        with self.assertRaisesRegex(ValueError, "past the GGUF payload"):
            GGUFFile(path)

    def test_rejects_invalid_block_rows_and_unknown_storage(self):
        for shape, type_id, error in [((2, 129), 29, "whole blocks"),
                                       ((2, 256), 999, "unsupported GGML type"),
                                       ((0, 256), 29, "dimensions must be positive")]:
            with self.subTest(shape=shape, type_id=type_id):
                path = fixture(self.folder / "bad.gguf", [("bank", shape, type_id, bytes(112))])
                with self.assertRaisesRegex(ValueError, error):
                    GGUFFile(path)

    def test_rejects_duplicate_names_and_metadata(self):
        path = fixture(self.folder / "bad.gguf", [("same", (1,), 0, bytes(4))] * 2)
        with self.assertRaisesRegex(ValueError, "duplicate tensor"):
            GGUFFile(path)
        fixture(path, [], [("key", 8, text("a")), ("key", 8, text("b"))])
        with self.assertRaisesRegex(ValueError, "duplicate metadata"):
            GGUFFile(path)

    def test_split_keeps_the_correct_external_owner(self):
        first = self.folder / "model-00001-of-00002.gguf"
        second = self.folder / "model-00002-of-00002.gguf"
        fixture(first, [("gate", (1, 256), 29, bytes(range(56)))], split_metadata(0, 2, 2))
        fixture(second, [("up", (1, 256), 17, bytes(range(74)))], split_metadata(1, 2, 2))
        source = GGUFShards(first)
        self.assertEqual(source.extent("up").path, second.resolve())
        self.assertEqual(source.extent("up").read(), bytes(range(74)))
        self.assertEqual(source.extent("gate").read(), bytes(range(56)))
        with self.assertRaisesRegex(ValueError, "first shard"):
            GGUFShards(second)

    def test_split_rejects_missing_duplicate_or_mismatched_shards(self):
        first = self.folder / "model-00001-of-00002.gguf"
        second = self.folder / "model-00002-of-00002.gguf"
        fixture(first, [("gate", (1,), 0, bytes(4))], split_metadata(0, 2, 2))
        with self.assertRaises(FileNotFoundError):
            GGUFShards(first)
        for name, metadata, error in [("gate", split_metadata(1, 2, 2), "repeats another shard"),
                                      ("up", split_metadata(0, 2, 2), "split.no"),
                                      ("up", split_metadata(1, 3, 2), "split.count"),
                                      ("up", split_metadata(1, 2, 3), "split.tensors.count")]:
            with self.subTest(error=error):
                fixture(second, [(name, (1,), 0, bytes(4))], metadata)
                with self.assertRaisesRegex(ValueError, error):
                    GGUFShards(first)


if __name__ == "__main__":
    unittest.main()
