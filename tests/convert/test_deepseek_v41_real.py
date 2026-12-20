"""Opt-in metadata qualification of explicitly selected local DeepSeek files.

Set INFERNIX_DEEPSEEK_GGUF (first shard), INFERNIX_DEEPSEEK_HF_DIR,
INFERNIX_DEEPSEEK_ENGRAM, INFERNIX_DEEPSEEK_DRAFTER, and
INFERNIX_DEEPSEEK_STRATA_PACK. No expert or Engram payload is copied or scanned.
"""

from bisect import bisect_right
from collections import defaultdict
import json
from math import prod
import os
from pathlib import Path
import re
import struct
import unittest

from tools.convert.deepseek_v41 import (
    GGUFEngram, GGUFExperts, engram_constants, text_config, validate,
)
from tools.convert.sources.gguf_file import GGML_FORMATS, GGUFFile, GGUFShards


ENVIRONMENT = ("INFERNIX_DEEPSEEK_GGUF", "INFERNIX_DEEPSEEK_HF_DIR",
               "INFERNIX_DEEPSEEK_ENGRAM", "INFERNIX_DEEPSEEK_DRAFTER",
               "INFERNIX_DEEPSEEK_STRATA_PACK")


@unittest.skipUnless(all(os.environ.get(name) for name in ENVIRONMENT),
                     "select all five local DeepSeek source paths explicitly")
class RealDeepSeekSourcesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = GGUFShards(os.environ[ENVIRONMENT[0]])
        cls.hf = Path(os.environ[ENVIRONMENT[1]])
        cls.engram = GGUFFile(os.environ[ENVIRONMENT[2]])
        cls.drafter = GGUFFile(os.environ[ENVIRONMENT[3]])
        cls.pack = Path(os.environ[ENVIRONMENT[4]])
        cls.config = text_config(json.loads((cls.hf / "config.json").read_text(encoding="utf-8")))
        cls.experts = GGUFExperts(cls.source, cls.config)
        cls.files = {file.path: file for file in (*cls.source.files, cls.engram, cls.drafter)}
        cls.records = []
        files = {}
        for line in (cls.pack / "tensors.txt").read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if fields[0] == "file":
                files[int(fields[1])] = (cls.source.files[0].path.parent / fields[2]).resolve()
            elif fields[0] == "t":
                name, dtype = fields[1:3]
                file_id, offset, nbytes = map(int, fields[3:6])
                shape = tuple(map(int, fields[6:]))
                cls.records.append((name, dtype, files[file_id], offset, nbytes, shape))

    def test_hf_geometry_and_engram_hash_equal_the_local_reference(self):
        validate(self.source, self.config)
        constants = engram_constants(self.source, self.config)
        table = GGUFEngram(self.engram, self.config)
        self.assertEqual(table.row(self.config["engram_layer_ids"][0], 0).nbytes, 144)
        packed = (self.pack / "engram.bin").read_bytes()
        magic, vocabulary, layers, ngram_size, heads, head_dim, pad_id = struct.unpack_from("<4s6i", packed)
        self.assertEqual(magic, b"DSE1")
        self.assertEqual((vocabulary, layers, ngram_size, heads, head_dim, pad_id),
                         (self.config["vocab_size"], len(self.config["engram_layer_ids"]),
                          self.config["engram_max_ngram_size"], self.config["engram_n_heads"],
                          self.config["engram_head_dim"], constants["pad_id"]))
        offset = struct.calcsize("<4s6i")
        token_map = list(struct.unpack_from("<" + "i" * vocabulary, packed, offset))
        self.assertEqual(token_map, constants["token_map"])
        offset += 4 * vocabulary
        for role in ("multipliers", "primes", "offsets"):
            expected = [value for row in constants[role] for value in row]
            actual = list(struct.unpack_from("<" + "q" * len(expected), packed, offset))
            self.assertEqual(actual, expected, role)
            offset += len(expected) * 8
        self.assertEqual(offset, len(packed))

    def test_hf_vocabulary_merges_and_embedded_template_match_the_pack(self):
        tokenizer = json.loads((self.hf / "tokenizer.json").read_text(encoding="utf-8"))
        vocabulary = dict(tokenizer["model"]["vocab"])
        for token in tokenizer["added_tokens"]:
            if token["content"] in vocabulary:
                self.assertEqual(vocabulary[token["content"]], token["id"])
            vocabulary[token["content"]] = token["id"]
        embedded = self.source.kv["tokenizer.ggml.tokens"]
        self.assertEqual(len(vocabulary), self.config["vocab_size"])
        self.assertEqual(len(embedded), len(vocabulary))
        for position, token in enumerate(embedded):
            self.assertEqual(vocabulary[token], position)
        merges = tokenizer["model"]["merges"]
        if merges and isinstance(merges[0], list):
            merges = [" ".join(pair) for pair in merges]
        self.assertEqual(merges, self.source.kv["tokenizer.ggml.merges"])
        template = (self.pack / "tokenizer/chat_template.jinja").read_text(encoding="utf-8")
        self.assertEqual(template, self.source.kv["tokenizer.chat_template"])

    def test_every_strata_tensor_tiles_the_original_stored_payload_exactly(self):
        by_file = defaultdict(list)
        for record in self.records:
            by_file[record[2]].append(record)
        self.assertEqual(set(by_file), set(self.files))
        by_name = {format.name: format for format in GGML_FORMATS.values()}
        checked = 0
        for path, file in self.files.items():
            tensors = sorted(file.tensors.values(), key=lambda info: info.offset)
            starts = [file.data_offset + info.offset for info in tensors]
            covered = defaultdict(list)
            for name, dtype, _, offset, nbytes, shape in by_file[path]:
                position = bisect_right(starts, offset) - 1
                self.assertGreaterEqual(position, 0, name)
                info = tensors[position]
                self.assertEqual(dtype, info.format.name, name)
                block = by_name[dtype]
                self.assertEqual(prod(shape) % block.elements, 0, name)
                self.assertEqual(nbytes, prod(shape) // block.elements * block.nbytes, name)
                self.assertEqual(shape[-1], info.shape[-1], name)
                self.assertLessEqual(offset + nbytes, starts[position] + info.nbytes, name)
                covered[info.name].append((offset, offset + nbytes))
                checked += 1
            for info in tensors:
                if info.type_id in (26, 27):
                    self.assertNotIn(info.name, covered)
                    continue
                cursor = file.data_offset + info.offset
                for begin, end in sorted(covered[info.name]):
                    self.assertEqual(begin, cursor, info.name)
                    cursor = end
                self.assertEqual(cursor, file.data_offset + info.offset + info.nbytes, info.name)
        self.assertEqual(checked, len(self.records))

    def test_named_backbone_experts_point_to_the_same_bytes_as_strata(self):
        pattern = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.w([123])\.weight")
        roles = {"1": "gate", "2": "down", "3": "up"}
        checked = 0
        for name, dtype, path, offset, nbytes, shape in self.records:
            match = pattern.fullmatch(name)
            if match is None:
                continue
            layer, expert = int(match[1]), int(match[2])
            stored = getattr(self.experts.record(layer, expert), roles[match[3]])
            self.assertEqual((stored.extent.path, stored.extent.offset, stored.extent.nbytes),
                             (path, offset, nbytes), name)
            self.assertEqual(stored.info.format.name, dtype, name)
            self.assertEqual(stored.info.shape[1:], shape, name)
            checked += 1
        self.assertEqual(checked, self.config["num_hidden_layers"] * self.config["n_routed_experts"] * 3)


if __name__ == "__main__":
    unittest.main()
