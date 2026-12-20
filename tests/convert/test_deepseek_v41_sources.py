"""DeepSeek source semantics before runtime integration."""

import copy
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

from tools.convert.deepseek_v41 import (
    GGUFEngram, GGUFExperts, engram_constants, text_config, validate,
)
from tools.convert.sources.gguf_file import GGUFFile, GGUFShards
from test_gguf_file import fixture


def base_config():
    positive = ("hidden_size vocab_size num_hidden_layers max_position_embeddings "
                "num_attention_heads head_dim qk_rope_head_dim q_lora_rank o_lora_rank "
                "o_groups sliding_window moe_intermediate_size n_routed_experts "
                "num_experts_per_tok index_n_heads index_head_dim index_topk "
                "candidate_topk_blocks candidate_block_size hc_mult hc_sinkhorn_iters "
                "engram_max_ngram_size engram_n_heads engram_head_dim").split()
    text = dict.fromkeys(positive, 1)
    text.update({"model_type": "deepseek_v41_text", "hidden_act": "silu",
                 "attention_bias": False, "scoring_func": "sqrtsoftplus",
                 "topk_method": "noaux_tc", "norm_topk_prob": True,
                 "n_shared_experts": 1, "tie_word_embeddings": False,
                 "num_key_value_heads": 1, "compress_ratios": [0, 2, 1, 0],
                 "kv_source_layer_ids": [0], "index_source_layer_ids": [0],
                 "engram_layer_ids": [0], "engram_num_embeddings": [10],
                 "candidate_source_layer_id": 0, "engram_pad_token_id": 0,
                 "engram_compressed_vocab_size": 1, "rms_norm_eps": 1e-20,
                 "hc_eps": 1e-6, "swiglu_limit": 10.0, "routed_scaling_factor": 1.5,
                 "rope_theta": 10000, "compress_rope_theta": 160000,
                 "rope_scaling": {"rope_type": "yarn", "factor": 16,
                                  "beta_fast": 32, "beta_slow": 1,
                                  "original_max_position_embeddings": 65536}})
    return {"architectures": ["DeepseekV41ForCausalLM"], "text_config": text,
            "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2}


class ConfigurationTests(unittest.TestCase):
    def test_keeps_backbone_compression_separate_from_drafter_entries(self):
        source = base_config()
        original = copy.deepcopy(source)
        result = text_config(source)
        self.assertEqual(result["compress_ratios"], [0])
        self.assertEqual(result["pad_token_id"], 2)
        self.assertEqual(source, original)

    def test_rejects_changed_routing_attention_and_rounding_contracts(self):
        cases = [("hidden_act", "gelu"), ("attention_bias", True),
                 ("scoring_func", "softmax"), ("topk_method", "greedy"),
                 ("norm_topk_prob", False), ("n_shared_experts", 2),
                 ("tie_word_embeddings", True), ("num_key_value_heads", 2),
                 ("hidden_size", 0), ("hidden_size", True),
                 ("compress_ratios", []), ("compress_ratios", [3]),
                 ("compress_ratios", [0.5]), ("compress_ratios", ["0"])]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                source = base_config()
                source["text_config"][key] = value
                with self.assertRaises(ValueError):
                    text_config(source)

    def test_rejects_an_unrelated_hf_or_gguf_architecture(self):
        source = base_config()
        source["architectures"] = ["Qwen4ExpForCausalLM"]
        with self.assertRaisesRegex(ValueError, "unsupported DeepSeek architecture"):
            text_config(source)
        gguf = SimpleNamespace(kv={"general.architecture": "qwen4"},
                               files=[SimpleNamespace(path=Path("model.gguf"))])
        with self.assertRaisesRegex(ValueError, "expected a DeepSeek"):
            validate(gguf, {})


class ExternalSourceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)

    def test_variable_expert_records_preserve_every_role_without_repacking(self):
        banks = []
        expected = {}
        for layer, type_id, row_bytes in ((0, 29, 56), (1, 17, 74)):
            for role, value in (("gate", 11), ("up", 37), ("down", 91)):
                name = f"blk.{layer}.ffn_{role}_exps.weight"
                stored_type = 17 if layer == 0 and role == "down" else type_id
                stored_row_bytes = 74 if layer == 0 and role == "down" else row_bytes
                raw = bytes((value + row) % 256 for row in range(3 * 256 * stored_row_bytes))
                banks.append((name, (3, 256, 256), stored_type, raw))
                expected[layer, role] = raw[256 * stored_row_bytes:512 * stored_row_bytes]
        source = GGUFShards(fixture(self.folder / "experts.gguf", banks))
        experts = GGUFExperts(source, {"num_hidden_layers": 2, "n_routed_experts": 3,
                                      "hidden_size": 256, "moe_intermediate_size": 256})
        for layer in (0, 1):
            record = experts.record(layer, 1)
            for role in ("gate", "up", "down"):
                self.assertEqual(getattr(record, role).extent.read(), expected[layer, role])
        self.assertEqual(experts.record(0, 1).nbytes, 256 * (2 * 56 + 74))
        self.assertEqual(experts.record(1, 1).nbytes, 3 * 256 * 74)
        for layer, expert in ((-1, 0), (2, 0), (0, -1), (0, 3)):
            with self.assertRaisesRegex(ValueError, "outside the model"):
                experts.record(layer, expert)

    def test_engram_reads_only_the_requested_iq4_nl_row(self):
        first = bytes(range(144))
        second = bytes(range(162))
        path = fixture(self.folder / "table.gguf",
                       [("blk.1.engram_embd.weight", (8, 32), 20, first),
                        ("blk.3.engram_embd.weight", (9, 32), 20, second)])
        table = GGUFEngram(GGUFFile(path), {"engram_layer_ids": [1, 3],
                                          "engram_num_embeddings": [8, 9], "engram_head_dim": 32})
        self.assertEqual(table.row(1, 4).read(), first[72:90])
        self.assertEqual(table.row(3, 8).read(), second[144:162])
        with self.assertRaisesRegex(ValueError, "row range"):
            table.row(1, 8)

    def hash_source(self, *, token_map=(0, 1, 2, 3), multiplier=11, prime=3, offset=1):
        path = fixture(self.folder / "hash.gguf", [
            ("engram_token_map.weight", (4,), 26, struct.pack("<iiii", *token_map)),
            ("engram_multipliers.weight", (2, 2), 27, struct.pack("<qqqq", 3, 5, 7, multiplier)),
            ("engram_primes.weight", (2, 1), 27, struct.pack("<qq", 3, prime)),
            ("engram_offsets.weight", (2, 1), 27, struct.pack("<qq", 0, offset))])
        return GGUFShards(path)

    def hash_config(self):
        return {"vocab_size": 4, "engram_layer_ids": [1, 3], "engram_max_ngram_size": 2,
                "engram_n_heads": 1, "engram_num_embeddings": [8, 9],
                "engram_compressed_vocab_size": 4, "engram_pad_token_id": 2}

    def test_hash_integers_and_engram_pad_are_not_taken_from_tokenizer_padding(self):
        config = self.hash_config()
        config["pad_token_id"] = 1
        result = engram_constants(self.hash_source(), config)
        self.assertEqual(result, {"token_map": [0, 1, 2, 3], "multipliers": [[3, 5], [7, 11]],
                                  "primes": [[3], [3]], "offsets": [[0], [1]], "pad_id": 2})

    def test_hash_rejects_out_of_range_rows_ids_and_int64_overflow(self):
        for options in ({"token_map": (-1, 0, 1, 2)}, {"token_map": (0, 1, 2, 4)},
                        {"multiplier": 2**62}, {"prime": 10}, {"offset": -1}):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    engram_constants(self.hash_source(**options), self.hash_config())


if __name__ == "__main__":
    unittest.main()
