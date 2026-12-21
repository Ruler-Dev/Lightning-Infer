"""CPU checks with a synthetic GGUF and independent worked examples."""
import struct
import tempfile
import unittest
from pathlib import Path

import engram_study as study


def fixture(path, rows=8, kind=20):
    name = b"per_layer_token_embd.weight"
    header = (struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(name)) + name
              + struct.pack("<IQQIQ", 2, 256, rows, kind, 0))
    block = struct.pack("<e", -0.5) + bytes([0xf0, 0x81] * 8)
    path.write_bytes(header + bytes(-len(header) % 32) + block * 8 * rows)
    return block * 8


class Study(unittest.TestCase):
    def test_reference_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.gguf"
            raw = fixture(path)
            self.assertEqual(study.decode_iq4(raw), ([63.5, 52.] * 8 + [-56.5, -0.5] * 8) * 8)
            result = study.analyze(path, 8, 41)
            self.assertEqual(result["sample_bytes"], 1152)
            for bits in (2, 3):
                self.assertGreater(result["sample_errors"][str(bits)]["relative_l2"], 0)
            for n in (0, 9):
                with self.assertRaises(ValueError):
                    study.analyze(path, n, 41)
            with self.assertRaisesRegex(ValueError, "1 MiB"):
                study.analyze(path, 7282, 41)
            fixture(path, kind=8)
            with path.open("ab") as f:
                f.write(bytes(8 * (272 - 144)))
            with self.assertRaisesRegex(ValueError, "IQ4_NL"):
                study.analyze(path, 1, 41)

    def test_grid_and_zero(self):
        for bits, pattern in [(2, [-3., -1., 1., 3.]), (3, [-7., -3., 1., 5.])]:
            self.assertEqual(study.requantize(pattern * 64, bits), pattern * 64)
            self.assertEqual(study.requantize([0.] * 256, bits), [0.] * 256)

    def test_cold_demand_and_partial_bundles(self):
        costs = study.estimate(768022850, 192, 478150400, 200, [0, 0.5, 1], 4)
        self.assertEqual(costs["iq4"]["cache_rows"], 2988440)
        self.assertEqual(costs["iq4"]["pages_per_token"], 49.5)
        self.assertEqual(costs["2"]["read_iops"], 9600)
        self.assertEqual(costs["3"]["row_bytes"], 112)
        self.assertEqual(costs["bundles"]["extra_bytes_excluding_index"], 8192)
        cases = costs["bundles"]["scenarios"]
        self.assertEqual([x["reads_per_token"] for x in cases], [48, 27, 6])
        self.assertEqual(cases[1]["pages_per_token"], 27.75)
        with self.assertRaises(ValueError):
            study.estimate(1, 0, 0, 1, [1.01], 0)
