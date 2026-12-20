"""Original GGUF blocks through the native v3 writer/reader, without tensor dependencies."""

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools.artifact.formats import GGUF_FORMATS, GGUF_FORMATS_BY_TYPE
from tools.artifact.layouts import encoded_size
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter
from tools.convert.sources.gguf_file import GGML_FORMATS


class GgufArtifactTests(unittest.TestCase):
    def test_wire_geometry_agrees_with_source(self):
        for numeric in GGUF_FORMATS.values():
            with self.subTest(format=numeric.name):
                source = GGML_FORMATS[numeric.ggml_type]
                self.assertEqual((numeric.block_elements, numeric.block_bytes),
                                 (source.elements, source.nbytes))
                self.assertIs(GGUF_FORMATS_BY_TYPE[numeric.ggml_type], numeric)
                self.assertEqual(encoded_size("gguf_blocks_v1", numeric, (5, 3 * source.elements)),
                                 15 * source.nbytes)

    def test_incomplete_rows_and_wrong_layouts_rejected(self):
        for numeric in GGUF_FORMATS.values():
            for shape in ((256,), (2, 257), (1, 2, 256), (0, 256)):
                with self.subTest(format=numeric.name, shape=shape), self.assertRaises(ValueError):
                    encoded_size("gguf_blocks_v1", numeric, shape)
            with self.assertRaises(ValueError):
                encoded_size("row_split_k128_v1", numeric, (2, 256))
        with self.assertRaises(ValueError):
            encoded_size("gguf_blocks_v1", "bf16", (2, 256))

    def test_v3_roundtrip_original_blocks(self):
        with tempfile.TemporaryDirectory(prefix="infernix-gguf-artifact-") as temporary:
            path = Path(temporary) / "blocks.infernix"
            specs, payloads = [], {}
            for numeric in GGUF_FORMATS.values():
                shape = (3, 2 * numeric.block_elements)
                specs.append(TensorSpec(numeric.name, shape, numeric.name, "gguf_blocks_v1"))
                payloads[numeric.name] = bytes((index * 37 + 11) % 256
                                              for index in range(6 * numeric.block_bytes))
            with ArtifactWriter(path, specs, components={"text": {"config": {}}},
                                bindings={name: {"object": name} for name in payloads}) as writer:
                for name, payload in payloads.items():
                    writer.write_object(name, payload)
            with Artifact(path) as reader:
                for name, payload in payloads.items():
                    self.assertEqual(reader.read_object(name), payload)
            executable = os.environ.get("INFERNIX_GGUF_READER_TEST")
            if executable:
                subprocess.run([executable, str(path)], check=True)


if __name__ == "__main__":
    unittest.main()
