"""Extract one local Nano expert for test_nano_nvfp4 without converting the bytes."""
import argparse
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.convert.mistral5_nano import expert_matrix
from tools.convert.sources.safetensors import SafetensorsSource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prefix", default="mtp_layers.0.experts.103")
    args = parser.parse_args()
    index = args.root / "consolidated.safetensors.index.json"
    if not index.is_file():
        raise FileNotFoundError(index)
    payload = bytearray()
    with SafetensorsSource(index) as source:
        for part, rows, columns in (("w1", 4096, 768), ("w2", 768, 4096)):
            matrix = expert_matrix(source, f"{args.prefix}.{part}", rows, columns)
            payload.extend(struct.pack("<4sII", part.encode("ascii"), rows, columns))
            for tensor in (matrix.packed, matrix.scales, matrix.multiplier):
                with tensor.file.open("rb") as stream:
                    stream.seek(tensor.offset)
                    data = stream.read(tensor.bytes)
                    if len(data) != tensor.bytes:
                        raise ValueError(f"{tensor.file}: truncated expert")
                    payload.extend(data)
    with args.output.open("xb") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
