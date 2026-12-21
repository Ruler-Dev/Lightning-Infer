"""Independent Tekken reference: writes the vocabulary resource and encode vectors.

The pre-tokenizer here is one `regex` pattern and the BPE is the tiktoken algorithm over a
bytes->rank dict; the C++ tokenizer is a hand-written scanner. For GGUF input the pattern is this project's
reading of DwarfStar's Tekken scanner (ds4.c, bpe_tokenize_tiktoken with tekken=true), not a
copy of mistral-common's tekken.json: agreement shows the two implementations of that reading
agree, not that either equals Mistral's tokenizer.

For native input use the tokenizer file directly for the pattern and BPE ranks.

  python tests/models/mistral5/tekken_reference.py --tekken tekken.json --out-dir DIR
  python tests/models/mistral5/tekken_reference.py --gguf model.gguf --out-dir DIR [--text FILE ...]
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import struct
import sys
import unicodedata
from pathlib import Path

import regex

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.convert.sources.gguf_file import GGUFFile  # noqa: E402

U = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
L = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
PREFIX = r"[^\r\n\p{L}\p{N}]?"
PATTERN = regex.compile("|".join([
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
    PREFIX + U + "*" + L + "+",
    PREFIX + U + "+" + L + "*",
    r"\p{N}",
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"\s*[\r\n]+",
    r"\s+(?!\S)",
    r"\s+",
]))


def byte_decoder() -> dict[str, int]:
    out, extra = {}, 256
    for byte in range(256):
        if 0x21 <= byte <= 0x7E or 0xA1 <= byte <= 0xAC or byte >= 0xAE:
            out[chr(byte)] = byte
        else:
            out[chr(extra)] = byte
            extra += 1
    return out


def bpe(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    if piece in ranks:
        return [ranks[piece]]
    parts = [bytes([b]) for b in piece]
    while len(parts) > 1:
        best, index = None, None
        for i in range(len(parts) - 1):
            rank = ranks.get(parts[i] + parts[i + 1])
            if rank is not None and (best is None or rank < best):
                best, index = rank, i
        if index is None:
            break
        parts[index:index + 2] = [parts[index] + parts[index + 1]]
    return [ranks[part] for part in parts]


def cases(rng: random.Random, extra: list[str]) -> list[str]:
    fixed = [
        "", " ", "  ", "   x", "Hello, world!", "hello  world", "1234567", "12", "123", "1234",
        "a1234567b", "x 1000000 y", "٣٤٥٦٧", "HTTPServer", "camelCaseWord", "XMLHttpRequest",
        "ABC", "ABCd", "aBC", "ÀÉÎõü", "Ǆǅǆ", "日本語のテキスト", "한국어 텍스트", "שלום עולם",
        "naïve café", "e\u0301a\u0300", "\u0301x", "don't", "it's", "L'Aquila", "/path/to/file",
        "http://a.b/c?d=e&f=1", "a\n\nb", "a \n b", "a\r\n\tb", "\n", "\n\n\n", " \n", "x   \n   y",
        "   ", "a   ", "!!!", " !!!", "  !!!", "...\n", "://", "}\n\n", "a/b", "=/\n/", "🙂🙃", "a🙂b",
        "[INST] not special [/INST]", "<s></s>", "[TOOL_CALLS]name[ARGS]{}", "\t\tif (x == 1) {\n",
        "def f(x):\n    return x**2  # comment\n", "3.14159", "1,000,000", "0x1F", "v2.0.1", "a_b",
        "über ÜBER Über", "ΑΒΓαβγ", "Привет, мир", "١٢٣٤", "x²", "½", "Ⅻ", "a\u00a0b", "a\u2003 b",
        "\u200b", "\ufeffx", "A\u0308B", "ß", "İi", "ǅ", "ʰ", "ªº", "\x00", "\x1c\x1f", "\x85",
        "a\u2028b", "é" * 40, "=" * 300, " " * 50, "ab" * 200, "9" * 31,
    ]
    alphabet = ("abcdefgh ABCDEFGH 0123456789 \n\r\t.,;:/!?'\"()[]{}<>=-_+*#@&%$"
                "àèìòùÀÈ ßçñ ΑΒαβ дж ДЖ 日本 한 ש ع ٣ 🙂 \u0301\u00a0\u2003ǅʰ½²")
    for _ in range(3000):
        fixed.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 48))))
    for _ in range(1500):
        chars = []
        for _ in range(rng.randint(1, 24)):
            cp = rng.choice([rng.randint(0, 0x7F), rng.randint(0x80, 0x24FF), rng.randint(0x2500, 0xFFFF),
                             rng.randint(0x10000, 0x1FFFF)])
            # Only code points assigned in this Python's Unicode data: the scanner (utf8proc) and
            # the `regex` module carry different Unicode versions and differ on newer ones.
            if 0xD800 <= cp <= 0xDFFF or unicodedata.category(chr(cp)) == "Cn":
                continue
            chars.append(chr(cp))
        fixed.append("".join(chars))
    return fixed + extra


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gguf", type=Path)
    source.add_argument("--tekken", type=Path, help="Native tekken.json, using its own regex and byte ranks")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--text", type=Path, action="append", default=[])
    arguments = parser.parse_args()
    pattern = PATTERN
    if arguments.tekken:
        from tools.convert.mistral5_nano import tekken_vocabulary
        data = json.loads(arguments.tekken.read_text(encoding="utf-8"))
        pattern = regex.compile(data["config"]["pattern"])
        special = data["config"]["default_num_special_tokens"]
        tokens = [t["token_str"] for t in data["special_tokens"]]
        ranks = {base64.b64decode(t["token_bytes"]): special + t["rank"] for t in data["vocab"]}
        duplicates = len(data["vocab"]) - len(ranks)
        vocabulary = tekken_vocabulary(data)
        vocab_size = data["config"]["default_vocab_size"]
    else:
        kv = GGUFFile(arguments.gguf).kv
        tokens, special = kv["tokenizer.ggml.tokens"], kv["tokenizer.ggml.tekken_special_count"]
        decoder = byte_decoder()
        ranks, duplicates = {}, 0
        for index in range(special, len(tokens)):
            raw = bytes(decoder[char] for char in tokens[index])
            if raw in ranks:
                duplicates += 1
            else:
                ranks[raw] = index
        encoded = [token.encode("utf-8") for token in tokens]
        vocabulary = struct.pack("<I", len(encoded)) + b"".join(struct.pack("<I", len(t)) + t for t in encoded)
        vocab_size = len(tokens)
    missing_bytes = [b for b in range(256) if bytes([b]) not in ranks]
    arguments.out_dir.mkdir(parents=True, exist_ok=True)
    (arguments.out_dir / "tekken_vocabulary.bin").write_bytes(vocabulary)
    extra = []
    for path in arguments.text:
        text = path.read_text(encoding="utf-8")
        extra += [text[:20000]] + text[:20000].splitlines(keepends=True)[:400]
    vectors = []
    for text in cases(random.Random(5), extra):
        raw = text.encode("utf-8")
        cuts, ids = [], []
        for match in pattern.finditer(text):
            piece = match.group().encode("utf-8")
            cuts.append((cuts[-1] if cuts else 0) + len(piece))
            ids += bpe(piece, ranks)
        if (cuts[-1] if cuts else 0) != len(raw):
            raise SystemExit(f"the pattern does not cover {text!r}")
        vectors.append({"text": raw.hex(), "cuts": cuts, "ids": ids})
    (arguments.out_dir / "tekken_vectors.json").write_text(
        json.dumps({"special_count": special, "vocab_size": vocab_size, "vectors": vectors}),
        encoding="utf-8")
    print(json.dumps({"vocab": vocab_size, "special": special, "duplicate_byte_strings": duplicates,
                      "missing_single_bytes": missing_bytes, "vectors": len(vectors),
                      "tokens": sum(len(v["ids"]) for v in vectors),
                      "specials": {tokens[i]: i for i in range(40) if not tokens[i].startswith("<SPECIAL_")}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
