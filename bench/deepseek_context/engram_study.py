"""Offline DeepSeek 1214 IQ4_NL study. No conversion, inference or timing runs.

Sample one random row per equal-sized stratum. Errors use the stored model as
reference, before the embedding BF16 cast. Storage estimates assume 2 layers,
3 n-gram orders and 8 heads, cold independent requests and no speculation.
"""
import argparse
import json
import math
from pathlib import Path
import random
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from convert.sources.gguf_file import GGUFFile

TABLE = "per_layer_token_embd.weight"
ROW = 144
PAGE = 4096
MAX_ROWS = (1 << 20) // ROW
# IQ4_NL codebook from ggml-common.h. The oracle does not call a model decoder.
IQ4 = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def decode_iq4(raw):
    if len(raw) != ROW:
        raise ValueError("incomplete IQ4_NL row")
    values = []
    for scale, packed in struct.iter_unpack("<e16s", raw):
        if not math.isfinite(scale):
            raise ValueError("nonfinite IQ4_NL scale")
        for shift in (0, 4):
            values.extend(scale * IQ4[(b >> shift) & 15] for b in packed)
    return values


def requantize(values, bits):
    """Experimental symmetric mid-rise grid, one FP16 step per 32 values.

    Return reconstructed FP64 values from actual little-endian packed codes.
    Both bit widths use the same group size and absmax rule.
    """
    if bits not in (2, 3) or len(values) != 256:
        raise ValueError("expected 256 values and 2 or 3 bits")
    mask = (1 << bits) - 1
    result = []
    for start in range(0, 256, 32):
        group = values[start:start + 32]
        step, = struct.unpack("<e", struct.pack("<e", max(map(abs, group)) / mask))
        codes = 0
        if step:
            for i, x in enumerate(group):
                code = min(mask, max(0, round((x / step + mask) / 2)))
                codes |= code << (bits * i)
        block = struct.pack("<e", step) + codes.to_bytes(bits * 4, "little")
        step, = struct.unpack_from("<e", block)
        word = int.from_bytes(block[2:], "little")
        for _ in range(32):
            result.append(step * (2 * (word & mask) - mask))
            word >>= bits
    return result


def analyze(path, rows, seed):
    if not 1 <= rows <= MAX_ROWS:
        raise ValueError(f"rows must be 1..{MAX_ROWS} (1 MiB limit)")
    source = GGUFFile(path)
    info = source.tensors.get(TABLE)
    if not info or info.type_id != 20 or len(info.shape) != 2 or info.shape[1] != 256:
        raise ValueError(f"expected IQ4_NL {TABLE} with width 256")
    count = info.shape[0]
    if rows > count:
        raise ValueError("sample exceeds table")
    offset = source.data_offset + info.offset
    rng = random.Random(seed)
    norm = 0.
    errors = {"2": [], "3": []}
    maxima = {"2": 0., "3": 0.}
    with source.path.open("rb", buffering=0) as f:
        for i in range(rows):
            index = rng.randrange(i * count // rows, (i + 1) * count // rows)
            f.seek(offset + index * ROW)
            reference = decode_iq4(f.read(ROW))
            norm += math.fsum(x * x for x in reference)
            for key, samples in errors.items():
                actual = requantize(reference, int(key))
                delta = [x - y for x, y in zip(reference, actual, strict=True)]
                samples.append(math.fsum(d * d for d in delta))
                maxima[key] = max(maxima[key], max(map(abs, delta)))
    metrics = {}
    for key, samples in errors.items():
        total = math.fsum(samples)
        metrics[key] = dict(relative_l2=math.sqrt(total / norm) if norm else None,
                            rmse=math.sqrt(total / (rows * 256)), max_abs=maxima[key])
    return dict(table_rows=count, offset=offset, sample_rows=rows, sample_bytes=rows * ROW,
                seed=seed, reference="stored IQ4_NL decoded in FP64 before BF16 cast",
                candidate="32 values per absmax FP16 step, symmetric odd levels",
                sample_errors=metrics)


def estimate(rows, offset, cache_bytes, target_tps, coverage, bundles):
    """Cold demand model. An adjacent straddle is one request for two pages."""
    if cache_bytes < 0 or target_tps <= 0 or bundles < 0 or any(not 0 <= f <= 1 for f in coverage):
        raise ValueError("invalid cache size, rate, bundle count or coverage")
    period = PAGE // math.gcd(PAGE, ROW)
    crossings = sum((offset + i * ROW) % PAGE + ROW > PAGE for i in range(period))
    pages = 48 * (1 + crossings / period)
    scenarios = []
    for fraction in coverage:
        reads = 6 * fraction + 48 * (1 - fraction)
        scenarios.append(dict(assumed_coverage=fraction, reads_per_token=reads,
                              read_iops=reads * target_tps,
                              pages_per_token=6 * fraction + pages * (1 - fraction)))
    result = dict(target_tokens_per_second=target_tps, row_cache_bytes=cache_bytes,
                  assumptions="48 cold unrelated row misses, 4096-byte pages, no speculative reads",
                  bundles=dict(layout="8 original rows per group, 3 groups per aligned page",
                               fallback="original IQ4_NL, in-memory directory, no negative disk probes",
                               stored_groups=bundles, extra_bytes_excluding_index=((bundles + 2) // 3) * PAGE,
                               coverage_model="hypothetical request share, independent of stored count",
                               scenarios=scenarios))
    for name, size in (("iq4", ROW), ("3", 112), ("2", 80)):
        per_page = PAGE // size
        # The candidates restart packing at each page. The source is contiguous.
        original = name == "iq4"
        storage = rows * size if original else (rows + per_page - 1) // per_page * PAGE
        entries = cache_bytes // (size + 16)
        result[name] = dict(row_bytes=size, table_bytes_excluding_header=storage,
                            layout="contiguous" if original else "page aligned groups",
                            cache_rows=entries if entries < 4 else entries // 4 * 4,
                            reads_per_token=48, read_iops=48 * target_tps,
                            pages_per_token=pages if original else 48)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("--rows", type=int, default=128, help=f"sample size, max {MAX_ROWS}")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--cache-bytes", type=int, default=478150400, help="includes 16 B per entry")
    parser.add_argument("--target-tps", type=int, default=200)
    parser.add_argument("--coverage", nargs="+", type=float, default=[0, .25, .5, .75, 1],
                        help="assumed fraction of requested eight-row groups available on disk")
    parser.add_argument("--bundles", type=int, default=1000000,
                        help="hypothetical stored eight-row groups, for capacity only")
    args = parser.parse_args()
    try:
        sample = analyze(args.shard, args.rows, args.seed)
        costs = estimate(sample["table_rows"], sample["offset"], args.cache_bytes,
                         args.target_tps, args.coverage, args.bundles)
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps({"measured_sample": sample, "theoretical_cold_io": costs},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
