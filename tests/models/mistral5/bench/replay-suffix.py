"""Replay causal history proposals on complete, already generated replies.

No model calls. Each target pass contributes a greedy bonus token even
when no proposal matches. The rate assumes a wide pass costs exactly
one serial step, ignoring lookup, verification overhead and rollback.
"""
import argparse
import json
from pathlib import Path


def replay(turns, minimum, width):
    # Index only committed spans within a reply, keeping the latest occurrence.
    index = {}
    passes = accepted = proposed = 0
    lengths = [k for k in (16, 12, 8, 6, 4, 3, 2, 1) if k >= minimum]
    for turn, ids in enumerate(turns):
        pos = 0
        while pos < len(ids):
            limit = min(width - 1, 127 - pos % 128)
            draft = ()
            if limit:
                for k in lengths:
                    if k > pos:
                        continue
                    source = index.get(ids[pos-k:pos])
                    if source is not None:
                        origin, start = source
                        seq = turns[origin]
                        # Do not read ahead in this reply, even for overlaps.
                        end = pos if origin == turn else len(seq) - 1
                        draft = seq[start:min(start + limit, end)]
                        if draft:
                            break
            proposed += len(draft)
            hits = 0
            for token in draft:
                if pos + hits >= len(ids) - 1 or token != ids[pos + hits]:
                    break
                hits += 1
            accepted += hits
            passes += 1
            for j in range(pos, pos + hits + 1):
                for k in lengths:
                    if k <= j:
                        index[ids[j-k:j]] = (turn, j)
            pos += hits + 1
    assert passes + accepted == sum(map(len, turns))
    return passes, accepted, proposed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial", type=Path)
    args = parser.parse_args()
    records = [json.loads(line) for line in args.serial.read_text(encoding="utf-8").splitlines()
               if line.startswith("{") and line.endswith("}")]
    rows = [r for r in records if "tokens" in r]
    if not rows or any(r["mode"] != "serial" or not r["eos"] for r in rows):
        parser.error("requires serial replies with EOS")
    turns = [tuple(r["ids"]) for r in rows]
    n = sum(map(len, turns))
    seconds = sum(r["seconds"] for r in rows)
    warm = sum(r.get("warm_s", 0) for r in records)
    print("width min_suffix passes accepted proposed tokens/pass ideal_tok/s")
    for width in (2, 3, 4, 6, 8, 16):
        for minimum in (1, 2, 3, 4, 6, 8):
            count, hits, guesses = replay(turns, minimum, width)
            print(width, minimum, count, hits, guesses, round(n/count, 3),
                  round(n / (seconds * count / n + warm), 3))


if __name__ == "__main__":
    main()
