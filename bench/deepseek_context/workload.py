"""Build token-ID conversations for the DeepSeek V4.1 resident decode profile.

build   slices one long single-turn prompt into a growing multi-turn conversation.
freeze  replaces "append the previous output" by the outputs of one recorded run, so that
        runs whose outputs differ still receive identical prompts.
"""

import argparse
import json
from pathlib import Path

USER = 128803  # DeepSeek V4.1 user marker, as in the existing 1214 ID fixtures
EOS = 1
IDS_KIND = "deepseek-v41-bench-ids-v1"


def ids_hash(ids):
    """FNV-1a 64 over little-endian int32 IDs, as printed by the profile's --ids-out."""
    value = 14695981039346656037
    for token in ids:
        for byte in token.to_bytes(4, "little"):
            value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def build(source, targets, turns_per_target, max_new):
    """Turn k ends at or below its context target, counting its whole output budget."""
    if not targets or targets != sorted(set(targets)) or targets[0] <= 0:
        raise ValueError("targets must be positive and strictly increasing")
    if turns_per_target < 1 or not 1 <= max_new <= 4096:
        raise ValueError("need turns_per_target >= 1 and max_new in 1..4096")
    if source.count(USER) != 1 or len(source) < source.index(USER) + 4:
        raise ValueError("source must be one prompt with exactly one user message")
    start = source.index(USER) + 1
    head, body, tail = source[:start], source[start:-2], source[-2:]
    turns, used, offset, previous = [], 0, 0, 0
    for target in targets:
        for step in range(1, turns_per_target + 1):
            end = previous + (target - previous) * step // turns_per_target
            prefix = [USER] if turns else head
            close = 1 if turns else 0
            size = end - used - close - len(prefix) - len(tail) - max_new
            if size < 1:
                raise ValueError(f"target {target}: turns too small for max_new={max_new}")
            if offset + size > len(body):
                raise ValueError(f"target {target}: source prompt is too short")
            turn = {"name": f"c{target:07d}-t{step}", "max_tokens": max_new,
                    "prompt_ids": prefix + body[offset:offset + size] + tail}
            if turns:
                turn.update(append_previous=True, close_previous_with=EOS)
            turns.append(turn)
            offset += size
            used = end
        previous = target
    return turns


def freeze(turns, recorded):
    if recorded.get("kind") != IDS_KIND:
        raise ValueError(f"recorded IDs kind must be {IDS_KIND}")
    outputs = {turn["name"]: turn for turn in recorded["turns"]}
    if len(outputs) != len(turns) or any(turn["name"] not in outputs for turn in turns):
        raise ValueError("recorded IDs do not cover exactly this workload")
    frozen, history = [], []
    for turn in turns:
        prompt = []
        if turn.get("append_previous"):
            prompt = list(history)
            close = turn.get("close_previous_with")
            if close is not None and prompt[-1:] != [close]:
                prompt.append(close)
        prompt += turn["prompt_ids"]
        output = outputs[turn["name"]]
        if ids_hash(prompt) != output["prompt_hash"]:
            raise ValueError(f"{turn['name']}: recorded run used another prompt")
        frozen.append({"name": turn["name"], "max_tokens": turn["max_tokens"],
                       "prompt_ids": prompt})
        history = prompt + output["generated_ids"]
    return frozen


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("source", type=Path, help="single-turn ID conversation, e.g. long32k-ids.json")
    make.add_argument("output", type=Path)
    make.add_argument("--targets", type=int, nargs="+", default=[2048, 8192, 16384, 32768])
    make.add_argument("--turns-per-target", type=int, default=4)
    make.add_argument("--max-new", type=int, default=128)
    fix = commands.add_parser("freeze")
    fix.add_argument("workload", type=Path)
    fix.add_argument("ids", type=Path, help="--ids-out file of one run of that workload")
    fix.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "build":
            source = read(args.source)["turns"]
            if len(source) != 1:
                raise ValueError("source must have exactly one turn")
            turns = build(source[0]["prompt_ids"], args.targets, args.turns_per_target, args.max_new)
        else:
            turns = freeze(read(args.workload)["turns"], read(args.ids))
        with args.output.open("x", encoding="utf-8") as stream:  # never overwrite
            json.dump({"turns": turns}, stream)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"error: {error}") from error
    print(f"{len(turns)} turns written to {args.output}")


if __name__ == "__main__":
    main()
