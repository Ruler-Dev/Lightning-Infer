"""Validate a cold-prefix DeepSeek expert-major prefill sweep."""

import argparse
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("stderr", type=Path)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--generated", type=int, default=32)
    parser.add_argument("--turns", type=int, default=1, help="independent prompts per pass")
    args = parser.parse_args()
    require(args.turns > 0, "positive turn count required")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    require(plan.get("gate", "prime") == "prime" and plan["prefix_cache"] == "clear",
            "require prime gate and cleared prefix")
    order = [plan["prime"], *plan["order"]]
    records = [json.loads(line) for line in args.results.read_text(encoding="utf-8").splitlines()]
    require(records and records[-1]["event"] == "summary" and not records[-1]["dry_run"]
            and records[-1]["gate"] == "PASS", "missing successful live summary")
    turns = [r for r in records if r["event"] == "turn"]
    require(len(turns) == len(order) * args.turns, "unexpected number of turns")
    groups = []
    complete = False
    passes = 0
    active = False
    for line in args.stderr.read_text(encoding="utf-8").splitlines():
        if line.startswith("resident_decode_boundary "):
            boundary = json.loads(line.split(" ", 1)[1])
            if boundary["event"] == "pass_begin":
                require(not active and len(groups) == passes * args.turns, "incomplete previous pass")
                i = passes
                require(i < len(order) and boundary["pass"] == i and boundary["variant"] == order[i],
                        "unexpected pass boundary")
                passes += 1
            elif boundary["event"] in ("turn_begin", "turn_end"):
                starting = boundary["event"] == "turn_begin"
                index = len(groups) if starting else len(groups) - 1
                require(active != starting and boundary["pass"] == passes - 1 == index // args.turns
                        and boundary["turn"] == index % args.turns, "unexpected turn boundary")
                active = starting
                if starting:
                    groups.append([])
            elif boundary["event"] == "complete":
                complete = boundary["gate"] == "PASS"
        elif line.startswith("deepseek_prefill_em "):
            require(active, "missing turn boundary")
            groups[-1].append(dict(field.split("=", 1) for field in line.split()[1:] if "=" in field))
    require(complete and not active and passes == len(order) and len(groups) == len(turns), "incomplete profile")
    for index, (turn, chunks) in enumerate(zip(turns, groups, strict=True)):
        i, j = divmod(index, args.turns)
        name = order[i]
        require(turn["name"] == turns[j]["name"], f"wrong prompt at pass {i} turn {j}")
        require(turn["pass"] == i and turn["variant"] == name and not turn["warmup"]
                and turn["prompt_tokens"] == turn["computed_prefill_tokens"] == args.tokens
                and turn["reused_tokens"] == 0, f"invalid workload at pass {i}")
        require(len(turn["generated_ids"]) == args.generated
                and turn["generated_ids"] == turns[j]["generated_ids"]
                and (not i or turn["canonical_match"] is True), f"ID mismatch at pass {i}")
        sizes = [int(c["columns"]) for c in chunks]
        require(sum(sizes) == args.tokens and all(n > 0 for n in sizes), f"incomplete chunks at pass {i}")
        require(all(int(c["cpu_rows"]) == int(c["cpu_experts"]) == int(c["source_experts"]) == 0
                    for c in chunks), f"CPU or storage fallback at pass {i}")
        seconds = turn["prefill_wall_seconds"]
        require(seconds > 0, "invalid elapsed time")
        print(i, name if args.turns == 1 else turn["name"] + "/" + name, round(args.tokens / seconds, 2), "tok/s", sizes)


if __name__ == "__main__":
    main()
