"""Compare control and lending runs of one workload, one process per run.

Reads the profile's --output JSONL and its stderr, including the cumulative deepseek_kv_tails
records of each segment. A run whose telemetry does not prove that lent experts were used, or
does not cover the whole run, is "incomplete", never "passed".
Exit code: 0 passed, 1 failed or unusable input, 2 incomplete.
"""

import argparse
import json
from pathlib import Path
from statistics import median

BOUNDARY = "resident_decode_boundary "
PREFILL = "deepseek_prefill_em "
TAILS = "deepseek_kv_tails "
TAIL_COUNTERS = ("hits", "uploads", "upload_bytes", "upload_s", "retired", "fence_s")
MAX_PREFILL_LOSS = 2.0  # percent, from the approved spec


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_stderr(text):
    """Prefill records by turn, and (last turn begun, turn still running, record) of each
    deepseek_kv_tails line. The last turn begun is -1 during startup."""
    chunks, tails, current, complete, begun = {}, [], None, False, -1
    for line in text.splitlines():
        if line.startswith(BOUNDARY):
            event = json.loads(line[len(BOUNDARY):])
            if event["event"] == "turn_begin":
                begun = event["turn"]
                current = chunks.setdefault(begun, [])
            elif event["event"] == "turn_end":
                current = None
            elif event["event"] == "complete":
                complete = True
        elif line.startswith(PREFILL) and current is not None:
            current.append(fields(line))
        elif line.startswith(TAILS):
            tails.append((begun, current is not None, fields(line)))
    require(complete, "stderr is truncated: no complete marker")
    return chunks, tails


def fields(line):
    return dict(field.split("=", 1) for field in line.split()[1:])


def tail_evidence(tails, turns, segments):
    """Per-segment lending counters of one run, and what they leave unproven.

    A slot the KV cache took back is never lent again, so a segment's counters are final once
    nothing is lendable or once a record follows the last turn. An empty but lendable slot may be
    filled again. Growth takes slots back without printing a record.
    """
    by_segment, gaps = {}, []
    for begun, running, raw in tails:
        require(raw["cumulative"] == "1", "deepseek_kv_tails: expected cumulative=1")
        record = {key: int(raw[key]) for key in ("segment", "device", "position", "slots",
                                                 "lendable", "resident")}
        record.update({key: (float if key.endswith("_s") else int)(raw[key])
                       for key in TAIL_COUNTERS})
        record.update(phase=raw["phase"], begun=begun, running=running)
        by_segment.setdefault(record["segment"], []).append(record)
    require(all(0 <= segment < segments for segment in by_segment), "unknown KV tail segment")
    report = []
    for segment in range(segments):
        records = by_segment.get(segment)
        if not records:
            gaps.append(f"segment {segment}: no KV tail telemetry")
            continue
        for old, new in zip(records, records[1:]):
            require(old["device"] == new["device"], f"segment {segment}: device changed")
            require(all(new[key] >= old[key] for key in TAIL_COUNTERS),
                    f"segment {segment}: cumulative counters decreased")
            require(old["slots"] == new["slots"] and new["lendable"] <= old["lendable"],
                    f"segment {segment}: retired slots were lent again")
        require(all(r["resident"] <= r["lendable"] <= r["slots"] for r in records),
                f"segment {segment}: inconsistent slot counts")
        last = records[-1]
        startup = [r for r in records if r["begun"] < 0]
        filled = max((r["resident"] for r in startup), default=0)
        final = last["lendable"] == 0 or (last["begun"] == len(turns) - 1 and not last["running"])
        hits = last["hits"] - (startup[-1]["hits"] if startup else 0)
        second = next((r for r in records if r["begun"] >= 1), last)
        empty = next((r for r in records if r["lendable"] == 0), None)
        if not startup:
            gaps.append(f"segment {segment}: no startup record")
        elif not last["uploads"]:
            gaps.append(f"segment {segment}: no expert was lent")
        elif not hits:
            gaps.append(f"segment {segment}: no recorded hits during the turns")
        elif len(turns) > 1 and last["hits"] == second["hits"]:
            gaps.append(f"segment {segment}: no recorded hits after the first turn")
        if not final:
            gaps.append(f"segment {segment}: no final record, {last['lendable']} slots were "
                        "still lendable at the last one")
        report.append({"segment": segment, "device": last["device"], "startup_resident": filled,
                       "turn_hits": hits, "final": final,
                       "all_retired_at": empty and {"phase": empty["phase"], "turn":
                           turns[empty["begun"]]["name"] if empty["begun"] >= 0 else "startup"},
                       "last": {key: last[key] for key in
                                ("phase", "position", "slots", "lendable", "resident",
                                 *TAIL_COUNTERS)}})
    return report, gaps


def load_run(results, stderr, workload):
    """Returns (engine settings, turns, failures, KV tail records); raises ValueError on unusable input."""
    records = [json.loads(line) for line in results.splitlines() if line.strip()]
    require(records and records[-1]["event"] == "summary", "results are truncated: no summary")
    summary = records[-1]
    require(not summary["dry_run"], "dry-run timings are fabricated")
    require(summary["passes"] == 1, "one pass per process: retired slots are not lent again")
    ready = next((r for r in records if r["event"] == "engine_ready"), None)
    require(ready is not None, "missing engine_ready")
    turns = [r for r in records if r["event"] == "turn"]
    require([t["name"] for t in turns] == [t["name"] for t in workload],
            "turns differ from the workload")
    chunks, tails = parse_stderr(stderr)
    failures = [] if summary["gate"] == "PASS" else ["harness gate failed"]
    for turn in turns:
        name, rows = turn["name"], chunks.get(turn["turn"], [])
        require(sum(int(row["columns"]) for row in rows) == turn["computed_prefill_tokens"],
                f"{name}: prefill records do not cover the computed tokens")
        require(turn["computed_prefill_tokens"] > 0 and turn["prefill_wall_seconds"] > 0,
                f"{name}: no prefill measurement")
        for field, label in (("cpu_experts", "CPU"), ("source_experts", "SSD")):
            count = sum(int(row[field]) for row in rows)
            if count:
                failures.append(f"{name}: {count} {label} experts in prefill")
    engine = {key: ready[key] for key in ("devices", "layer_split", "max_context")}
    return engine, turns, failures, tails


def ids(turns):
    return [turn["generated_ids"] for turn in turns]


def first_difference(left, right):
    for a, b in zip(left, right, strict=True):
        if a["generated_ids"] != b["generated_ids"]:
            x, y = a["generated_ids"], b["generated_ids"]
            offset = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
            return {"turn": a["name"], "output_offset": offset}
    return None


def total_rate(turns, tokens, seconds):
    elapsed = sum(turn[seconds] for turn in turns)
    return sum(turn[tokens] for turn in turns) / elapsed if elapsed > 0 else None


def percent(new, old):
    return 100 * (new / old - 1)


def compare(control, lending, tokens, seconds):
    a = [total_rate(run, tokens, seconds) for run in control]
    b = [total_rate(run, tokens, seconds) for run in lending]
    if None in a + b or 0 in a:
        return None
    return {"control_tok_s": a, "lending_tok_s": b,
            "median_change_percent": percent(median(b), median(a)),
            "control_spread_percent":
                100 * (max(a) - min(a)) / median(a) if len(a) > 1 else None}


def analyze(workload, control, lending, profile):
    """control and lending are lists of (results text, stderr text)."""
    require(control and lending, "need at least one run per arm")
    runs = {arm: [load_run(*texts, workload) for texts in texts_of]
            for arm, texts_of in (("control", control), ("lending", lending))}
    loaded = runs["control"] + runs["lending"]
    require(all(run[0] == loaded[0][0] for run in loaded), "engine settings differ between runs")
    failures = [f"{arm} run {i}: {failure}" for arm, items in runs.items()
                for i, item in enumerate(items) for failure in item[2]]
    a, b = ([item[1] for item in runs[arm]] for arm in ("control", "lending"))
    for arm, items in (("control", a), ("lending", b)):
        if any(ids(item) != ids(items[0]) for item in items):
            failures.append(f"{arm}: output IDs are not reproducible")
    difference = first_difference(a[0], b[0])
    if difference and profile == "exact":
        failures.append(f"output IDs differ between arms: {difference}")
    failures += [f"control run {i}: experts were lent" for i, item in enumerate(runs["control"])
                 if item[3]]
    lending_runs, gaps = [], []
    for i, item in enumerate(runs["lending"]):
        segments, missing = tail_evidence(item[3], item[1], len(item[0]["devices"]))
        lending_runs.append(segments)
        gaps += [f"lending run {i}: {gap}" for gap in missing]
    proven = not gaps

    report = {"profile": profile, "engine": loaded[0][0], "first_id_difference": difference,
              "lending_runs": lending_runs}
    frozen = not any(turn.get("append_previous") for turn in workload)
    same_ids = all(ids(item) == ids(a[0]) for item in a + b)
    work = [[(t["prompt_tokens"], t["reused_tokens"], t["computed_prefill_tokens"])
             for t in item] for item in a + b]
    if not (frozen or same_ids):
        report["performance"] = "not comparable: outputs changed later prompts; freeze the workload"
    elif any(item != work[0] for item in work):
        report["performance"] = "not comparable: prefix reuse or prompt length differs"
    else:
        prefill = compare(a, b, "computed_prefill_tokens", "prefill_wall_seconds")
        decode = compare(a, b, "decode_token_intervals", "decode_wall_seconds")
        repeated = len(a) > 1 and len(b) > 1
        if not repeated:
            gaps.append("speed needs at least two runs per arm")
        if repeated and prefill["median_change_percent"] < -MAX_PREFILL_LOSS:
            failures.append(f"prefill is more than {MAX_PREFILL_LOSS:g}% slower")
        rows = []
        for index, turn in enumerate(a[0]):
            change = compare([[item[index]] for item in a], [[item[index]] for item in b],
                             "decode_token_intervals", "decode_wall_seconds")
            rows.append({"turn": turn["name"], "prompt_tokens": turn["prompt_tokens"],
                         "decode": change})
        measured = [row for row in rows if row["decode"]]
        report["performance"] = {
            "prefill": prefill, "decode": decode, "turns": rows,
            "worst_decode_turn": min(measured, default=None,
                                     key=lambda row: row["decode"]["median_change_percent"]),
            "decode_gain_exceeds_control_spread":
                decode["median_change_percent"] > decode["control_spread_percent"]
                if repeated and decode and proven else None}
    if isinstance(report["performance"], str):
        gaps.append(report["performance"])
    report["failures"], report["incomplete"] = failures, gaps
    report["status"] = "failed" if failures else "incomplete" if gaps else "passed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workload", type=Path)
    for arm in ("control", "lending"):
        parser.add_argument(f"--{arm}", type=Path, nargs=2, action="append", required=True,
                            metavar=("RESULTS", "STDERR"), help="repeat once per run")
    parser.add_argument("--profile", choices=("exact", "fast"), required=True)
    args = parser.parse_args()
    paths = [tuple(p.resolve() for p in pair) for pair in args.control + args.lending]
    if len({p for pair in paths for p in pair}) != 2 * len(paths):
        parser.error("every run needs its own results and stderr files")

    def texts(pairs):
        return [tuple(path.read_text(encoding="utf-8", errors="replace") for path in pair)
                for pair in pairs]
    try:
        workload = json.loads(args.workload.read_text(encoding="utf-8"))["turns"]
        report = analyze(workload, texts(args.control), texts(args.lending), args.profile)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"error: {error!r}") from error
    print(json.dumps(report, indent=2))
    raise SystemExit({"passed": 0, "failed": 1, "incomplete": 2}[report["status"]])


if __name__ == "__main__":
    main()
