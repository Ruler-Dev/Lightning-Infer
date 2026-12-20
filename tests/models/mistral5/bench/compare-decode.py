"""Compare complete Mistral 5 decode runs on e1 and e2, reading the runner's stderr and stdout."""
import argparse
import re
from collections import defaultdict
from pathlib import Path
from statistics import median


def read_log(path):
    trials = defaultdict(list)
    summaries = []
    for line in path.read_text().splitlines():
        if line.startswith("FAIL") or "greedy IDs DIFFER" in line:
            raise ValueError(f"{path}: {line}")
        trial = re.match(r"decode (?:mode (\d+) )?run (\d+): (\d+) steps .*?, ([\d.]+) tok/s, swaps (\d+)", line)
        if trial:
            mode, run, steps, rate, swaps = trial.groups()
            rows = trials[int(mode or 0)]
            if int(run) != len(rows) + 1 or int(steps) != 24:
                raise ValueError(f"{path}: unexpected trial or length: {line}")
            rows.append((float(rate), int(swaps)))
        summary = re.match(r"decode (?:mode (\d+) )?median over (\d+) runs: ([\d.]+) tok/s, greedy IDs equal", line)
        if summary:
            mode, count, rate = summary.groups()
            mode = int(mode or 0)
            rows = trials.pop(mode, [])
            if len(rows) != int(count) or len(rows) < 5:
                raise ValueError(f"{path}: missing trials for mode {mode}")
            speeds, swaps = zip(*rows)
            if abs(median(speeds) - float(rate)) > 0.001:
                raise ValueError(f"{path}: median mismatch for mode {mode}")
            summaries.append((mode, median(speeds), min(speeds), max(speeds), sum(swaps)))
    modes = [row[0] for row in summaries]
    n = len(set(modes))
    if trials or not n or len(modes) != 2 * n or modes[:n] != modes[n:]:
        raise ValueError(f"{path}: expected two prompts with the same modes")
    return summaries[:n], summaries[n:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path, help="first .err log and first mode are the baseline")
    logs = parser.parse_args().logs
    reference = logs[0].with_suffix(".out").read_bytes()
    if not reference:
        raise ValueError("empty baseline output")
    baseline = {}
    print("log prompt mode median_tok_s min max change_pct swaps")
    for path in logs:
        if path.with_suffix(".out").read_bytes() != reference:
            raise ValueError(f"{path}: generated output differs from {logs[0]}")
        for prompt, group in zip(("e1", "e2"), read_log(path)):
            for mode, speed, low, high, swaps in group:
                base = baseline.setdefault(prompt, speed)
                print(path.stem, prompt, mode, f"{speed:.3f} {low:.3f} {high:.3f} {100*(speed/base-1):+.2f}", swaps)


if __name__ == "__main__":
    main()
