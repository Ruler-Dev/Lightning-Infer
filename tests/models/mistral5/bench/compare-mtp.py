"""Check MTP logs for comparable token streams, complete trials and median timings."""
from pathlib import Path
from statistics import median
import argparse
import re


def compare(paths):
    reference = {}
    for path in paths:
        print(path.name)
        summary = {}
        audits = 0
        prompt = None
        counts = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("serial ") and " ids " in line:
                if prompt is not None:
                    raise ValueError(f"{path} lacks summary for {prompt}")
                prompt, tokens = line[7:].split(" ids ")
                tokens = list(map(int, tokens.split()))
                if reference.setdefault(prompt, tokens) != tokens:
                    raise ValueError(f"{path} differs from earlier IDs at {prompt}")
                counts = {}
            elif re.match(r"(serial|paired|gated|spin|hybrid|prompt|suffix|ucb|savings|recycle|calibrated|hybridgate) run ", line):
                fields = line.split()
                kind = fields[0]
                trials = counts.setdefault(kind, [])
                if not prompt or int(fields[2]) != len(trials) + 1 or int(fields[4]) != len(tokens):
                    raise ValueError(f"Unexpected trial {line}")
                data = {"tok/s": float(fields[6])}
                for key in ("draft", "verify", "cpu", "join", "router", "skipped"):
                    if key in fields:
                        data[key] = float(fields[fields.index(key) + 1])
                trials.append(data)
            elif line.startswith("PASS greedy IDs equal "):
                if not prompt or prompt not in line or prompt in summary:
                    raise ValueError(f"Unexpected result {line}")
                if not {"serial", "paired"} <= counts.keys() or len(set(map(len, counts.values()))) != 1:
                    raise ValueError("Missing or unequal trial counts")
                for name, rows in counts.items():
                    if len(rows) < 5:
                        raise ValueError("At least five trials required")
                    values = {key: median(r[key] for r in rows) for key in rows[0] if all(key in r for r in rows)}
                    rate = float(line.split(" " + name + " ")[1].split()[0])
                    if abs(rate - values["tok/s"]) > 0.001:
                        raise ValueError("Inconsistent median")
                    print(Path(prompt).name, name, len(rows), " ".join(f"{k}={v:.3f}" for k,v in values.items()))
                summary[prompt] = counts
                prompt = None
            elif line.startswith("bitwise audit"):
                if line != "bitwise audit rejected 1 accepted 1 continuation 1":
                    raise ValueError(line)
                audits += 1
            elif line.startswith("chain "):
                print(line)
        if prompt or not summary or summary.keys() != reference.keys() or audits not in (0, len(summary)):
            raise ValueError(f"Incomplete run {path}")
        err = path.with_suffix(".err")
        if err.exists() and "FAIL" in err.read_text(encoding="utf-8"):
            raise ValueError(f"Failure recorded in {err}")
        print("bitwise audits", audits, "of", len(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    compare(parser.parse_args().logs)
