"""Read the policy benchmark stdout. Verify complete trials and produce a tidy CSV and summary."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median, geometric_mean

NAMES = "serial paired gated hybrid prompt suffix ucb savings recycle calibrated hybridgate".split()


def read(path, partial=False):
    data = {}
    prompt = None
    checked = []
    summaries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("serial ") and " ids " in line:
            filename, ids = line[7:].split(" ids ")
            prompt = Path(filename).stem
            if prompt in data:
                raise ValueError("duplicate " + prompt)
            data[prompt] = {"ids": list(map(int, ids.split())), "trials": defaultdict(list)}
        elif re.match(r"[a-z]+ run [0-9]+ steps ", line):
            fields = line.split()
            mode = fields[0]
            key = data[prompt]
            runs = key["trials"][mode]
            if mode not in NAMES or int(fields[2]) != len(runs)+1 or len(key["ids"]) != int(fields[4]):
                raise ValueError(line)
            trial = {"prompt": prompt, "mode": mode, "run": int(fields[2]), "steps": int(fields[4]),
                     "rate": float(fields[6]), "seconds": float(fields[9])}
            if abs(trial["steps"]/trial["seconds"] - trial["rate"]) > 0.001:
                raise ValueError("timing mismatch " + line)
            for k in ("cpu", "join", "router", "draft", "verify", "skipped"):
                trial[k] = float(fields[fields.index(k)+1]) if k in fields else 0
            for k in ("lookup", "accepted"):
                trial[k+"_hits"], trial[k+"_total"] = map(int, fields[fields.index(k)+1].split("/")) if k in fields else (0,0)
            runs.append(trial)
        elif line.startswith("PASS greedy IDs equal "):
            if prompt not in line:
                raise ValueError(line)
            summaries.append(prompt)
            for name in NAMES:
                values = [t["rate"] for t in data[prompt]["trials"][name]]
                if len(values) != 5 or abs(median(values) - float(line.split(" "+name+" ")[1].split()[0])) > .001:
                    raise ValueError(name)
        elif line.startswith("bitwise audit"):
            if line != "bitwise audit rejected 1 accepted 1 continuation 1":
                raise ValueError(line)
            checked.append(prompt)
    if not partial:
        if checked != summaries or checked != list(data) or len(checked) != 3:
            raise ValueError("missing prompt or audit")
        if "FAIL" in path.with_suffix(".err").read_text(encoding="utf-8"):
            raise ValueError("failure in stderr")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    data = read(args.log, args.partial)
    rows = [r for p in data.values() for trials in p["trials"].values() for r in trials]
    print(len(rows), "trials")
    if not rows:
        return
    table = {}
    for mode in NAMES:
        rates = {}
        for key, block in data.items():
            runs = block["trials"].get(mode, [])
            if runs:
                rates[key] = median(t["rate"] for t in runs)
        if rates:
            ratio = geometric_mean(r/table["serial"]["rates"][k] for k,r in rates.items()) if mode != "serial" else 1
            table[mode] = {"rates": rates, "relative": ratio}
            print(mode, *(f"{r:.3f}" for r in rates.values()), f"{ratio:.3f}x")
    if not args.partial:
        with args.log.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        args.log.with_suffix(".summary.json").write_text(json.dumps(table, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
