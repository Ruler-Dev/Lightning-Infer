"""Compare 128-token windows. Pair by turn and consecutive seven-window cycle."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

def read(path):
    cycles = defaultdict(dict)
    for line in path.read_text().splitlines():
        if not line.startswith("turn ") or " fence " not in line:
            continue
        fields=line.split()
        record=dict(zip(fields[::2],fields[1::2]))
        key=(int(record["turn"]), (int(record["at"])//128-1)//7)
        mode=int(record["fence"])
        if mode in cycles[key]:
            raise ValueError(f"duplicate fence {mode} at {key}")
        cycles[key][mode]={k:float(record[k]) for k in ("tps","fence_ms","router_ms","cpu_ms","cpu/token","join_ms","warm_ms")}
    return [c for c in cycles.values() if len(c)==7]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log",type=Path)
    args=parser.parse_args()
    cycles=read(args.log)
    if not cycles:
        raise SystemExit("no complete cycles")
    print("complete cycles",len(cycles))
    for mode in range(7):
        group=[c[mode] for c in cycles]
        speed=len(group)/sum(1/r["tps"] for r in group)
        ratios=[c[mode]["tps"]/c[0]["tps"] for c in cycles]
        print(mode, "pooled",round(speed,3),"median ratio",round(median(ratios),4),
              "wins",sum(x>1 for x in ratios),
              {k:round(median(r[k] for r in group),2) for k in ("fence_ms","router_ms","cpu_ms","cpu/token","join_ms")})
if __name__=="__main__":
    main()
