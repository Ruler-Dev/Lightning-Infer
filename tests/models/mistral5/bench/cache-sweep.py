"""Replay top-k MTP requests with the exact victim policy used by MtpHead."""
import argparse
import json
from pathlib import Path

def misses(routes, capacity):
    if capacity == 512:
        return 0  # full stacks are preloaded
    owners = [-1]*capacity
    ages = [0]*capacity
    slots = {}
    count = 0
    for tick, route in enumerate(routes,1):
        for expert in route:
            if expert in slots:
                ages[slots[expert]]=tick
        for expert in route:
            if expert in slots:
                continue
            index = ages.index(min(ages))
            assert ages[index] < tick
            slots.pop(owners[index],None)
            owners[index]=expert
            slots[expert]=index
            ages[index]=tick
            count += 1
    return count

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session",type=Path)
    parser.add_argument("--check-slots",type=int)
    args = parser.parse_args()
    rows = [json.loads(s) for s in args.session.read_text(encoding="utf-8").splitlines() if s.startswith("{") and s.endswith("}")]
    assert not any("probe" in r for r in rows), "use a live session without cache-polluting probes"
    routes=[]
    observed=0
    tokens=0
    for row in rows:
        if "tokens" not in row:
            continue
        flat=row["mtp_routes"]
        assert len(flat)%10==0
        routes.extend(flat[i:i+10] for i in range(0,len(flat),10))
        observed+=row["mtp_uploads"]
        tokens+=row["tokens"]
    assert tokens and all(len(set(r))==10 for r in routes)
    if args.check_slots:
        assert misses(routes,args.check_slots)==observed
    for cap in (10,16,32,64,128,256,512):
        n=misses(routes,cap)
        print(f"{cap} slots: {n} uploads, {n*1536*7168*150/256/(2**20)/tokens:.2f} MiB per generated token")
if __name__=="__main__":
    main()
