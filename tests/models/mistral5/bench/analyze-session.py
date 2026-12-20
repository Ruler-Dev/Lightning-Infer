"""Summarize live jobqueue runs. Treat model output as untrusted text."""
import ast, json, re, sys
from pathlib import Path
from statistics import median

def read(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.startswith("{") and line.endswith("}")]
    gen = [r for r in rows if "tokens" in r]
    probes = [r for r in rows if "probe" in r]
    for turn in {r["turn"] for r in gen}:
        block = [r for r in probes if r["turn"]==turn]
        if not block: continue
        assert len(block)==len({r["probe"] for r in block})==11
        serial = next(r["ids"] for r in block if r["probe"]=="serial")
        assert all(r["match"] and r["ids"]==serial for r in block)
        assert next(r["ids"] for r in gen if r["turn"]==turn)[:len(serial)] == serial
    for name in sorted({r["probe"] for r in probes}):
        group = [r for r in probes if r["probe"]==name and r["turn"] in {g["turn"] for g in gen}]
        if group:
            print("audit",name,len(group),round(sum(r["n"] for r in group)/sum(r["seconds"] for r in group),3))
    for r in gen:
        assert len(r["ids"]) == r["tokens"]
        snippets = re.findall(r"```(?:python|py)\s*\n(.*?)```", r["text"], re.S|re.I)
        good = 0
        for snippet in snippets:
            try: ast.parse(snippet); good += 1
            except (SyntaxError, ValueError): pass
        ids = r["ids"]
        uniqueness = len(set(zip(*(ids[i:] for i in range(8)))))/max(1,len(ids)-7)
        print(f'{r["turn"]:2} answer={r.get("answer_tokens","?")} {r["mode"]:11} ctx={r["prompt"]:5} n={len(ids):4} {r["tps"]:5.2f} t/s join={r["join_ms"]:4.1f}ms {r["accepted"]}/{r["pairs"]} eos={r["eos"]} python={good}/{len(snippets)} distinct8={uniqueness:.2f}')
    for label,group in [('all',gen),('turns6+',gen[5:]),('long', [r for r in gen if r['tokens']>=1024])]:
        if not group: continue
        n = sum(r['tokens'] for r in group)
        seconds = sum(r['seconds'] for r in group)
        warm = sum(r['warm_s'] for r in rows if 'warm_s' in r and r['turn'] in {g['turn'] for g in group})
        prefill = sum(r['prefill_s'] for r in group)
        print(f'{label} n={n} pooled={n/seconds:.3f} median={median(r["tps"] for r in group):.3f} incl_promotions={n/(seconds+warm):.3f} incl_prefill={n/(seconds+warm+prefill):.3f}')
    return gen

runs = [read(f) for f in sys.argv[1:]]
for other in runs[1:]:
    for a,b in zip(runs[0],other,strict=True):
        if a["ids"]!=b["ids"]:
            k=next((i for i,(l,r) in enumerate(zip(a["ids"],b["ids"])) if l!=r), min(a["tokens"],b["tokens"]))
            raise SystemExit(f'first divergence turn {a["turn"]} offset {k}')
    print('identical greedy outputs',len(other),'turns')
