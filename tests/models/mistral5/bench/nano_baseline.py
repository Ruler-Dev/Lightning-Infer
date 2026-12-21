"""Single-client coding baseline on an already loaded local Basalt Nano server."""
import argparse
import hashlib
import json
import time
import urllib.request


def request(url, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.load(response)


def conversation(rows):
    fixtures = "\n".join(f"({i}, {i % 31}, {(i * 43) % 103})," for i in range(rows))
    return [
        "Build a Python 3.11 event ledger for (sequence, account, amount) tuples. "
        "Support duplicate delivery, replay in order and account totals. Explain invariants, "
        "then provide code and tests. Do not copy the fixture.\nfixture = [\n" + fixtures + "\n]",
        "Extend your ledger with atomic batch rollback on conflicting duplicates. "
        "Give complete code and unittest cases for failed and successful batches.",
        "Add durable snapshots with corruption detection and recovery. "
        "Provide the migration, runnable code and tests for restarting after a failed batch.",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1280)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--port", type=int, default=8891)
    parser.add_argument("--record", help="Create a local JSONL transcript for identical replay")
    args = parser.parse_args()
    base = f"http://127.0.0.1:{args.port}/v1"
    model = next(m for m in request(base + "/models")["data"] if m["id"] == "mistral-5-nano")
    if args.record:
        with open(args.record, "x", encoding="utf-8"):
            pass
    history = []
    for turn, prompt in enumerate(conversation(args.rows), 1):
        before = request(base + "/status")
        if (before["model"] != "mistral-5-nano" or not before["loaded"]
                or before["activity"]["in_flight"]):
            raise RuntimeError("Need an idle, loaded Mistral Nano server")
        history.append({"role": "user", "content": prompt})
        body = dict(model=before["model"], messages=history, temperature=0,
                    reasoning_effort="high", max_tokens=args.tokens, stream=False)
        encoded = json.dumps(body, sort_keys=True).encode()
        if args.record:
            with open(args.record, "ab") as stream:
                stream.write(encoded + b"\n")
        start = time.perf_counter()
        response = request(base + "/chat/completions", body)
        elapsed = time.perf_counter() - start
        after = request(base + "/status")
        if (after["started"] != before["started"] or after["activity"]["in_flight"]
                or after["activity"]["requests"] != before["activity"]["requests"] + 1):
            raise RuntimeError("Overlapping traffic or server restart invalidates timing")
        choice = response["choices"][0]
        answer = choice["message"].get("content") or ""
        print(json.dumps(dict(turn=turn, rows=args.rows, limit=args.tokens,
                              engine=before["engine"], context=before["context"],
                              config=model["basalt"], request_sha256=hashlib.sha256(encoded).hexdigest(),
                              prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                              seconds=elapsed, usage=response["usage"], finish=choice["finish_reason"],
                              answer_chars=len(answer), timings=after["last_timings"])), flush=True)
        if not answer:
            raise RuntimeError("No visible answer to continue")
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
