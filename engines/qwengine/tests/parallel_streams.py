"""Exercise an already running Qwengine text server. No third-party packages."""
import argparse
import concurrent.futures
import hashlib
import json
import threading
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8891/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--clients", type=int, choices=range(2, 11), default=10)
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()
    barrier = threading.Barrier(args.clients, timeout=30)

    def send(i, parallel=False):
        prompt = (f"Write a Python class named Queue{i}. Implement a Python priority queue "
                  "with stable tie breaking, cancellation, rescheduling and 10 tests. Output only code.")
        body = dict(model=args.model, temperature=0, reasoning_effort="none",
                    max_tokens=args.tokens, stream=True, stream_options={"include_usage": True},
                    messages=[dict(role="user", content=prompt)])
        req = urllib.request.Request(args.url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        if parallel:
            barrier.wait()
        chunks = []
        stamps = []
        count = 0
        with urllib.request.urlopen(req, timeout=600) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    break
                event = json.loads(line[5:])
                if event.get("error"):
                    raise RuntimeError(event["error"])
                count = (event.get("usage") or {}).get("completion_tokens", count)
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    for key in ("reasoning_content", "reasoning", "content"):
                        if delta.get(key):
                            stamps.append(time.perf_counter())
                            chunks.append(delta[key])
        if len(stamps) < 2 or not count:
            raise RuntimeError(f"incomplete stream {i}")
        digest = hashlib.sha256("".join(chunks).encode()).hexdigest()
        return digest, count, stamps[0], stamps[-1]

    isolated = [send(i) for i in range(args.clients)]
    with concurrent.futures.ThreadPoolExecutor(args.clients) as pool:
        start = time.perf_counter()
        results = list(pool.map(lambda i: send(i, True), range(args.clients)))
        seconds = time.perf_counter() - start
    matches = sum(a[:2] == b[:2] for a, b in zip(isolated, results))
    peak = max(sum(a <= t < b for _, _, a, b in results) for _, _, t, _ in results)
    print(f"matching={matches} overlapping={peak} tokens/s={sum(r[1] for r in results)/seconds:.2f}")
    if matches != args.clients or peak != args.clients:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
