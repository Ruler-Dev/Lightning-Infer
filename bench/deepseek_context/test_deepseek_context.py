"""CPU-only tests on synthetic IDs and logs. All timings here are fabricated."""

import json
import unittest

from analyze import analyze
from workload import EOS, IDS_KIND, USER, build, freeze, ids_hash

SOURCE = [0, 7, USER, *range(1000, 1400), 128804, 128822]
FROZEN = [{"name": "a", "max_tokens": 3, "prompt_ids": [1] * 10},
          {"name": "b", "max_tokens": 3, "prompt_ids": [1] * 20}]
APPENDED = [FROZEN[0], {**FROZEN[1], "append_previous": True}]


def tail(phase="fill", segment=0, resident=4, hits=0, retired=0, **changes):
    """One record in the exact format of SegmentExecution::log_kv_tails."""
    values = dict(phase=phase, segment=segment, device=segment, position=0, slots=4,
                  lendable=resident, resident=resident, hits=hits, uploads=4, upload_bytes=4096, upload_s="0.500000",
                  retired=retired, fence_s="0.000100")
    values.update(changes)
    return "deepseek_kv_tails cumulative=1 " + " ".join(f"{k}={v}" for k, v in values.items())


def both(phase, **values):
    return [tail(phase, segment, **values) for segment in (0, 1)]


# Lines printed at startup, inside turn 0, inside turn 1, and after the last turn.
PROVEN = (both("fill"), [], both("restore", resident=2, hits=5, retired=2),
          both("finish", resident=1, hits=9, retired=3))


def run(outputs=((5, 6, 7), (8, 9, 10)), prefill=1.0, decode=1.0, cpu=0, source=0,
        columns=10, reused=(0, 10), tails=((), (), (), ()), **changes):
    records = [{"event": "engine_ready", "devices": [0, 1], "layer_split": 24, "max_context": 64}]
    boundary = "resident_decode_boundary "
    log = [*tails[0]]
    for i, output in enumerate(outputs):
        records.append({"event": "turn", "turn": i, "name": "ab"[i], "prompt_tokens": 10 * (i + 1),
                        "reused_tokens": reused[i], "computed_prefill_tokens": 10,
                        "prefill_wall_seconds": prefill, "decode_wall_seconds": decode,
                        "decode_token_intervals": len(output) - 1, "generated_ids": list(output)})
        log += [boundary + json.dumps({"event": "turn_begin", "turn": i}),
                *tails[1 + i],
                f"deepseek_prefill_em begin=0 columns={columns - 1} cpu_experts={cpu} "
                "source_experts=0",
                f"deepseek_prefill_em begin=0 columns=1 cpu_experts=0 source_experts={source}",
                boundary + json.dumps({"event": "turn_end", "turn": i})]
    records.append({"event": "summary", "gate": "PASS", "dry_run": False, "passes": 1, **changes})
    log += [*tails[3], boundary + json.dumps({"event": "complete"})]
    return "\n".join(map(json.dumps, records)), "\r\n".join(log)


class Workload(unittest.TestCase):
    def test_build_reaches_targets_without_reusing_source(self):
        turns = build(SOURCE, [100, 300], 2, 8)
        used, body, ends = 0, [], []
        for turn in turns:
            appended = turn.get("append_previous", False)
            used += len(turn["prompt_ids"]) + appended + turn["max_tokens"]
            ends.append(used)
            body += turn["prompt_ids"][1 if appended else 3:-2]
        self.assertEqual(ends, [50, 100, 200, 300])
        self.assertEqual(body, SOURCE[3:3 + len(body)])
        self.assertEqual(turns[1]["prompt_ids"][0], USER)
        for bad in (([100, 100], 1, 8), ([5000], 1, 8), ([20], 2, 8), ([100], 1, 4097)):
            with self.assertRaises(ValueError):
                build(SOURCE, *bad)

    def test_freeze_reproduces_recorded_prompts(self):
        self.assertEqual(ids_hash([]), "cbf29ce484222325")
        turns = build(SOURCE, [150], 3, 8)
        history, recorded, prompts = [], [], []
        for i, turn in enumerate(turns):
            prompt = list(history)
            if i and prompt[-1] != EOS:
                prompt.append(EOS)
            prompt += turn["prompt_ids"]
            output = [50 + i, EOS] if i == 0 else [50 + i]  # one stops on EOS, one does not
            recorded.append({"name": turn["name"], "prompt_hash": ids_hash(prompt),
                             "generated_ids": output})
            prompts.append(prompt)
            history = prompt + output
        frozen = freeze(turns, {"kind": IDS_KIND, "turns": recorded})
        self.assertEqual([t["prompt_ids"] for t in frozen], prompts)
        self.assertFalse(any("append_previous" in t for t in frozen))
        recorded[1]["prompt_hash"] = "0" * 16
        with self.assertRaisesRegex(ValueError, "another prompt"):
            freeze(turns, {"kind": IDS_KIND, "turns": recorded})


class Analyze(unittest.TestCase):
    def test_proven_lending_passes(self):
        report = analyze(FROZEN, [run(), run(decode=1.1)], [run(decode=.5, tails=PROVEN)] * 2,
                         "exact")
        self.assertEqual((report["status"], report["failures"], report["incomplete"]),
                         ("passed", [], []))
        segment = report["lending_runs"][0][1]
        self.assertEqual((segment["segment"], segment["startup_resident"], segment["turn_hits"]), (1, 4, 9))
        self.assertEqual(segment["last"]["fence_s"], .0001)
        decode = report["performance"]["decode"]
        self.assertEqual(decode["lending_tok_s"], [4, 4])
        self.assertTrue(report["performance"]["decode_gain_exceeds_control_spread"])

    def test_gain_inside_control_spread_or_without_repeats_is_not_claimed(self):
        report = analyze(FROZEN, [run(), run(decode=1.2)],
                         [run(decode=1.05, tails=PROVEN)] * 2, "exact")
        self.assertFalse(report["performance"]["decode_gain_exceeds_control_spread"])
        report = analyze(FROZEN, [run()], [run(decode=.5, tails=PROVEN)], "exact")
        self.assertEqual(report["status"], "incomplete")
        self.assertIsNone(report["performance"]["decode_gain_exceeds_control_spread"])
        self.assertIsNone(report["performance"]["decode"]["control_spread_percent"])

    def test_id_difference(self):
        other = run(((5, 6, 7), (8, 0, 10)))
        exact = analyze(FROZEN, [run()], [other], "exact")
        self.assertEqual(exact["first_id_difference"], {"turn": "b", "output_offset": 1})
        self.assertEqual(exact["status"], "failed")
        fast = analyze(FROZEN, [run()], [other], "fast")
        self.assertEqual(fast["failures"], [])
        self.assertIsInstance(fast["performance"], dict)
        self.assertIn("freeze", analyze(APPENDED, [run()], [other], "fast")["performance"])
        self.assertIn("not reproducible", str(analyze(FROZEN, [run()], [run(), other], "fast")))

    def test_prefill_rules(self):
        for bad in (run(cpu=2), run(source=1)):
            self.assertEqual(analyze(FROZEN, [run()], [bad], "fast")["status"], "failed")
        slow = analyze(FROZEN, [run()] * 2, [run(prefill=1.05)] * 2, "exact")
        self.assertIn("slower", str(slow["failures"]))
        reuse = analyze(FROZEN, [run()], [run(reused=(0, 9))], "exact")
        self.assertIn("not comparable", reuse["performance"])

    def test_unproven_lending_is_incomplete(self):
        fill, restored = both("fill"), both("restore", resident=2, hits=5)
        cases = {
            "no KV tail telemetry": ((), (), (), ()),
            "segment 1: no KV tail": ([fill[0]], (), [restored[0]], [tail("end", resident=0, hits=5)]),
            "no final record": (fill, (), restored, ()),
            "no recorded hits": (fill, (), both("restore", resident=2), both("end", resident=0)),
            "no expert was lent": (both("fill", resident=0, uploads=0), (), (), ()),
            "no startup record": ((), (), restored, both("end", resident=0, hits=5)),
            "no recorded hits after the first": (
                fill, (), both("restore", resident=0, hits=5, retired=4), ()),
            # Emptied by drop(), so it may be filled again and hit after this record.
            "2 slots were still lendable": (
                fill, (), both("restore", resident=0, lendable=2, hits=5), ()),
        }
        for expected, tails in cases.items():
            with self.subTest(expected):
                report = analyze(FROZEN, [run()] * 2, [run(decode=.5, tails=tails)] * 2, "exact")
                self.assertEqual((report["status"], report["failures"]), ("incomplete", []))
                self.assertIn(expected, str(report["incomplete"]))
                self.assertIsNone(report["performance"]["decode_gain_exceeds_control_spread"])

    def test_dropped_slots_can_be_filled_again(self):
        tails = (both("fill"), (), both("restore", resident=1, lendable=3, hits=5, retired=1),
                 both("finish", resident=3, hits=9, uploads=6, retired=1))
        report = analyze(FROZEN, [run()] * 2, [run(tails=tails)] * 2, "exact")
        self.assertEqual(report["status"], "passed")

    def test_startup_hits_do_not_count(self):
        tails = (both("fill") + both("reset", resident=0, hits=7), (), (), ())
        report = analyze(FROZEN, [run()] * 2, [run(tails=tails)] * 2, "exact")
        self.assertIn("no recorded hits", str(report["incomplete"]))
        self.assertEqual(report["lending_runs"][0][0]["all_retired_at"],
                         {"phase": "reset", "turn": "startup"})

    def test_control_must_not_lend(self):
        report = analyze(FROZEN, [run(tails=PROVEN)] * 2, [run(tails=PROVEN)] * 2, "exact")
        self.assertIn("control run 0: experts were lent", report["failures"])

    def test_inconsistent_telemetry_is_rejected(self):
        fill = both("fill", hits=3)
        noncumulative = [tail().replace("cumulative=1", "cumulative=0")]
        for later in (both("restore", resident=0, hits=2), both("restore", resident=5, hits=3),
                      both("restore", resident=5, slots=5, hits=3),
                      both("restore", resident=3, lendable=2, hits=3),
                      [tail("restore", 0, resident=0, hits=3, device=1)], [tail(segment=2)],
                      noncumulative):
            with self.assertRaises(ValueError):
                analyze(FROZEN, [run()], [run(tails=(fill, (), later, ()))], "exact")

    def test_unusable_input_is_rejected(self):
        results, log = run()
        cases = [run(dry_run=True), run(passes=2), run(columns=9),
                 (results.rsplit("\n", 1)[0], log), (results, log.rsplit("\n", 1)[0]),
                 (results.replace('"max_context": 64', '"max_context": 65'), log)]
        for case in cases:
            with self.assertRaises(ValueError):
                analyze(FROZEN, [run()], [case], "exact")
        self.assertIn("harness gate", str(analyze(FROZEN, [run()], [run(gate="FAIL")], "exact")))


if __name__ == "__main__":
    unittest.main()
