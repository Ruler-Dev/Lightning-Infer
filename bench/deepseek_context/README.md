# DeepSeek V4.1 growing-context comparison

Compares runs with and without experts lent to unused KV memory, as the conversation grows.
Python 3.11, standard library only. These scripts do not start the engine.

```text
py -3.11 workload.py build long32k-ids.json grow.json
py -3.11 workload.py freeze grow.json CONTROL-IDS.json frozen.json
py -3.11 analyze.py frozen.json --profile exact \
  --control C1.jsonl C1.err --control C2.jsonl C2.err \
  --lending L1.jsonl L1.err --lending L2.jsonl L2.err
py -3.11 -m unittest test_deepseek_context
```

## Workload

- `build` slices one long single-turn ID prompt into turns ending near 2K, 8K, 16K and 32K tokens.
  Targets are upper bounds: an output that stops early leaves the context shorter. The user turns
  are consecutive slices of the source, not realistic dialogue.
- `freeze` fixes every prompt to the history of one recorded control run (`--ids-out`). Use it when
  the arms may produce different IDs; otherwise their later prompts differ and speed is not compared.

## Reproducing a run

Use `infernix_deepseek_v41_resident_decode_profile` (see its `--help`) under the workspace GPU lock
and checks. One process is one run with one pass: pass `--conversation`, `--output`, the same
`--max-context` in every run, and no `--variants`. Keep its stderr in a file.

| Variable (`INFERNIX_DEEPSEEK_` prefix) | Control | Lending |
|---|---|---|
| `KV_TAIL_EXPERTS` | unset | `1` |
| `KV_TAIL_MAX_SLOTS` | unset | slot limit per device, recorded with the results |
| `PROFILE`, `PREFILL_EXPERT_MAJOR` | `1` | `1` |
| `PREFILL_EM_CPU`, `CPU_GGML`, `DS4_EXPERTS` | `0` | `0` |
| `LAYER_WALK_PREFILL` | `1` | `1` |
| `BACKGROUND_PROMOTIONS` | `0` | `0` |

- Both lending switches are read at construction and accept a `_<segment>` suffix. The engine
  refuses to lend with the last three rows set otherwise. Give the control the same values, or the
  comparison also measures the kernels.
- Do not set the archived-logit or attention gates: they write KV before the first turn, which
  retires every slot those positions reach, for the rest of the process.
- Alternate the arms (control, lending, lending, control) and restore the same `--expert-state-file`
  before each run, because the engine rewrites it on exit.
- Save the revision, binary hash, arguments, all `INFERNIX_*` variables, expert-state hash and free
  VRAM/RAM of each run. The analyzer only compares devices, layer split and context capacity.

## Result

- `--profile exact` requires equal IDs everywhere. `--profile fast` requires them only within an arm;
  use it with a frozen workload to compare against a control that uses the faster inexact kernels.
- Prefill must contain no CPU or SSD experts. With two or more runs per arm, a median prefill loss
  above 2% fails, and the decode gain is compared with the spread between control runs.
- Rates are total tokens / total wall seconds.
- `lending_runs` holds the counters of each segment from `deepseek_kv_tails cumulative=1`. Every
  segment needs a startup record, uploads, hits during the turns (startup hits are subtracted),
  hits after the first turn if there are several, and final counters. They are final when no slot
  is lendable any more, or when a record follows the last turn. The engine prints a final
  sample before the segment releases the remaining slots on shutdown. Keep stderr in order.
- Anything unproven is listed in `incomplete`, and no decode gain is reported.
- Exit code: 0 passed, 1 failed or unusable input, 2 incomplete. `passed` means the checks hold; a
  speedup is claimed only by `decode_gain_exceeds_control_spread`.

## Ownership and limitations

Only append-only latent and index banks participate. At each device, the initial
expert fill may replicate ranked RAM entries into the longest-lived available
slots. A limit of zero means uncapped when the feature is enabled. Each RAM
copy remains leased while its GPU replica is live. Uploads stop after a
60-second budget per segment, checked between copies. No replacement policy
runs on a hot path.

The earliest token that would overwrite a slot depends on the bank compression
ratio. Reserve through the last speculative position on every segment before
any segment writes, including mirrored sources. Retire a replica only after a
device fence and after its readers finish. Reset and snapshot restore clear
the written prefix up to the high-water mark. They never reclaim additional
slots just because the next conversation is shorter. Some ratio-two slots
remain safe through the entire configured capacity. A small context may have
no bank large enough to hold a complete expert.

Testing the allocator and device exchange does not establish model parity.
Compare full-model token IDs with the same CPU and GPU kernels before enabling
this option in a serving preset.

## Validation on Windows

The native executable, forward test and resident profiler built successfully.
The host layout, lease, adapter and profiler self-tests passed, along with
12 offline analysis tests. The synthetic exchange test initially stopped at
the landing-frame budget check. Its old 65-page allowance now matches the
2049-page read buffer. With that fixture correction both the RTX PRO 4000
and the 5080 passed the exchange test, including growth at ratios one and
two. These checks used synthetic expert data. Model-level parity and timing
remain unmeasured.
