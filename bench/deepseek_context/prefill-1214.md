# DeepSeek 4.1 Flash 1214 prefill experiments

Hardware was an RTX PRO 4000 Blackwell 24 GiB on PCIe x4 (device 0), a 5080 16 GiB on x16 (device 1), a 5900X and 128 GiB RAM on Windows. Device ordering follows PCI bus ID. GSQ-RCO IQ2_XXS, direct IQ4_NL Engram reads, no speculative decoding. These experiments do not change production defaults.

## Single 8192-token continuation

The prompt ends mid source file. Each pass clears the prefix cache, computes all 8192 input tokens and generates 32 greedy IDs. The last prompt token runs separately. The prime establishes the reference per process and is excluded from warm comparisons. Use check_prefill_sweep.py with the variant plan, resident_decode_profile JSONL and stderr. This checks generated IDs and coverage, not equality of the entire state or logits.

| Profile | Measured warm tok/s | Observation |
|---|---:|---|
| Split 24, 1024 MiB frame, control | 69.26 / 68.70 | Five internal chunks before final token |
| Same, prompt skip | 88.08 / 87.32 | First three chunks process 21 of 40 layers |
| Same, batch indexer, compressor and Engram | 70.58 / 70.29 | Small gain alone |
| Same, both | 88.81 / 89.00 | All nine passes agree on IDs |
| Split 24, 1490 MiB frame, both, unbalanced | 91.39 / 90.90 | Four chunks, original IDs |
| Split 24, 2280 MiB frame, control | 76.16 / 75.30 | Balanced 4096 + 4095 |
| Same, both, unbalanced | 99.53 / 98.96 | About 5.4k + 2.8k |
| Same with Q5_K 16x16, control | 78.63 / 78.15 | Grouped and dense projections |
| Same with Q5_K 16x16, both, unbalanced | 103.59 / 102.95 | Same IDs as 2280 MiB control |

Control uses expert-major GPU routing, 8192 EM span, 80 MiB staging, tiled attention, direct columns, early Engram and upload, paired MQA, Q5, balanced chunks and full dot mode 3. Pinned host allocation caps were 40 and 24 GiB and the hot row budget was 256 MiB. Keep GPU headroom 384 MiB and check that all 15360 experts are covered. An earlier test at 48 + 32 GiB pin caps stopped at the 4 GiB available memory guard.

The larger frame changed generated ID 3 relative to the 1024 MiB frame, including on the control. Changing the split from 25 back to 24 did not restore it. Do not mix placement profiles in an exact comparison. At split 25 BF16 MMA scored 100.50 / 99.25 vs 96.83 / 96.19 but changed generated IDs. Keep this opt-in and separate from exact sweeps. On split 24 DP4A tile 4 scored 100.69 / 99.14 and IMMA tile 8 scored 98.81 / 97.99, with identical IDs. Neither experimental MMA path is recommended as a default.

The skip is local to each prefill call. It preserves the ratio-one source, earlier layers, Engram histories and the full remaining receptive field. Test branch/restore of intermediate states and full logits before any default change. The Q5_K tile selector is process-wide. The benchmark checked 31, 33, 127 and 128 columns on both devices, comparing projections bitwise with the existing reference including all eight output groups.

## Four independent coding prompts

Each prompt contains a different Python standard library excerpt with an inserted AUDIT_ID assignment and a request to recover it and implement a parser. Input length 8192, 128 generated tokens each, greedy, no reused prefix. Rates divide total input tokens and total decode intervals by the respective elapsed times. Basalt 0.10.0 used a 232.469 GiB text-only pack converted from the same seven GGUF shards, FP8+FP4 KV, 8 pool workers, 7168 MiB RAM reserve, 1024 MiB VRAM reserve and prompt cache disabled. Different kernels, storage, cache temperatures and timer boundaries prevent attributing the cross-engine difference to one optimization.

| Engine and order | Prefill tok/s | Decode intervals/s |
|---|---:|---:|
| LI Q5 16x16 control, first pass | 62.26 | 18.70 |
| LI Q5 16x16 skip + batching, warm | 103.18 | 18.97 |
| LI Q5 16x16 control, warm | 80.86 | 18.75 |
| Basalt peer 5080 first | 385.54 | 14.37 |
| Basalt peer PRO first | 439.22 | 15.16 |
| Basalt split 5080 first | 518.78 | 18.12 |

All returned the four correct IDs. LI produced the same 512 generated IDs across its three passes. This tests retrieval only. Code completeness and functional accuracy were not established at 128 tokens. A separate 512-token cap in reverse order yielded natural stops on all eight requests per split configuration. With the 5080 first, throughput went from 509.33 / 19.30 on the first four to 560.62 / 29.13 on the repeat. With PRO first the corresponding rates were 447.57 / 14.73 and 508.12 / 21.30. The SSD and OS caches were not flushed between tests. A repeated truncated C++ continuation on Basalt produced a six-token loop and is excluded from coding results.

## Qualification notes

The deployment choice remains unchanged. To reproduce the long-chunk experiment on the same hardware, use the expert-major profile above with the following environment overrides in a new process. Verify the actual logged chunk sizes because free VRAM and placement vary. The two measured groups differed in timing even with the same settings. The measurements are specific to short contexts and do not establish throughput at 256k.

```text
INFERNIX_DEEPSEEK_EXPERT_FRAME_HEADROOM_MIB=2280
INFERNIX_DEEPSEEK_EXPERT_PIN_LIMIT_BYTES_0=42949672960
INFERNIX_DEEPSEEK_EXPERT_PIN_LIMIT_BYTES_1=25769803776
INFERNIX_DEEPSEEK_ENGRAM_HOT_BYTES=268435456
INFERNIX_DEEPSEEK_PREFILL_Q5=1
INFERNIX_DEEPSEEK_PREFILL_Q5_TILE=16x16
INFERNIX_DEEPSEEK_PREFILL_EM_SPAN=8192
INFERNIX_DEEPSEEK_PREFILL_EM_CPU=0
INFERNIX_DEEPSEEK_PREFILL_BALANCE=0
INFERNIX_DEEPSEEK_PREFILL_PROMPT_SKIP=1
INFERNIX_DEEPSEEK_PREFILL_INDEXER_BATCHED=1
INFERNIX_DEEPSEEK_PREFILL_COMPRESSOR_BATCHED=1
INFERNIX_DEEPSEEK_PREFILL_ENGRAM_BATCHED=1
```

Both devices passed sparse MQA FP64 oracle checks, grouped expert tests and Q5 projection comparisons. Packed sign extraction on IQ2 reduced synthetic decode times slightly (throughput geometric means +1.4% to +7.7% across devices and format pairs). Prefill gains varied across shapes and runs. Keep it experimental. The FP64 oracle for IMMA compares the quantized operation, not an unquantized model.

On 128 sampled IQ4_NL Engram rows the symmetric 3-bit and 2-bit experiments had relative L2 errors of 20.21% and 46.18%. These are row-level errors, not an end-to-end accuracy metric. No table was requantized. Fewer bits alone cannot remove the minimum page cost of independent random SSD reads.

## Basalt long-context follow-up

Basalt 0.10.0, text-only conversion of the same seven shards, 5080 first
and PRO 4000 second, PCI bus order. Settings for the local stdin protocol:

```text
basalt.exe --serve --model PACK --gpu 1,0 --gpu-mode peer --spec 0 --max-context 262144 --prompt-cache 0 --conversation-cache-mib 0 --ple-io direct --pool-workers 8 --ram-reserve-mib 7168 --vram-reserve-mib 1024
```

Change only the GPU mode to split for the other arm. The engine reported FP8+FP4 KV.
The large run first used the descending order with split then peer,
then ascending with peer then split. Each of the four fresh processes ran
four independent greedy requests. No prefix tokens were reused. The OS
page cache was not flushed. Input was a truncated archive of Python
standard library excerpts, asking for an embedded six-digit assignment,
an extraction function, tests and a failure-handling explanation. For
the final comparison the assignments started at offsets 3935, 783, 71034
and 2136 in ascending input size, between source blocks. An earlier
generator could split a quoted string and is excluded from this table.

| Input tokens | Peer prefill | Split prefill | Peer decode | Split decode |
|---:|---:|---:|---:|---:|
| 8192 | 700.1 | 350.8 | 14.61 | 20.12 |
| 32768 | 900.3 | 833.4 | 15.81 | 23.68 |
| 131072 | 1535.6 | 1127.7 | 15.82 | 22.79 |
| 260000 | 1201.4 | 1171.0 | 15.38 | 10.72 |
| Total tokens / total phase time | 1234.9 | 1077.5 | 15.32 | 17.58 |

Each cell combines two runs. Times come from DONE. Decode counts generated
tokens less one per request. Excludes load time. All 16 outputs stopped
before 1536 generated tokens and recovered the correct number. For each
of 16 implementations the extracted function passed basic assignment,
ignored comment with trailing inline comment, whitespace after unrelated
text, and extraction from the actual full input. These 64 checks are
narrow tests, not general code quality or numerical equivalence. Generated
lengths differed (4961 tokens on peer, 5637 on split). At 260000 input
tokens split varied from 8.85 to 13.67 decode intervals/s, peer from 14.83
to 16.10. A separate 261632-token input correctly retrieved a value near
the start. These are single-request results, not concurrency measurements.
