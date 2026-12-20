# Flash Next regression checks for the Mistral and DeepSeek integration

Windows x64, 2026-12-20. The candidate combines Mistral 5 `62909a6b`, DeepSeek V4.1 `f1e9d7a2` and master `de5cd1ca`. The tested source tree was `0f86a454cc796908d04b61c5908c3b6ea2d88adb`. The standalone Qwengine addition in `ce2f6c05` is outside the main build. The reference executable reported `ff02a2a8`. Its source, headers, apps and tests matched master before the integration. No production Qwen binaries were replaced.

Hardware was an RTX PRO 4000 Blackwell 24 GB and RTX 5080 16 GB in PCI bus order. The model was Qwen3.8 Flash Next Dense8 with INT8 KV. Split tests used devices 0 and 1, with the second segment starting at layer 28.

## Numerical checks

- The real forward test matched the reference logits byte for byte over 255 positions, with perplexity 3.6792.
- A 256-token greedy code generation on the 5080 matched the reference IDs in ordinary and MTP modes.
- Comparing the PRO 4000 alone with the split run at `INFERNIX_NUMERICS_SMS=70` gave identical IDs and per-step logit hashes in both modes.
- The 20-turn code conversation with a 262,144-token limit, 4096-token chunks and four MTP draft tokens ended with a 61,935-token prompt. The saved responses matched byte for byte. The SHA-256 of each JSONL file was `0e4d6d96b5b5da7eebf2397337d38b6468336ac19db64e32ed0176ba502afd03`.
- For the single long prompt, both executables and both successful configurations returned 800 tokens. The saved answer files had SHA-256 `256941c5e35833375dc0a61c6780e68fed580394d1e71a2ab9bcb55125a0061b`.

## One measurement per configuration

| Workload | Reference | Combined |
| --- | ---: | ---: |
| 20 turns, mean decode in turns 11–20 | 81.4 tok/s | 80.9 tok/s |
| 49,368-token prompt, MTP with event handoff, first token | 41.46 s | 19.22 s |
| Same request, decode | 57.9 tok/s | 59.0 tok/s |
| 49,368-token prompt, Plancia Dense8 DFlash2 preset, first token | 47.30 s | 18.99 s |
| Same request, decode | 58.5 tok/s | 57.3 tok/s |

The Plancia profile used DFlash2 with automatic draft width, seven n-gram draft tokens, vision enabled and a 1,500 ms handoff timeout. Both runs reported 470 of 649 speculative proposals and 60 of 77 n-gram proposals accepted.

These measurements cannot establish a prefill speedup. With event handoff the two runs each read 324,689 n-gram rows from NVMe, but the accumulated read times were 27.96 s and 5.92 s. Disk activity overlaps computation. Prompt material came from the pre-merge source checkout. Freeze that input when comparing future builds.

## Failure retained for follow-up

With MTP and the automatic GPU handoff at the default 1,000 ms timeout, **both** executables returned HTTP 500 at layer 28 after prefill for both a 49,368-token and a 63,502-token single request. A streamed first fragment did not count as success. The original 50K character-based estimate actually produced 63,502 tokens. Reducing the input produced the 49,368-token test above.

The 49,368-token request passed using `--split-handoff event` with MTP and separately using the Plancia DFlash2 profile. The larger input was not requalified in those modes. No handoff defaults or OS timeout settings changed. Long cold starts with the default gate remain an open issue. These checks cover Flash Next only. See the [Mistral](mistral5-port.md) and [DeepSeek](deepseek-v41-port.md) logs for their separate limits.
