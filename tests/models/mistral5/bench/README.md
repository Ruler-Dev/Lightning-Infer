# Mistral 5 decode experiments

Run the MTP test under the workspace GPU lock with both devices in PCI
bus order. Supply the actual artifact and routing histogram explicitly.
The two fixtures share 15 user messages. The original 4096-token version
can stop inside reasoning. The extended version asks for low effort and
allows 8192 generated tokens per reply. Keep the fixture fixed within a
comparison. Check the context budget before interpreting partial runs.

```text
infernix_mistral5_mtp_test FLASH --placement ROUTES --conversation jobqueue-extended.json --live hybridgate --turn-warm 48
infernix_mistral5_mtp_test FLASH --placement ROUTES --conversation jobqueue-extended.json --live serial --turn-warm 48
python analyze-session.py serial.jsonl hybridgate.jsonl
```

Redirect stdout to the named JSONL files and stderr to separate logs.
Compare equal initial residency and GPU headroom. The live modes keep
the same boundary every 128 generated tokens for transfers. The output
contains all generated IDs, including reasoning. The text field contains
the answer. Parsing a Python block checks syntax only. A capped response
can be incomplete even if a block parses successfully.

Without --live, the benchmark replays both policies at the same saved
prefix, verifies greedy IDs and promotes only between turns. --policies
adds the other proposal policies in that mode. The comparison scripts
for short runs are regression tools.

Candidate switches for controlled trials, disabled by default

* INFERNIX_M5_IQ2_GATHER=1 enables AVX2 gathers, 2 uses SIMD sign parity.
* INFERNIX_M5_FUSE_UP=1 groups eight CPU tiles with Q8_K quantization.
* INFERNIX_M5_Q2_WIDE=1/2 uses four virtual lanes, 3/4 uses two.
  For 1 through 4, odd variants use 256 threads per block, even variants
  use 128. Modes 5 and 6 use 64 threads with four and two lanes respectively.
* INFERNIX_M5_BATCH_WARM=1 batches host/device swaps through pinned buffers.
* INFERNIX_M5_Q2_STATS=1 samples nonzero Q8_K activations before Q2_K.

Use the CPU expert test with M5_CPU_RESULT set to a different file for
each variant. Compare binary outputs in addition to the FP64 checks.
Run the grouped GPU expert tests on both devices, comparing the original
serial kernels and the independent FP64 reference.

Use --live hybridgate --policies to time a 128-token probe for serial
and each draft policy at the start of every turn. The probe order rotates.
All policies must produce the same IDs. The target state, routing counts
and heat are restored before the full live reply. Probe times are reported
separately. Only the live reply contributes to sustained decode speed.
