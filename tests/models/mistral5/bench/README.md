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
python analyze-session.py --complete jobqueue-extended.json serial.jsonl hybridgate.jsonl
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

### Reproduce the fixed-placement session

Use the same low-effort fixture on both sides. Enable the following
environment variables for the tested configuration before model load.

```text
INFERNIX_M5_BATCH_WARM=1
INFERNIX_M5_PAIR_LOAD=1
INFERNIX_M5_FUSE_UP=1
INFERNIX_M5_IQ2_GATHER=2
INFERNIX_M5_Q2_WIDE=5
```

```text
infernix_mistral5_mtp_test FLASH --placement ROUTES --conversation jobqueue-extended.json --session-chunk 128 --mtp-slots 32 --fixed-slots 1875 791 --live hybridgate --turn-warm 48
python cache-sweep.py session.jsonl --check-slots 32
```

The two fixed slot counts depend on available VRAM. Omit the option for
an initial discovery run and read the chosen counts from stderr. Preserve
both counts for later comparisons. The runner refuses to override its
configured reserve. A partial MTP cache uses a page-locked host stack
(3,303,014,400 bytes on Flash) until the head is destroyed. It uploads
the same quantized records selected by the router. Top-k hits are protected
before replacing old slots. The cache contents survive assistant turns,
while the predictor's token history starts over for each reply.

Use --lane-fence 7 for a rotating comparison of six synchronization
strategies with the original schedule. Analyze stderr with fence-sweep.py.
The default is 0. Modes 1 and 2 query and synchronize the stream. Modes
3 to 6 record a CUDA event, optionally query, synchronize or poll it.
Only complete groups of seven windows enter the comparison.

Set INFERNIX_M5_PAIR_LOAD to 0 for the original paired Q8_0 kernel.
Mode 1 reads activations as float4. Mode 2 reads aligned 16-byte weight
vectors. Modes 3 through 6 combine both changes with 8, 4, 12 and 16
rows per block. The scalar path handles misaligned inputs and widths
outside the vectorized layout. Use the same binary for the serial run,
changing only --live hybridgate to --live serial.

Use --complete with the original fixture for final comparisons. It checks
turn counts, warm records, reasoning closure, answer presence and EOS.
Matching IDs and prompt lengths cannot detect a change of fixture with
the same token lengths. Keep the fixture and initial placement fixed.
Omit --complete to inspect unfinished runs.

After validating a full serial session, run
`python replay-suffix.py serial.jsonl` for a causal history-only sweep.
The ideal rate assumes constant serial pass cost regardless of width.
Use it to screen proposals before implementing a GPU verifier.
