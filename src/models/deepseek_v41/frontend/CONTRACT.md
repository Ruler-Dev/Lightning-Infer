# DeepSeek V4.1 frontend helpers (not wired into Engine)

## Incremental output checkpoint (2026-10-26 evening)

output_session.h/.cpp now use runtime OutputDecision and public OutputDelta,
GeneratedToolCall, StopPolicy and diagnostics, with preview/commit/discard.
The decoder is injected, pure and responsible for identifying real control
tokens via qualified_calls_begin; literal DSML examples must not be qualified.
Thinking markers, UTF-8/chunk boundaries, stop/EOS, atomic completed DSML and
malformed/incomplete EOF fallback have CPU tests. No repaired or partial tool
call is published. Truncated UTF-8 at final EOF is retained, not replaced.
Grammar, forced thinking/control-token suffixes and tolerant recovery are
rejected or unadvertised; these are not implemented serving capabilities.
The registered test links only this implementation, DSML and JSON; no Engine
binding, tokenizer adapter, public model selection or Qwen output code changes.

## Evidence inspected on 2026-10-26

- Local release metadata: C:/AI/models/deepseek-v4.1/hf-1017/tokenizer_config.json,
  801 bytes, SHA-256
  6ac8c8dc065ed118161d02dd532749ae3f52c243deac27872134fae2f50d8547.
  Its source.json identifies deepseek-ai/DeepSeek-V4.1-Flash-1017 revision
  1bae0e1088993b9b82de08f59de5be5a34e42170. The tokenizer config has NO
  chat_template field. It proves BOS/EOS strings and disabled automatic BOS/EOS,
  not the conversation grammar, DSML escaping, marker token IDs or effort mapping.
- Read-only ninfer-all checkout: 7c80f1553e41c207eff762073f74822accdc832b.
  tools/convert/templates/deepseek_v41/chat_template.jinja has SHA-256
  eb50bd058cc05dff218a6563bb74c56c9218d430e840ab011be9bf786b932ec7.
  This is ninfer-all's stated transcription of the release's encoding.py, NOT
  an official template found in the local HF metadata. Its 34 golden cases in
  tests/fixtures/deepseek_v41/chat_cases.json have SHA-256
  fed97170ead06453623286e254cd9b848778e3110f016cd7a8ea69e87b61a8a6.
- Also inspected ninfer-all's deepseek_output.cpp/.h and
  tests/models/qwen3_5/test_deepseek_frontend.cpp. Its Apache-2.0 LICENSE and
  tools/chat_templates/LICENSE were read. No reference implementation, template
  or fixture is copied into this change; tests consume explicitly supplied files.
- No GGUF, weight tensor or heavy model file was read. Initially no independent
  official encoding.py was available in the local inputs. The user's subsequent
  pinned HF source resolved that evidence gap, as recorded below; the embedded
  GGUF template remains uninspected.

## Follow-up: official release source, same pinned revision

Inspected on the web after the user's source update, without running Python,
downloading weights or porting implementation code:

- deepseek-ai/DeepSeek-V4.1-Flash-1017, revision
  1bae0e1088993b9b82de08f59de5be5a34e42170, encoding/encoding.py and LICENSE.
- LICENSE identifies MIT and Copyright (c) 2023 DeepSeek. Before any future port,
  preserve its copyright and permission notice in the copied/substantial portions
  and arrange the repository's required third-party attribution with the main
  integrator. No official source is copied by this change.
- Inspection agrees on BOS/EOS, role/think markers, DSML leading-space tag names,
  raw string parameters, JSON non-string parameters, thinking effort names and
  system/user/tool-result framing for the shared supported subset. This is source
  inspection, NOT executed differential qualification.
- Official render_reasoning_effort accepts integer budgets 1-100, plus low=50,
  high=75 and max=100. Thus numeric budgets are now VERIFIED protocol, but remain
  UNSUPPORTED by the supplied ninfer-all Jinja and this named-effort adapter.
  There is no official medium keyword in that mapping; medium=62 is still an
  external adapter policy, not an official symbolic effort.
- Official preprocessing normalizes explicit tool namespaces and sorts tool-result
  slots by preceding call IDs. The local Jinja does neither. This adapter rejects
  explicit namespace metadata instead of silently discarding it, and preserves
  already-qualified names as opaque names. It does NOT reorder tool results:
  callers must normalize their order before rendering. Public GeneratedToolCall
  has no separate namespace field, so decoding to a split namespace/name would
  require a deliberate gateway contract.
- Official source additionally supports response-format instructions, image
  processing, tasks/latest_reminder, no-EOS assistant continuations and context
  encoding. These are not equivalent to the subset exposed here. In particular,
  do not claim the local tools-without-system synthetic preamble or empty-history
  behavior equals every official entry point: the official renderer attaches tool
  instructions to system messages and evaluates messages rather than a global
  Jinja preamble. Use explicit system messages for cross-reference tool checks.
- Official encode_arguments_to_dsml also tolerates double-encoded JSON/non-object
  arguments; this adapter intentionally requires an object after a single parse.
  The byte parser here is stricter than permissive official decoding: it validates
  JSON and rejects duplicate DSML parameters instead of reconstructing arbitrary
  argument text. Its rejection behavior is local policy, not upstream grammar.

## Ownership and usage

These are stateless, CPU-side model-private functions, not a new Frontend, Engine,
tokenizer, scheduler, streaming decoder or serving route. They use the existing
public ChatMessage, ToolCall, GeneratedToolCall and ReasoningEffort types and the
existing text::JinjaTemplate evaluator. No Qwen frontend implementation is used.

The integrating frontend owns the compiled Jinja template and supplies it to
render_chat, together with tokenizer-config bytes and owning public messages.
There is deliberately no guessed or hidden fallback template. To reproduce the
verified reference, supply the exact ninfer-all template above. Packaging that
source into an artifact and its applicable licensing/notices remain integration
work, not a modification to shared documents in this isolated task.

make_chat_context validates BOS/EOS and disabled automatic BOS/EOS, concatenates
text parts without trimming, converts assistant argument JSON into ordered JSON
objects, and supplies schemas and thinking options to the existing evaluator.
System/user/assistant/tool roles, multi-turn reasoning retention, grouped user
and tool messages, tool_result wrapping and history DSML serialization come from
the supplied template, not a second serializer. The returned TemplateOutput
retains the evaluator's literal spans; it is NOT a complete PreparedPrompt with
token mappings, cache boundaries or rewrite checkpoints. Timestamp is fixed at
zero; the inspected template does not use time.

resolve_reasoning implements only verified template budgets: default/high 75,
low 50, max 100; explicit thinking off or effort none disables thinking.
Conflicting explicit flags throw. Minimal/medium/xhigh and numeric effort are
NOT silently rounded. The branch prompt mentions medium=62 and arbitrary 1-100;
the actual inspected template accepts only low/high/max. ninfer-all's separate
Qwen adapter rounds medium to high (75), not 62. That policy is not adopted here.

split_reasoning consumes decoded generated bytes AFTER the prompt's think opener.
When the prompt started in reasoning, the first literal </think> separates the
channels, without trimming or Qwen's newline suffix. Without a close, all bytes
remain reasoning and closed is false. With thinking off, everything stays content.
This whole-buffer function is not a safe per-chunk publisher: a partial marker
must remain buffered by the existing OutputSession until token-boundary semantics
are established. EOS stopping and special-token detokenization belong to that
integration and are not implemented by these byte helpers.

## DSML parser contract

parse_dsml_calls accepts one explicitly delimited calls block, optional ASCII
space/tab/CR/LF around structural elements, one or more invoke elements, zero or
more parameters per invoke, and no trailing non-whitespace. It does not search
free text for markers. Call sites must first identify an actual model control
region; do not scan Markdown/code examples and submit them as executable calls.

Supported attributes are exactly name="..." and name="..." string="true|false"
in that order with double quotes. Names are nonempty, without ASCII controls,
DEL, quotes, less-than or greater-than. String values are raw UTF-8 text, including
whitespace, ampersands and quotes; XML entities are NOT decoded. Other values are
parsed as JSON, including arrays, objects, booleans, numbers and null. Call order
and parameter insertion order are retained. The output has no invented call ID;
protocol adapters own IDs, tool-result correlation and schema enforcement.

Complete results alone expose calls. Incomplete input exposes none, including
when a previous invoke is complete. Malformed structure, invalid names/flags,
invalid JSON/UTF-8, duplicate DSML parameter names, empty calls blocks and trailing
content fail atomically with an error category and a byte offset. An incomplete
result means additional bytes may be needed; it is not EOF repair. The byte
offset is the detection cursor, not a JSON parser's inner error location.

Unlike ninfer-all's tolerant parser, this implementation does not convert invalid
JSON into strings, keep the last duplicate parameter, repair truncated markup or
publish a valid prefix of a malformed block. Those are explicit local policies,
not claims about additional model protocol syntax. Missing delimiters are not
escaped or inferred. History arguments containing the raw parameter-close
delimiter in a top-level string are rejected. JSON parsing otherwise uses the
existing nlohmann representation, not lexeme-preserving number storage or a full
JSON Schema validator; duplicate keys inside JSON objects follow its default
last-value behavior. XML attribute variants and delimiter escaping are unverified.

## Qualification handed to the integrator

Main-session verification on 2026-10-26: Release MSVC 19.44 build, DSML checks
and all 34 external chat golden cases plus local policy checks passed. An MSVC
ambiguous JSON/string_view comparison in the test was made explicit before the
successful build. Log: phase3-sidecar-tests-20261026.log in the external project
handoff directory. No GPU, model payload or performance measurement was needed.
The main session registered dedicated chat and DSML test targets. Chat golden
checks require the three external paths above; bare CTest reports skip (77).

- test_frontend_dsml.cpp: link frontend/dsml.cpp and existing nlohmann headers;
  exercise every JSON type, raw Unicode/entities, multiple and empty-parameter
  invokes, every proper byte prefix (including UTF-8 marker splits), malformed
  tails, invalid JSON/UTF-8, duplicate parameters and atomic rejection.
- test_frontend_chat.cpp: link frontend/chat_template.cpp and the existing
  text::JinjaTemplate implementation/dependencies. Run the resulting test with
  these three arguments, in order:
  1. C:/AI/models/deepseek-v4.1/hf-1017/tokenizer_config.json
  2. C:/AI/ninfer-all/tools/convert/templates/deepseek_v41/chat_template.jinja
  3. C:/AI/ninfer-all/tests/fixtures/deepseek_v41/chat_cases.json
  It compares all 34 independent expected strings byte-for-byte, covering
  thinking on/off, efforts, history, tool schemas/results, mid-conversation system
  turns and consecutive users. Additional checks cover unsupported inputs,
  channel splitting, disabled generation prompts and tokenizer framing rejection.
- Use the existing C++20, UTF-8 source settings and dependencies in the single
  authorized build. No additional package is needed. After integration, qualify
  marker token IDs, literal-token handling, special EOS, safe incremental output,
  forced tools, constraint grammars, continuation/prefill, prompt/cache boundaries
  and public Engine/serving round trips separately. These are not covered here.

Developer roles, media, explicit namespace metadata, arbitrary template kwargs
and non-object history tool arguments are rejected/not exposed rather than mapped
by guesswork. No schema,
tokenization, stop-policy or public-Engine compatibility claim is made by these
helpers alone. Add executed differential cases against the now-identified pinned
official encoding.py, including numeric efforts and reversed tool results, during
the integrator's authorized qualification. GGUF metadata remains an independent
protocol comparison to obtain without reading tensor payloads.
