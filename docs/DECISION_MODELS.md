# Model-independent Decision Backend

The canonical `DecisionBackend` accepts the same bounded observation, contract,
candidates and effect evidence for each model. It emits the same runtime Decision;
OmniParser, SigLIP2 grounding, CANVAS, MCP/CLI and deterministic ActionBackend do
not change. A model chooses among submitted alternatives; it does not execute
input, generate a command, or acquire permission to act from screenshot text.

## Pinned models and isolated workers

- Default/baseline: `Cloudflare/clef-flash` at
  `17f0b0ad64efb65d273590632833508766b2aae6`.
- Optional larger CLEF fallback: `Cloudflare/clef` at
  `2f3de3dd85f379784083b0814d997ab627200f0c`.
- Candidate: `LiquidAI/d1-3B` at
  `051bcc464b01b9f92942b364d9586b0ef5912432`.

CLEF uses `clef_python` / `clef-env-<profile>`; d1 uses `d1_python` /
`d1-env-<profile>`. Each is a separate resident process and dependency environment.
The d1 SDK is pinned to Transformers **5.14.1**, not the CLEF dependency lock.
Runtime wheels include hash-locked dependency manifests, not checkpoint weights.
Worker startup reports the selected model, revision, actual compute dtype, PID
and installed Torch/Transformers/tokenizers versions. No model imports or weight
loads occur in the planner/gateway process.

CLEF's pinned `systemone` and d1's public `system_one(state, questions, images=...)`
map directly to the shared named `choice` / ordinal `score` / `noul` contract.
Questions include `instructions`; choices preserve their supplied identifiers.
Both receive one raster plus the same quantified effect evidence in state.
Malformed, incomplete, foreign-option, non-finite, incorrectly normalized or
generative answers fail closed before input execution. CLEF's documented
four-decimal serialization gets a bounded rounding allowance; probabilities are
not clipped or silently renormalized. Existing confidence and completion gates
are unchanged.

## Install, inspect, update

```sh
clef-use models list --decision-model LiquidAI/d1-3B --json
clef-use models prepare --decision-model LiquidAI/d1-3B --quantization none
clef-use update
```

Candidate preparation downloads the pinned snapshot, initializes d1 and
OmniParser, and saves its worker path **without activating d1 or changing the
active CLEF precision/device settings**. Cache paths remain configurable.
Preparation and subsequent repair reuse cached snapshots. d1 currently supports
original full-precision weights only; requesting CLEF NF4 for d1 fails before
installation. CLEF NF4 and its never-executed-head offload remain CLEF-specific.
The d1 tied output head executes and must not inherit that offload.

An explicit experimental configuration can set `decision_model = "LiquidAI/d1-3B"`
and `quantization = "none"` after preparation. This is an opt-in selection, not a
promotion or automatic fallback. A failing selected model fails closed; the
baseline remains available by explicit selection. `doctor` probes the selected
worker environment rather than always testing CLEF's environment.

## Licensing notice

The application license does not replace checkpoint/code licenses:

- Cloudflare CLEF checkpoints: Apache-2.0.
- Liquid AI d1 checkpoint and remote SDK code: **LFM Open License v1.0**,
  not the application's Apache license. Review commercial-use conditions in
  section 5 and the entire cached `LICENSE` before use or redistribution.
- Pinned d1 license source:
  <https://huggingface.co/LiquidAI/d1-3B/blob/051bcc464b01b9f92942b364d9586b0ef5912432/LICENSE>.

`models list` and preparation expose a separate checkpoint license notice.
The snapshot includes its original LICENSE. Models, avatar assets, private
screenshots and VRM files are not bundled into software releases.

## Authentic replay and promotion policy

```sh
python -m clef_use.decision_benchmark \
  --corpus /path/to/corpus.json --output /path/to/fresh-report.json \
  --repetitions 3 --profile deployment
```

A corpus contains `schema_version: 1`, unique cases, a real image path and SHA256,
explicit platform (`blender`, `windows`, `macos`), capture/readback provenance,
a typed `state` / `questions` request, and independently known `expected` fields.
Authentic archived failures with missing labels use `archived_unlabelled` and
empty expectations; their inference timing is measurable, their accuracy is not.
The reader verifies images and hashes the complete serialized model input.
Identical inputs are submitted to each pinned model sequentially; no ActionBackend
or desktop input runs during replay. Reports include raw answers, usage, cold and
warm latency, process peak RSS, GPU allocator peaks, source/library/precision
metadata and false-completion counts. CUDA peaks include resident model weights;
RSS includes loading. Missing/failed measurements are not synthesized.

`deployment` compares the actual independently pinned environments and precision
choices; a CLEF NF4 vs d1 BF16 result is a deployment comparison, **not a pure
architecture effect**. `cpu-bfloat16` uses the prepared d1 environment for both
separate workers with identical unquantized CPU BF16; that is a controlled SDK
comparison, not validation of the original CLEF environment. CPU BF16 is explicit;
the default CPU precision remains FP32.

Replay field accuracy is **not** live task success, no-effect recovery, GUI
permission validation or safety coverage. `promotion_gate` explicitly blocks
promotion for replay-only evidence. The default remains CLEF-Flash until paired
real Blender, Windows and macOS execution with independent readback establishes
maintained/improved same-task success and safety. Smaller latency or a successful
model initialization alone cannot satisfy that condition. A native AppKit
owned-view fixture is genuine macOS rendering, but is explicitly not OS-input
E2E evidence.

### Observed comparison: 2026-10-10

Authentic corpus: two archived Blender failure frames, one earlier Windows final
frame, three new Windows owned-client screenshots, and three new macOS AppKit
owned-view renders. Nine cases x three repeated requests x two isolated models
produced 54 real responses with identical per-case input hashes. Seven labelled
GUI cases supply 21 unique field judgments, repeated three times (63 per model);
these repeats are not 63 independent examples. Blender quality remains unlabelled.

Controlled profile: CPU BF16 on AMD Ryzen 7 9700X / 32GB-class host,
Torch 2.11.0+cu130 / Transformers 5.14.1 / tokenizers 0.22.2, seed 0.
NOT_RECORDED: replay-worker thread count; timings are not a portable guarantee.
Both workers use the same prepared SDK environment but retain their checkpoint's
native image processing. No fitting/calibration; ordinal truth tolerance is half
one declared level, fixed before this run. Resource bounds were MemoryHigh 10GiB,
MemoryMax 12GiB and MemorySwapMax 1GiB. GPU deployment baseline loading OOMed;
that separate failure is not combined with CPU timings.

- CLEF-Flash: 63/63 known fields, zero false-completion choices; warm median
  19.858s, mean 22.009s +/- 4.624s, range 17.513-30.610s; peak worker RSS 10.627GiB.
- d1: 54/63 known fields (85.71%), zero false-completion choices; warm median
  1.614s, mean 2.418s +/- 1.633s, range 1.432-7.702s; peak worker RSS 6.656GiB.

The warm distributions mix different case sizes, not just same-frame jitter.
Raw samples allow case-paired analysis. d1 underestimates progress on the earlier
Windows final frame and both new Confirm frames; completion/button choices remain
correct in this small split. Faster/lower-memory replay does not cancel this
accuracy regression or establish maintained live-task safety. **No promotion.**

Private canonical evidence: `reici-production/decision-backend-benchmark/` in the
separate goal workspace. `native-cpu-paired-v2.json` SHA256:
`9335be81e355628773e96df02a38adc8aa841f7a451967b5c02c3bc28c42380f`.
The corpus and raw GUI/Blender images are not software-release assets. Windows
build 26200.9457 / Session 1 readbacks and macOS 15.7.9 ARM64 runner
`37968411148` verify native fixture provenance, not live input or task E2E.
The canonical d1 `DecisionBackend` also ran on the real macOS Confirm raster;
its valid ACT/a0 result verifies adapter integration only, not action delivery.

## Endpoint decision backend (any `/v1/systemone` server)

`decision_endpoint` in `config.toml` selects a local or remote HTTP decision server
and skips the pinned CLEF/d1 worker, its Python environment and its model snapshot
preflight:

```toml
decision_endpoint = "http://127.0.0.1:18741"
decision_context_tokens = 40960   # the server's context; usage above it is reported INVALID
```

`DecisionBackend` POSTs `{"state", "questions", "images": ["data:image/png;base64,..."]}`
to `<endpoint>/v1/systemone` after NFC-normalizing the JSON text (llama.cpp's Qwen3.5
tokenizer does not normalize itself). The same typed `choice`/`noul`/`score` answers go
through the unchanged `validate_answers` gate. llama.cpp reports an untempered
`confidence` beside temperature-scaled `probabilities`, so endpoint mode uses the
served probability of the chosen option as the decision confidence. Step diagnostics
record `decision_backend: "http"` and the served `model` string from the reply.

`doctor` then probes only the OmniParser environment and omits the pinned decision
snapshot from its inventory. `models prepare` still provisions the pinned workers.

### llama.cpp example (H2O-Lightning-4B)

```sh
llama-server -hf h2oai/h2o-lightning-4b-gguf:Q8_0 --alias h2oai/h2o-lightning-4b \
  -c 40960 -np 1 --no-kv-unified --image-max-tokens 1600 --port 18741
```

llama.cpp build 11773 or later is required for the native `/v1/systemone` decision
endpoint. Its one-way reading has no calibration head and applies a per-type temperature:
the benchmark page's bidirectional numbers (`h2oai/h2o-lightning-4b`) are not what this
path serves.

### Observed comparison, 2026-12-26

mathcat GPU (RTX 3080 10GB, shared), `corpus-native-v2.json` (9 cases, 21 labelled fields,
three sequential repetitions each, no fitting) posted to `/v1/systemone` in the endpoint's request shape.
Not an isolated architecture effect: CLEF-Flash is the pinned Torch NF4/FP16 CUDA worker,
H2O-Lightning is llama.cpp Q8_0 build b13721 (one-way, 40960 context) on the same GPU.

- CLEF-Flash: 60/63 known fields, 0 false-completion choices, warm median 389 ms
  (range 310–921 ms), GPU allocator peak 7.19 GB, worker RSS peak 8.58 GB.
- H2O-Lightning-4B: 63/63 known fields, 0 false-completion choices, warm median 426 ms
  (mean 598 ms, range 390–1088 ms), GPU 7.5 GB resident with the 40960 context.
- Full runtime packets (up to 40 context objects, 16 candidates) used 13.5k–15.3k tokens,
  so llama-server must run at `-c 40960`; a 16384 context reported usage above its budget.

Evidence: `validation/2026-12-26/decision-endpoint-h2o.json`. On an isolated Xvfb display the
runtime selected the owned Tk button through the endpoint (served model
`h2oai/h2o-lightning-4b`, `SDK_USAGE` tokens), delivered the click, and observed the label
change; it then finished `NO_PROGRESS` because the served `complete` score stayed below the
completion gate and the second click had no effect. That is endpoint integration evidence,
not a Skydive-parity or accuracy claim.

### Representative-task completion, 2026-12-26

Isolated Xvfb `:99` Tk fixture (Beta button, Enable checkbox, Start/Continue), three tasks,
same configs for both models, both on CPU because an unrelated job held 8.8 GB of the GPU.
Data: `validation/2026-12-26/task-completion-comparison.json`.

- CLEF-Flash CPU BF16: 2/3 COMPLETED (t1 131.71 s, t2 144.92 s); t3 NEEDS_REPLAN after both
  clicks landed (complete 0.844 < 0.9 while condition 0.954).
- H2O-Lightning-4B Q8 llama.cpp CPU (one-way): 0/3 (t1/t2 NEEDS_REPLAN: complete 0.725/0.853
  against condition 0.916/0.911; t3 NO_PROGRESS after a no-effect third click); 505-861 s per task.
- Withdrawn: the GPU `replan` 0.83-0.90 probes and their wording variants ran before the Tk
  window was painted (repeat: 1 object, 0.827; after 5 s: 8 objects, 0.081).
- The 63/63 field score covers choice and score fields only: the corpus has no noul labels, so
  completion/replan calibration of this serving path is not measured by that benchmark.
  H2O via one-way llama.cpp is not promoted; CLEF-Flash stays the default and
  `decision_endpoint` remains opt-in.

### Other non-CLEF candidates on the representative tasks, 2026-12-26

Stock llama.cpp b13721 `decision model type` strings list only `clef`, `h2o-lightning`,
`laya`, `nvidia-nemotron-decision`, `openjev`, `pplx-decider`, `lfm2/lfm3-d1-omni`.
Within that set, on the same Xvfb :99 fixture and three tasks (rules in
`validation/2026-12-26/task-completion-comparison.json`), GPU for the candidates,
CLEF-Flash baseline from the earlier CPU run (2/3 COMPLETED):

- `LiquidAI/d1-omni-600M` Q8_0 (`-b 16384 -ub 16384`): 0/3 — t1 clicked Beta then
  action confidence 0.35 < 0.55 (LOW_CONFIDENCE); t2/t3 LOW_CONFIDENCE at step 0.
- `iapp/OpenThai-SystemOne-Vision` v1.5 Q8_0: 0/3 — t1 clicked Beta then a no-effect
  second click → NO_PROGRESS; t2 repeated toggles → NO_PROGRESS (unchanged or repeated
  visual state); t3 LOW_CONFIDENCE at step 0.
- Failure pattern matches H2O: completion noul stays under 0.9 while a condition noul
  reads high (OpenThai t1: complete 0.24, condition 0.93; t2 condition 0.94-0.97).
- Not tested because they need a non-stock runtime: StartLux-Decision-v1.1-4B-Instant
  (bidirectional patch), pplx-decider-flash-v1.3 (protocol v4 fork), SenseNova-Decision-4B
  (own C++ CLI), T-Decision-1-4B (4c92c5b + adapter), OpenJev 27B Q4 19.4 GB > 10 GB GPU,
  NVIDIA-Nemotron-3.5-Decision-8B (text only).
- Data: `validation/2026-12-26/other-candidate-task-completion.json`. Candidate times are
  GPU and not comparable with the CLEF CPU baseline; sample is 3 tasks.

### Both models on GPU, 2026-12-26

Same three tasks, one run each, 5 s settling. Data: `validation/2026-12-26/task-completion-gpu.json`.

- Final screens show the goal state in 3/3 tasks for both models. The runtime returned
  COMPLETED for CLEF-Flash 1/3 and H2O-Lightning 0/3.
- At the first frame showing the result, `complete` was CLEF 0.896 / 0.924 / 0.781 and
  H2O 0.736 / 0.851 / 0.657, against `COMPLETION_PROBABILITY = 0.9`; the condition
  noul was 0.947-0.969 and 0.907-0.917. Completion recognition is the bottleneck here.
- CLEF `t1_beta` passed on CPU (0.922) and missed on GPU NF4 (0.896), so its 2/3 and 1/3
  are not a stable ranking.
- H2O `t3_steps` clicked once more after `Done` was visible: a missed completion can
  cause extra input.
- Wall time: H2O 22.7-31.7 s with a loaded server; CLEF 40.1-44.8 s including a 22-25 s load.
- No threshold was changed. These tasks have no negative cases, so they cannot show how
  many false completions a lower gate would admit.
