# Development log

Chronological record of implementation decisions and bugs found during the initial build.
Kept honest and specific rather than a marketing summary — future contributors debugging a
weird edge case should be able to find "oh, that's why" here.

## Environment at the start

Empty repository (`LICENSE`, `.gitignore` only). Python 3.11.4, torch 2.3.1+cpu, safetensors
0.4.3 already available; `transformers`/`peft`/`datasets`/`hypothesis` not installed. The
brief specified torch `>=2.4`; rather than force an upgrade in an environment that already had
a working, tested 2.3.1, `pyproject.toml` declares `>=2.3` — see docs/compatibility.md.

## Real bugs found and fixed during implementation (not hypothetical)

1. **`Optimizer.step` monkeypatching silently never fired.** The first version of
   `runtime/hooks.py` patched `torch.optim.Optimizer.step` directly. Every concrete optimizer
   (`SGD`, `AdamW`, ...) overrides `step` itself, so the base-class patch was dead code —
   `ferret smoke`/`ferret monitor` observed zero steps. Found by actually running `ferret
   smoke examples/custom_pytorch.py --steps 20` and noticing `events.jsonl` had no
   `optimizer_step` entries. Fixed by switching to PyTorch's public
   `register_optimizer_step_pre_hook`/`register_optimizer_step_post_hook` API, which every
   optimizer subclass calls through automatically.
2. **`argparse.REMAINDER` swallowed subsequent flags.** `runtime/bootstrap.py`'s argument
   parser put the target script positional before `--output-dir`/`--max-steps`; `REMAINDER`
   greedily consumed everything after the script path, including the flags meant for the
   bootstrap itself. Fixed by constructing the subprocess command line with flags before the
   positional.
3. **`NO_GRADIENT` only fired when *every* trainable parameter lacked a gradient**, missing
   the common case (a `.detach()` on one branch) where only some do. Found via
   `fixtures/no_gradient`, which has a `head` that still trains normally alongside a detached
   `body`. Fixed in both `probes/learning.py` and `runtime/sentinels.py`.
4. **Runtime monitoring couldn't see `NO_PARAMETER_UPDATE`-via-omission at all** — a real
   architectural gap, not a one-line bug: `ferret monitor`/`ferret smoke <script>` only
   observe `optimizer.step()`, never the model object, so "a trainable parameter was never
   given to any optimizer" is invisible to that vantage point. First addressed with a
   best-effort `gc.get_objects()` scan run from inside the first observed step (while the
   model is still on the call stack — running it at `monitor()` `__exit__` is too late, since
   by then a `def main():`-shaped script's locals have already been garbage-collected via
   refcounting). That first version had its own real bug, caught by the test suite itself:
   `gc.get_objects()` sweeps *every* live object in the process, not just ones related to the
   current training run, so `tests/integration/test_runtime_monitor.py`'s
   `test_monitor_observes_clean_training` started failing — but only when run after other
   tests in the same process, never in isolation. Root cause: an unrelated `nn.Parameter` left
   alive by an earlier test (or, in real usage, a frozen teacher model, or a leftover notebook
   cell) got flagged as "uncovered." Fixed by rescoping the scan to objects reachable from
   local variables on the call stack (`sys._getframe`, walking `f_locals` plus one level of
   attribute access for the common `self.model = ...` pattern) instead of the whole heap —
   see `OptimizerStepInterceptor._scan_uncovered_trainable_parameters`. Still best-effort, and
   documented as such — see docs/limitations.md — but no longer capable of flagging objects
   with no relationship to the code that's actually running.
5. **Windows legacy console (cp1252) crashed on Unicode output.** `ferret demo` raised
   `UnicodeEncodeError` from inside Rich's Windows-specific renderer on `→`/`✓`/`✗`/`⚠`/em-dash
   characters used in report formatting. Fixed by keeping all Ferret-authored terminal strings
   ASCII-only, plus a defense-in-depth `sys.stdout.reconfigure(errors="replace")` for
   third-party data embedded in messages.
6. **Rich markup silently ate literal `[...]` in finding messages.** A message like
   `target_modules=['query', 'value']` or an install hint like
   `` `ferret-verify[transformers,peft]` `` got parsed as Rich markup tags and silently
   stripped/garbled in terminal output — no crash, just wrong/misleading text. Fixed by
   escaping all dynamic content (`rich.markup.escape`) before it reaches `console.print`/
   `Table.add_row`.
7. **`ferret differential`'s output table was always empty.** `reporting/terminal.py`'s
   `render_report` only iterated `report.check_results`, never `report.comparisons` — so any
   command that only populates `comparisons` (differential testing) rendered nothing even on
   a real, meaningful result. Fixed by rendering both.
8. **`ferret reproduce` doubled the fixture path** when combining a relative script path with
   `cwd=<fixture dir>` in the subprocess call. Fixed by resolving to an absolute path first.
9. **Weights-with-no-config directories were misclassified**, so the intended "warn when a
   checkpoint directory has weights but no config.json" check never fired for the exact case
   it was meant to catch (`artifacts/manifests.py`'s `_classify` labels a no-config weights
   directory as `"export"`, and the warning was originally gated on `kind == "checkpoint"`).
   Found via `fixtures/malformed_manifest`. Fixed by keying the warning on "has weights and no
   config," independent of the `kind` classification.
10. **`ferret check` would have silently violated "offline by default."** `_load_tokenizer_and_model`
    called `AutoTokenizer.from_pretrained`/`AutoModel.from_pretrained` unconditionally whenever
    `model.path`/`tokenizer.path` were set — including a bare Hugging Face Hub id like `gpt2`,
    which those functions resolve over the network. That directly contradicts the "offline by
    default" guarantee this project advertises. Caught while manually re-testing the release
    checklist (checking whether `--offline` was actually wired into any command — it wasn't).
    Fixed by refusing to load a non-local `model.path`/`tokenizer.path` unless `--online` is
    passed, and by giving `ferret check`/`ferret demo` the `--format`/`--output`/`--verbose`
    flags every other command already had (`demo` previously accepted none of them at all).
11. **`check_sequence_length` reused the `SUSPICIOUS_SUPERVISION_RATIO` finding code** for an
    unrelated "example exceeds max_seq_length" warning — a genuinely different failure mode
    with a different fix, wrongly sharing a code that `constants.py`'s own docstring says is
    part of a stable, meaningful contract. Anything filtering/aggregating by finding code
    (a SARIF rule, a catalog entry, `ferret catalog search`) would have silently conflated the
    two. Fixed by adding a dedicated `TRUNCATION_RISK` code.
12. **A global `gc.get_objects()` scan for uncovered trainable parameters caused real test
    pollution — and would misfire in real usage.** After fixing bug #4, the first version of
    `_scan_uncovered_trainable_parameters` swept every live object in the process for
    `nn.Parameter`s. `tests/integration/test_runtime_monitor.py::test_monitor_observes_clean_training`
    started failing, but *only* when run after other tests in the same pytest process, never
    alone — a classic test-pollution signature. Root cause: the scan can't distinguish "a
    parameter belonging to this training run" from "any trainable parameter alive anywhere,"
    which would also misfire on legitimate real-world cases like a frozen teacher model kept
    alive for a knowledge-distillation comparison. Fixed by rescoping the scan to objects
    reachable from local variables on the call stack (`sys._getframe`) instead of the whole
    heap.
13. **`ferret.yaml.example`'s `explain: provider: off` failed to load** — `off` is an
    unquoted YAML 1.1 boolean literal (parses as `False`), not the string `"off"` the schema
    expects. This is the exact syntax the original project brief itself used, so it's a very
    natural mistake for any user to make, not a contrived edge case. Fixed the example file
    (quote it: `provider: "off"`) and, since the mistake is so natural, also added a pydantic
    validator that coerces a YAML `False` back to `"off"` so the confusing "expected
    'off'|'local'|'remote', got False" error can't surface to a user who wrote it unquoted.
14. **The test suite (and any real `ferret reproduce` run that writes a safetensors file)
    depended on an undeclared dependency, invisible until CI ran on a clean machine.**
    `safetensors.torch.save_file()` imports `numpy` internally
    (`safetensors/torch.py`'s `_to_ndarray`) but `safetensors` doesn't declare `numpy` as its
    own dependency, and Ferret's `pyproject.toml` didn't either. Numpy happened to already be
    installed in the development environment (as a stray global package, unrelated to this
    project), so every local test run passed silently. The first GitHub Actions run on a clean
    Ubuntu runner failed nine tests with `ModuleNotFoundError: No module named 'numpy'` —
    including `test_manifest_generates_json`, which is exactly the kind of thing a real user
    hits running `ferret reproduce fixtures/missing_shard` (which calls `save_file` to build
    its fixture) on a machine that never happened to have numpy installed for an unrelated
    reason. This is the textbook argument for actually running CI on a clean environment
    rather than trusting "it passed locally": a dependency that's silently present by
    accident is invisible until it isn't. Fixed by declaring `numpy>=1.24,<3.0` as a core
    dependency.

## Round 2: verifying the transformers/peft/trl integrations against the real libraries

Everything above was verified with real `torch`/`safetensors` but duck-typed fakes for
`transformers`/`peft`/`trl` (those packages were never installed in the original build
environment). Installing them for real (in an isolated venv, after the global environment got
corrupted by an interrupted background install and had to be cleaned up separately) surfaced
four more real bugs on the very first attempt to run `examples/transformers_peft.py`:

15. **`render_batches_from_messages` called `apply_chat_template` one message at a time**,
    which broke immediately against a real, alternation-enforcing chat template
    (`hf-internal-testing/tiny-random-LlamaForCausalLM`'s Llama-style template): a
    single-element `[assistant_message]` list starts with role `assistant`, which the
    template's Jinja code rejects with `"Conversation roles must alternate
    user/assistant/user/..."`. Every message after the first would have failed this way.
    Fixed by rendering the *full* conversation once, plus every growing prefix of it, and
    attributing each message's tokens by diffing prefix lengths — this preserves full
    conversational context on every `apply_chat_template` call, satisfying templates that
    validate structure across the whole list. Verified correct (including multi-turn) against
    the real template: exactly and only the assistant turns end up unmasked.
16. **`apply_chat_template(tokenize=True)`'s return type differs across transformers
    versions**: older releases return a bare `list[int]`; transformers 5.16 (installed fresh)
    returns a dict-like `BatchEncoding` with an `input_ids` key. The code assumed the former
    unconditionally and stored the whole `BatchEncoding` object as `Batch.input_ids`, which
    later crashed with `TypeError: argument 'ids': 'tokenizers.Encoding' object cannot be
    interpreted as an integer` the first time anything tried to decode it. Fixed with a small
    helper that detects and unwraps a dict-like result rather than assuming one shape.
17. **The real tokenizer was loaded but never actually used.** `ferret check`'s `_load_batches`
    call happened *before* `_load_tokenizer_and_model`, so `dataset.format: messages` batches
    were always built with the offline hash-based approximation, even when `tokenizer.path`
    pointed at a real, successfully-loaded tokenizer with a real chat template. This silently
    defeated the entire point of `check_zero_supervision`/`check_input_label_shape` for
    messages-format datasets: they'd check the *fake* tokenization, never the real one a model
    would actually see. Fixed by reordering `check` (and `inspect-batch`, which had the same
    gap) to load the tokenizer first and pass it into `_load_batches`, which now calls
    `render_batches_from_messages` when a real tokenizer is available.
18. **`examples/trl_sft.py` crashed immediately** with `ValueError: Your setup doesn't support
    bf16/gpu. You need to assign use_cpu if you want to train the model on CPU.` —
    `transformers.TrainingArguments` (which `trl.SFTConfig` extends) defaults to assuming a
    GPU is available. Fixed by passing `use_cpu=True` explicitly. Once fixed, the example ran
    end to end: a real `SFTTrainer` run, observed transparently by `ferret.monitor()` with zero
    TRL-specific code, produced a correct `report.json` (10 real optimizer steps, no sentinels
    triggered) — validating the architecture's central claim that runtime monitoring needs no
    per-framework integration since it hooks the optimizer, not the trainer.

A fifth, smaller robustness gap surfaced along the way (not from the HF libraries
themselves, but from a broken transitive dependency encountered while getting them
installed): `EnvironmentSnapshot._optional_version()` only caught `ImportError` when probing
for an optional package's version. A present-but-broken install (one of its own dependencies
failing an internal version check, raising something other than `ImportError`) would have
crashed *every* `Report`/`RunManifest` construction, not just the version probe. Fixed by
catching broadly there — purely informational metadata should never be able to take down
something load-bearing.

All nineteen were found by actually running the CLI/fixtures/examples end-to-end during
implementation, not by code review alone — which is itself the argument for `ferret
smoke`/`ferret monitor` existing: mechanical bugs like these are exactly the class of thing that's easy to write, easy
to miss in review, and immediately obvious once you run real steps and check real invariants.
