"""Ferret's command-line interface."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from ferret.artifacts.adapters import inspect_adapter
from ferret.artifacts.checkpoint import inspect_checkpoint
from ferret.artifacts.manifests import build_manifest, write_manifest
from ferret.catalog.registry import CATALOG
from ferret.catalog.search import search as catalog_search
from ferret.checks.base import Batch, CheckContext
from ferret.checks.registry import run_all_checks
from ferret.config import FerretConfig, load_config
from ferret.constants import ExitCode
from ferret.differential.runner import run_differential
from ferret.errors import ConfigurationError, FerretError, UnsupportedOperationError
from ferret.explain.templates import explain_finding
from ferret.integrations.datasets import load_jsonl
from ferret.models import CheckResult, ComparisonResult, Finding, Report, RunManifest
from ferret.reporting.html import to_html
from ferret.reporting.json_report import to_json
from ferret.reporting.sarif import to_sarif
from ferret.reporting.terminal import render_report

for _stream in (sys.stdout, sys.stderr):
    # Defense in depth: some Windows terminals default to a narrow codepage (cp1252)
    # that raises on non-ASCII output instead of degrading gracefully. Ferret's own
    # strings are kept ASCII-only, but this keeps third-party/user data (e.g. dataset
    # paths, model names) in Finding messages from ever crashing report rendering.
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(errors="replace")
        except (ValueError, OSError):
            pass

app = typer.Typer(add_completion=False, help="Find what broke before your model wastes compute.")
catalog_app = typer.Typer(help="Browse Ferret's regression catalog.")
app.add_typer(catalog_app, name="catalog")

console = Console()
err_console = Console(stderr=True)

FormatOption = typer.Option("terminal", "--format", help="terminal | json | sarif | html")
OutputOption = typer.Option(
    None, "--output", help="Write the report to this path instead of stdout."
)
VerboseOption = typer.Option(False, "--verbose", help="Include passing checks in terminal output.")
OfflineOption = typer.Option(
    True, "--offline/--online", help="Refuse any operation that requires network access."
)


def _build_report(
    command: str,
    config: FerretConfig,
    check_results: list[CheckResult],
    comparisons: list[ComparisonResult] | None = None,
) -> Report:
    return Report(
        run=RunManifest(command=command, config_path=None),
        check_results=check_results,
        comparisons=comparisons or [],
    )


def _emit_and_exit(
    report: Report, fmt: str, output: str | None, verbose: bool, block_on: list[str]
) -> None:
    if fmt == "terminal":
        target_console = Console(file=open(output, "w", encoding="utf-8")) if output else console
        render_report(report, console=target_console, verbose=verbose)
        if output:
            target_console.file.close()
    elif fmt == "json":
        text = to_json(report)
        _write_or_print(text, output)
    elif fmt == "sarif":
        text = json.dumps(to_sarif(report), indent=2)
        _write_or_print(text, output)
    elif fmt == "html":
        text = to_html(report)
        _write_or_print(text, output)
    else:
        err_console.print(f"[red]Unknown format '{fmt}'. Use terminal|json|sarif|html.[/red]")
        raise typer.Exit(ExitCode.INVALID_INPUT)

    raise typer.Exit(report.exit_code(block_on))


def _write_or_print(text: str, output: str | None) -> None:
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        print(text)


def _fail_config_error(e: ConfigurationError) -> None:
    err_console.print(f"[red]{e.render()}[/red]")
    raise typer.Exit(ExitCode.INVALID_INPUT)


def _fail_unsupported(e: UnsupportedOperationError) -> None:
    err_console.print(f"[yellow]Unsupported: {e.message}[/yellow]")
    raise typer.Exit(ExitCode.UNSUPPORTED)


def _fail_internal(e: Exception) -> None:
    err_console.print(f"[red]Internal error: {e}[/red]")
    raise typer.Exit(ExitCode.INTERNAL_ERROR)


def _resolve_config(path: str) -> FerretConfig:
    p = Path(path)
    if p.suffix in (".yaml", ".yml"):
        return load_config(p)
    candidate = Path.cwd() / "ferret.yaml"
    if candidate.exists():
        return load_config(candidate)
    raise ConfigurationError(
        f"'{path}' is not a .yaml config, and no ferret.yaml was found in the current directory.",
        field_path="<config>",
        invalid_value=path,
        expected="a path to a ferret.yaml config file",
        example="ferret check ./ferret.yaml  (see ferret.yaml.example)",
    )


def _load_batches(config: FerretConfig, tokenizer: object | None = None) -> list[Batch]:
    """Loads sampled examples as framework-agnostic `Batch`es.

    For `dataset.format: messages`, a real `tokenizer` (loaded by `_load_tokenizer_and_model`)
    is used to render the actual chat template via
    `ferret.integrations.transformers.render_batches_from_messages` -- this matters: without
    it, supervision-mask checks would run against an approximated, hash-based fake
    tokenization instead of what the model will actually see. Falls back to that
    approximation only when no real tokenizer is available, so `check`/`inspect-batch` still
    work fully offline with no `transformers` install.
    """
    if not config.dataset.path:
        return []
    path = Path(config.dataset.path)
    if not path.exists():
        raise ConfigurationError(
            f"Dataset path does not exist: {path}",
            field_path="dataset.path",
            invalid_value=str(path),
        )
    ignored_id = config.training.ignored_label_id
    rows = list(load_jsonl(path, max_samples=config.dataset.max_samples))

    batches: list[Batch] = []
    message_rows: list[dict] = []
    for i, row in enumerate(rows):
        if "input_ids" in row:
            batches.append(
                Batch(
                    input_ids=row["input_ids"],
                    labels=row.get("labels"),
                    attention_mask=row.get("attention_mask"),
                    source_index=i,
                )
            )
        elif config.dataset.format == "messages" and "messages" in row:
            message_rows.append(row)

    if message_rows and tokenizer is not None:
        from ferret.integrations.transformers import render_batches_from_messages

        batches.extend(
            render_batches_from_messages(
                tokenizer, message_rows, config.training.max_seq_length, ignored_id
            )
        )
    elif message_rows:
        # No tokenizer available -- approximate with a deterministic whitespace tokenizer so
        # `check`/`inspect-batch` still work fully offline. See docstring above.
        for i, row in enumerate(message_rows):
            text = " ".join(m.get("content", "") for m in row["messages"])
            tokens = [hash(w) % 30000 for w in text.split()]
            labels = [
                (t if m.get("role") == "assistant" else ignored_id)
                for m in row["messages"]
                for t in [hash(w) % 30000 for w in m.get("content", "").split()]
            ]
            batches.append(Batch(input_ids=tokens, labels=labels, text=text, source_index=i))
    return batches


def _is_local_path(path: str) -> bool:
    return Path(path).exists()


def _load_tokenizer_and_model(
    config: FerretConfig, offline: bool = True
) -> tuple[object | None, object | None, list[Finding]]:
    """Best-effort tokenizer/model loading for `ferret check`, guarded so the command still
    works (with tokenizer/model checks reporting 'unsupported') when `transformers` isn't
    installed or no path is configured.

    Offline by default (see docs/privacy.md): a `tokenizer.path`/`model.path` that isn't an
    existing local path looks like a Hugging Face Hub model id, and
    `AutoTokenizer.from_pretrained`/`AutoModel.from_pretrained` would silently reach out to
    the network to resolve it. With `offline=True` (the default), that's refused with an
    explicit `UNSUPPORTED_OPERATION` finding instead of happening silently; pass `--online` to
    allow it.
    """
    from ferret.integrations import transformers as tf_integration

    findings: list[Finding] = []
    tokenizer = None
    model = None

    if config.tokenizer.path:
        if offline and not _is_local_path(config.tokenizer.path):
            findings.append(
                Finding.make(
                    "UNSUPPORTED_OPERATION",
                    status="unsupported",
                    component="tokenizer",
                    severity="info",
                    message=(
                        f"tokenizer.path '{config.tokenizer.path}' is not a local path; "
                        "loading it would require network access. Pass --online to allow this, "
                        "or point tokenizer.path at a local directory."
                    ),
                )
            )
        else:
            try:
                tokenizer = tf_integration.load_tokenizer(config.tokenizer.path)
            except Exception as e:  # noqa: BLE001 - a load failure is reported, not fatal to `check`
                findings.append(
                    Finding.make(
                        "UNSUPPORTED_OPERATION",
                        status="unsupported",
                        component="tokenizer",
                        severity="info",
                        message=f"Could not load tokenizer from '{config.tokenizer.path}': {e}",
                    )
                )

    if config.model.path:
        if offline and not _is_local_path(config.model.path):
            findings.append(
                Finding.make(
                    "UNSUPPORTED_OPERATION",
                    status="unsupported",
                    component="model",
                    severity="info",
                    message=(
                        f"model.path '{config.model.path}' is not a local path; loading it "
                        "would require network access. Pass --online to allow this, or point "
                        "model.path at a local directory."
                    ),
                )
            )
        else:
            try:
                model = tf_integration.load_model(config.model.path, task=config.model.task)
            except Exception as e:  # noqa: BLE001
                findings.append(
                    Finding.make(
                        "UNSUPPORTED_OPERATION",
                        status="unsupported",
                        component="model",
                        severity="info",
                        message=f"Could not load model from '{config.model.path}': {e}",
                    )
                )

    return tokenizer, model, findings


@app.command()
def demo(
    format: str = FormatOption,
    output: str | None = OutputOption,
    verbose: bool = typer.Option(
        True, "--verbose/--quiet", help="Include passing scenarios in terminal output."
    ),
) -> None:
    """Run Ferret's offline, dependency-free demo (no network, GPU, or model download)."""
    from ferret.demo import run_demo

    if format == "terminal" and not output:
        console.print("[bold]Ferret demo[/bold] - 4 synthetic scenarios, fully offline.\n")
    results = run_demo()
    report = _build_report("demo", FerretConfig.default(), results)
    _emit_and_exit(report, format, output, verbose, ["critical", "error"])


@app.command()
def check(
    path: str = typer.Argument(
        ..., help="Path to ferret.yaml, or a script (looks for sibling ferret.yaml)."
    ),
    format: str = FormatOption,
    output: str | None = OutputOption,
    verbose: bool = VerboseOption,
    offline: bool = OfflineOption,
) -> None:
    """Run static dataset/tokenizer/supervision/model contract checks.

    When `model.path`/`tokenizer.path` are set in the config, point at an existing local
    directory, and `transformers` is installed, this also loads the real tokenizer/model,
    enabling adapter-attachment and trainable-parameter checks (not just dataset/supervision
    checks). Without `transformers`, without those paths configured, or when a path isn't
    local and `--offline` (the default) is in effect, those checks report `unsupported`
    rather than being silently skipped -- and, in the not-local case, rather than silently
    reaching out to the network. Pass `--online` to allow loading from a Hugging Face Hub id.
    """
    try:
        config = _resolve_config(path)
        # Tokenizer must load before batches: dataset.format "messages" batches are rendered
        # with the real chat template when a tokenizer is available (see _load_batches).
        tokenizer, model, load_findings = _load_tokenizer_and_model(config, offline=offline)
        batches = _load_batches(config, tokenizer=tokenizer)
        ctx = CheckContext(config=config, batches=batches, tokenizer=tokenizer, model=model)
        results = run_all_checks(ctx)
        if load_findings:
            results.append(
                CheckResult(
                    name="load_tokenizer_and_model",
                    component="model",
                    status="unsupported",
                    findings=load_findings,
                )
            )
    except ConfigurationError as e:
        _fail_config_error(e)
        return
    except Exception as e:  # noqa: BLE001
        _fail_internal(e)
        return

    report = _build_report("check", config, results)
    _emit_and_exit(report, format, output, verbose, config.checks.block_on)


@app.command(name="inspect-batch")
def inspect_batch(
    path: str = typer.Argument(...),
    format: str = FormatOption,
    output: str | None = OutputOption,
    offline: bool = OfflineOption,
) -> None:
    """Print sampled examples with a valid/ignored label mask visualization.

    Uses the real tokenizer's chat template (see `ferret check`'s docstring) when
    `tokenizer.path` is configured and available -- otherwise falls back to an offline
    approximation, which is a fine way to sanity-check dataset structure but won't show the
    exact tokens/mask boundaries a real model would see.
    """
    try:
        config = _resolve_config(path)
        tokenizer, _model, _load_findings = _load_tokenizer_and_model(config, offline=offline)
        batches = _load_batches(config, tokenizer=tokenizer)
    except ConfigurationError as e:
        _fail_config_error(e)
        return

    if format == "json":
        payload = [{"input_ids": b.input_ids, "labels": b.labels, "text": b.text} for b in batches]
        _write_or_print(json.dumps(payload, indent=2), output)
        raise typer.Exit(ExitCode.OK)

    ignored_id = config.training.ignored_label_id
    for i, b in enumerate(batches):
        mask = "".join("." if (b.labels and li == ignored_id) else "#" for li in (b.labels or []))
        valid = sum(1 for li in (b.labels or []) if li != ignored_id)
        console.print(f"[bold]example {i}[/bold]  tokens={len(b.input_ids)}  valid_labels={valid}")
        console.print(f"  mask: {mask or '(no labels)'}")
    raise typer.Exit(ExitCode.OK)


@app.command()
def smoke(
    script: str = typer.Argument(..., help="A Python script with a normal torch training loop."),
    steps: int = typer.Option(20, "--steps", help="Number of optimizer.step() calls to observe."),
    output_dir: str = typer.Option(".ferret/runs/smoke", "--output-dir"),
    format: str = FormatOption,
    output: str | None = OutputOption,
    verbose: bool = VerboseOption,
) -> None:
    """Run a training script for N optimizer steps and verify gradients/updates/finiteness."""
    script_path = Path(script)
    if not script_path.exists():
        _fail_config_error(
            ConfigurationError(
                f"Script not found: {script_path}", field_path="script", invalid_value=script
            )
        )
        return

    out_dir = Path(output_dir)
    cmd = [
        sys.executable,
        "-m",
        "ferret.runtime.bootstrap",
        "--output-dir",
        str(out_dir),
        "--max-steps",
        str(steps),
        str(script_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and not (out_dir / "report.json").exists():
        err_console.print(f"[red]smoke run failed:[/red]\n{proc.stderr}")
        raise typer.Exit(ExitCode.INTERNAL_ERROR)

    report_data = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    check_results = [CheckResult.model_validate(cr) for cr in report_data["check_results"]]
    report = _build_report("smoke", FerretConfig.default(), check_results)
    _emit_and_exit(report, format, output, verbose, ["critical", "error"])


@app.command()
def monitor(
    command: list[str] = typer.Argument(..., help="Command to run, e.g. `python train.py`."),
    output_dir: str = typer.Option(".ferret/runs/monitor", "--output-dir"),
    format: str = FormatOption,
    output: str | None = OutputOption,
    verbose: bool = VerboseOption,
) -> None:
    """Observe a real training command's optimizer steps without modifying it."""
    if len(command) < 2 or not command[1].endswith(".py"):
        _fail_unsupported(
            UnsupportedOperationError(
                "`ferret monitor -- <command>` currently supports `python script.py [args]` "
                "invocations only. For other launchers, wrap your training loop directly with "
                "`with ferret.monitor():` in Python (see docs/ci-github-actions.md)."
            )
        )
        return

    out_dir = Path(output_dir)
    script, *script_args = command[1:]
    cmd = [
        sys.executable,
        "-m",
        "ferret.runtime.bootstrap",
        "--output-dir",
        str(out_dir),
        script,
        "--",
        *script_args,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 and not (out_dir / "report.json").exists():
        err_console.print(f"[red]monitor run failed:[/red]\n{proc.stderr}")
        raise typer.Exit(ExitCode.INTERNAL_ERROR)

    report_data = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    check_results = [CheckResult.model_validate(cr) for cr in report_data["check_results"]]
    report = _build_report("monitor", FerretConfig.default(), check_results)
    _emit_and_exit(report, format, output, verbose, ["critical", "error"])


@app.command(name="inspect-checkpoint")
def inspect_checkpoint_cmd(
    path: str = typer.Argument(...),
    format: str = FormatOption,
    output: str | None = OutputOption,
    verbose: bool = VerboseOption,
) -> None:
    """Validate a checkpoint/adapter directory's structure (safetensors headers, shards, config)."""
    findings = inspect_checkpoint(path)
    if (Path(path) / "adapter_config.json").exists():
        findings += inspect_adapter(path)
    result = CheckResult(
        name="inspect_checkpoint",
        component="artifacts",
        status="failed" if any(f.status == "failed" for f in findings) else "passed",
        findings=findings,
    )
    report = _build_report("inspect-checkpoint", FerretConfig.default(), [result])
    _emit_and_exit(report, format, output, verbose, ["critical", "error"])


@app.command()
def compare(
    base: str = typer.Option(..., "--base"),
    adapter: str | None = typer.Option(None, "--adapter"),
    merged: str | None = typer.Option(None, "--merged"),
    format: str = FormatOption,
    output: str | None = OutputOption,
    verbose: bool = VerboseOption,
) -> None:
    """Structurally compare base/adapter/merged checkpoint directories.

    Full behavioral comparison (forward-pass equivalence) requires `transformers`
    and `peft` to be installed; without them this reports structural findings only
    and marks the behavioral comparison as UNSUPPORTED_OPERATION.
    """
    findings: list[Finding] = []
    findings += [
        Finding.make(
            f.code,
            status=f.status,
            component="artifacts",
            message=f"[base] {f.message}",
            severity=f.severity,
            observations=f.observations,
        )
        for f in inspect_checkpoint(base)
    ]
    if adapter:
        findings += [
            Finding.make(
                f.code,
                status=f.status,
                component="adapter",
                message=f"[adapter] {f.message}",
                severity=f.severity,
                observations=f.observations,
            )
            for f in inspect_adapter(adapter)
        ]
    if merged:
        findings += [
            Finding.make(
                f.code,
                status=f.status,
                component="artifacts",
                message=f"[merged] {f.message}",
                severity=f.severity,
                observations=f.observations,
            )
            for f in inspect_checkpoint(merged)
        ]

    try:
        import peft  # noqa: F401
        import transformers  # noqa: F401

        findings.append(
            Finding.make(
                "UNSUPPORTED_OPERATION",
                status="unsupported",
                component="artifacts",
                severity="info",
                message=(
                    "transformers/peft are installed, but automatic architecture-agnostic model "
                    "loading for `ferret compare` is not implemented yet - use the Python API "
                    "(ferret.artifacts.roundtrip) with an explicit model factory for behavioral "
                    "comparison. Structural checks above are complete."
                ),
            )
        )
    except ImportError:
        findings.append(
            Finding.make(
                "UNSUPPORTED_OPERATION",
                status="unsupported",
                component="artifacts",
                severity="info",
                message=(
                    "transformers/peft not installed: behavioral base+adapter vs. merged comparison "
                    "was skipped. Install `ferret-verify[transformers,peft]` or use the Python API."
                ),
            )
        )

    result = CheckResult(
        name="compare",
        component="artifacts",
        status="failed" if any(f.status == "failed" for f in findings) else "passed",
        findings=findings,
    )
    report = _build_report("compare", FerretConfig.default(), [result])
    _emit_and_exit(report, format, output, verbose, ["critical", "error"])


@app.command()
def differential(
    candidate: str = typer.Option(..., "--candidate"),
    reference: str = typer.Option("torch", "--reference"),
    format: str = FormatOption,
    output: str | None = OutputOption,
    verbose: bool = VerboseOption,
) -> None:
    """Run built-in differential test fixtures comparing `candidate` against `reference`."""
    try:
        comparisons = run_differential(candidate, reference)
    except UnsupportedOperationError as e:
        _fail_unsupported(e)
        return

    report = _build_report("differential", FerretConfig.default(), [], comparisons)
    _emit_and_exit(report, format, output, verbose, ["critical", "error"])


@app.command()
def diagnose(
    report_path: str = typer.Argument(
        ..., help="Path to a report.json produced by another command."
    ),
) -> None:
    """Print deterministic, evidence-linked explanations for a report's findings."""
    p = Path(report_path)
    if not p.exists():
        _fail_config_error(ConfigurationError(f"Report not found: {p}", field_path="report_path"))
        return
    data = json.loads(p.read_text(encoding="utf-8"))
    check_results = [CheckResult.model_validate(cr) for cr in data.get("check_results", [])]
    findings = [f for cr in check_results for f in cr.findings if f.status in ("failed", "warned")]
    if not findings:
        console.print("[green]No failing or warning findings to diagnose.[/green]")
        raise typer.Exit(ExitCode.OK)
    for f in findings:
        explanation = explain_finding(f)
        console.print(f"\n[bold]{f.code}[/bold] ({f.severity})")
        console.print(escape(f"  {explanation['summary']}"))
        for cause in explanation["likely_causes"]:
            console.print(escape(f"  likely cause: {cause}"))
        for action in explanation["suggested_actions"]:
            console.print(escape(f"  -> {action}"))
    raise typer.Exit(ExitCode.WARNING_ONLY)


@app.command()
def reproduce(
    fixture_dir: str = typer.Argument(
        ..., help="Directory containing a reproduce.py (see `fixtures/`)."
    ),
) -> None:
    """Run a minimized reproduction bundle and show whether it still reproduces the finding."""
    p = Path(fixture_dir)
    script = p / "reproduce.py"
    if not script.exists():
        _fail_config_error(
            ConfigurationError(
                f"No reproduce.py found in {p}", field_path="fixture_dir", invalid_value=str(p)
            )
        )
        return
    proc = subprocess.run(
        [sys.executable, str(script.resolve())],
        capture_output=True,
        text=True,
        cwd=str(p.resolve()),
    )
    console.print(proc.stdout)
    if proc.stderr:
        err_console.print(proc.stderr)
    raise typer.Exit(ExitCode.BLOCKING_FAILURE if proc.returncode != 0 else ExitCode.OK)


@app.command()
def manifest(
    path: str = typer.Argument(...),
    output: str | None = typer.Option(None, "--output"),
) -> None:
    """Generate a ferret-manifest.json for a checkpoint/adapter/export directory."""
    try:
        m = build_manifest(path)
    except FerretError as e:
        _fail_internal(e)
        return
    out_path = output or str(Path(path) / "ferret-manifest.json")
    write_manifest(m, out_path)
    console.print(f"Wrote {out_path}")
    raise typer.Exit(ExitCode.OK)


@catalog_app.command("list")
def catalog_list() -> None:
    """List all known failure patterns in the regression catalog."""
    for entry in CATALOG:
        console.print(f"[bold]{entry.id}[/bold]  [{entry.finding_code}]  {entry.title}")
    raise typer.Exit(ExitCode.OK)


@catalog_app.command("search")
def catalog_search_cmd(query: str = typer.Argument(...)) -> None:
    """Search the regression catalog by keyword."""
    results = catalog_search(query)
    if not results:
        console.print(f"No catalog entries match '{query}'.")
        raise typer.Exit(ExitCode.OK)
    for entry in results:
        console.print(f"[bold]{entry.id}[/bold]  [{entry.finding_code}]  {entry.title}")
        console.print(f"  {entry.description}")
    raise typer.Exit(ExitCode.OK)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
