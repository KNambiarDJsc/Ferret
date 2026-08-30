"""Rich-based terminal report rendering."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ferret.models import Finding, Report

SEVERITY_STYLE = {
    "critical": "bold white on red",
    "error": "bold red",
    "warning": "bold yellow",
    "info": "dim",
}

STATUS_ICON = {
    "passed": "[green]PASS[/green]",
    "failed": "[red]FAIL[/red]",
    "warned": "[yellow]WARN[/yellow]",
    "skipped": "[dim]SKIP[/dim]",
    "unsupported": "[dim]N/A [/dim]",
    "errored": "[red]ERR [/red]",
}


def render_report(report: Report, console: Console | None = None, verbose: bool = False) -> None:
    console = console or Console()

    table = Table(title=f"Ferret report - {report.run.command}", show_lines=False)
    table.add_column("Status")
    table.add_column("Component")
    table.add_column("Check")
    table.add_column("Message", overflow="fold")

    for cr in report.check_results:
        relevant = cr.findings if verbose else [f for f in cr.findings if f.status != "passed"]
        if not relevant and cr.findings:
            relevant = [cr.findings[0]]
        for f in relevant:
            table.add_row(
                STATUS_ICON.get(f.status, f.status),
                escape(f.component),
                escape(cr.name),
                escape(f.message),
            )

    for cmp in report.comparisons:
        if not verbose and cmp.status in ("EXACT", "NUMERICALLY_EQUIVALENT") and not cmp.findings:
            continue
        icon = (
            "[green]PASS[/green]"
            if cmp.status in ("EXACT", "NUMERICALLY_EQUIVALENT")
            else "[red]FAIL[/red]"
        )
        detail = (
            f"{cmp.status} (max_abs_error={cmp.max_abs_error}, tolerance={cmp.tolerance_profile})"
        )
        table.add_row(icon, "differential", escape(cmp.name), escape(detail))

    console.print(table)

    blocking = [
        f for f in report.findings if f.status == "failed" and f.severity in ("critical", "error")
    ]
    warnings = [f for f in report.findings if f.status == "warned"]

    if blocking:
        console.print()
        console.print(
            Panel(
                _render_findings(blocking),
                title="[bold red]Blocking findings[/bold red]",
                border_style="red",
            )
        )
    if warnings:
        console.print()
        console.print(
            Panel(
                _render_findings(warnings),
                title="[bold yellow]Warnings[/bold yellow]",
                border_style="yellow",
            )
        )

    console.print()
    if blocking:
        console.print(Text(f"[FAIL] {len(blocking)} blocking finding(s)", style="bold red"))
    elif warnings:
        console.print(
            Text(f"[WARN] {len(warnings)} warning(s), no blocking findings", style="bold yellow")
        )
    else:
        console.print(Text("[OK] No blocking findings", style="bold green"))


def _render_findings(findings: list[Finding]) -> str:
    lines = []
    for f in findings:
        lines.append(f"[bold]{escape(f.code)}[/bold] ({escape(f.component)}): {escape(f.message)}")
        for rec in f.recommendations:
            lines.append(f"  -> {escape(rec)}")
    return "\n".join(lines)
