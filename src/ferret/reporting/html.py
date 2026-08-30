"""Self-contained (no external assets) HTML report, suitable for CI artifact upload."""

from __future__ import annotations

import html as html_lib

from ferret.models import Report

SEVERITY_COLOR = {
    "critical": "#b91c1c",
    "error": "#dc2626",
    "warning": "#ca8a04",
    "info": "#6b7280",
}


def to_html(report: Report) -> str:
    findings = [f for f in report.findings if f.status in ("failed", "warned")]
    rows = []
    for f in findings:
        color = SEVERITY_COLOR.get(f.severity, "#374151")
        recs = "".join(f"<li>{html_lib.escape(r)}</li>" for r in f.recommendations)
        rows.append(
            f"""<tr>
<td><span class="badge" style="background:{color}">{html_lib.escape(f.severity)}</span></td>
<td><code>{html_lib.escape(f.code)}</code></td>
<td>{html_lib.escape(f.component)}</td>
<td>{html_lib.escape(f.message)}<ul>{recs}</ul></td>
</tr>"""
        )

    summary = "No blocking findings" if not findings else f"{len(findings)} finding(s)"
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Ferret report — {html_lib.escape(report.run.command)}</title>
<style>
body {{ font-family: -apple-system, Segoe UI, sans-serif; margin: 2rem; color: #111; background: #fafafa; }}
h1 {{ font-size: 1.25rem; }}
table {{ border-collapse: collapse; width: 100%; background: white; }}
td, th {{ border: 1px solid #e5e7eb; padding: 0.5rem 0.75rem; text-align: left; vertical-align: top; }}
.badge {{ color: white; padding: 0.1rem 0.5rem; border-radius: 0.25rem; font-size: 0.8rem; }}
code {{ background: #f3f4f6; padding: 0.1rem 0.3rem; border-radius: 0.2rem; }}
</style></head>
<body>
<h1>Ferret report — {html_lib.escape(report.run.command)}</h1>
<p>{summary}</p>
<table>
<thead><tr><th>Severity</th><th>Code</th><th>Component</th><th>Message</th></tr></thead>
<tbody>
{"".join(rows) if rows else '<tr><td colspan="4">No failing or warning findings.</td></tr>'}
</tbody>
</table>
</body></html>"""
