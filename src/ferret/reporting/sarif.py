"""SARIF 2.1.0 report generation, for GitHub code scanning / PR annotations.

See https://sarifweb.azurewebsites.net/ for the spec. We emit one `rule` per
finding code and one `result` per finding.
"""

from __future__ import annotations

from typing import Any

from ferret.models import Report

SEVERITY_TO_LEVEL = {
    "critical": "error",
    "error": "error",
    "warning": "warning",
    "info": "note",
}


def to_sarif(report: Report, source_path: str | None = None) -> dict[str, Any]:
    findings = report.findings
    rule_ids = sorted({f.code for f in findings})
    rules = [
        {
            "id": code,
            "shortDescription": {"text": code.replace("_", " ").title()},
            "helpUri": f"https://github.com/ferret-ml/ferret/blob/main/docs/limitations.md#{code.lower()}",
        }
        for code in rule_ids
    ]

    results = []
    for f in findings:
        if f.status not in ("failed", "warned"):
            continue
        results.append(
            {
                "ruleId": f.code,
                "level": SEVERITY_TO_LEVEL.get(f.severity, "warning"),
                "message": {"text": f.message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": source_path or f"ferret://{f.component}"},
                            "region": {"startLine": 1},
                        }
                    }
                ],
                "properties": {
                    "component": f.component,
                    "status": f.status,
                    "severity": f.severity,
                },
            }
        )

    return {
        "$schema": "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/master/Schemata/sarif-schema-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "ferret",
                        "version": report.tool_version,
                        "informationUri": "https://github.com/ferret-ml/ferret",
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }
