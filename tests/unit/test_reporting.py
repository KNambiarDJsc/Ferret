import json

from ferret.models import CheckResult, Finding, Report, RunManifest
from ferret.reporting.html import to_html
from ferret.reporting.json_report import to_json
from ferret.reporting.sarif import to_sarif


def _report_with_bracket_message() -> Report:
    finding = Finding.make(
        "ADAPTER_NOT_ATTACHED",
        status="failed",
        component="adapter",
        message="target_modules=['query', 'value'] matched nothing",
    )
    result = CheckResult(name="x", component="adapter", status="failed", findings=[finding])
    return Report(run=RunManifest(command="check"), check_results=[result])


def test_json_report_roundtrips():
    report = _report_with_bracket_message()
    data = json.loads(to_json(report))
    assert data["check_results"][0]["findings"][0]["code"] == "ADAPTER_NOT_ATTACHED"


def test_sarif_report_has_valid_shape():
    report = _report_with_bracket_message()
    sarif = to_sarif(report)
    assert sarif["version"] == "2.1.0"
    run = sarif["runs"][0]
    assert run["tool"]["driver"]["name"] == "ferret"
    assert run["results"][0]["ruleId"] == "ADAPTER_NOT_ATTACHED"
    assert run["results"][0]["level"] == "error"


def test_sarif_omits_passed_findings():
    finding = Finding.make(
        "NO_GRADIENT", status="passed", component="learning", message="ok", severity="info"
    )
    result = CheckResult(name="x", component="learning", status="passed", findings=[finding])
    report = Report(run=RunManifest(command="check"), check_results=[result])
    sarif = to_sarif(report)
    assert sarif["runs"][0]["results"] == []


def test_html_report_contains_finding_and_is_valid_utf8():
    report = _report_with_bracket_message()
    html = to_html(report)
    assert "ADAPTER_NOT_ATTACHED" in html
    assert (
        "&#x27;query&#x27;" in html or "'query'" in html
    )  # bracket/quote content preserved, escaped safely
    html.encode("utf-8")  # must not raise


def test_html_report_escapes_script_injection():
    finding = Finding.make(
        "MALFORMED_ARTIFACT",
        status="failed",
        component="artifacts",
        message="<script>alert(1)</script>",
    )
    result = CheckResult(name="x", component="artifacts", status="failed", findings=[finding])
    report = Report(run=RunManifest(command="check"), check_results=[result])
    html = to_html(report)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html
