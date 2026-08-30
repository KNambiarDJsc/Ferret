from ferret.models import CheckResult, EnvironmentSnapshot, Finding, Report, RunManifest


def _report_with(status: str, severity: str) -> Report:
    finding = Finding.make(
        "NO_GRADIENT", status=status, component="learning", message="x", severity=severity
    )
    result = CheckResult(name="x", component="learning", status=status, findings=[finding])
    return Report(run=RunManifest(command="test"), check_results=[result])


def test_exit_code_ok_when_no_findings():
    report = Report(run=RunManifest(command="test"))
    assert report.exit_code() == 0


def test_exit_code_blocking_on_critical_failure():
    report = _report_with("failed", "critical")
    assert report.exit_code() == 2


def test_exit_code_warning_only():
    report = _report_with("warned", "warning")
    assert report.exit_code() == 1


def test_exit_code_ok_when_only_passed():
    report = _report_with("passed", "info")
    assert report.exit_code() == 0


def test_exit_code_respects_custom_block_on():
    report = _report_with("failed", "warning")
    assert report.exit_code(block_on=["critical", "error"]) == 0
    assert report.exit_code(block_on=["warning"]) == 2


def test_findings_property_aggregates_across_check_results():
    report = _report_with("failed", "critical")
    assert len(report.findings) == 1


def test_finding_make_uses_default_severity():
    f = Finding.make(
        "ZERO_EFFECTIVE_SUPERVISION", status="failed", component="supervision", message="x"
    )
    assert f.severity == "critical"


def test_report_json_roundtrip():
    report = _report_with("failed", "critical")
    data = report.model_dump_json()
    restored = Report.model_validate_json(data)
    assert restored.exit_code() == 2


def test_environment_snapshot_survives_broken_optional_package(monkeypatch):
    """Regression test: a present-but-broken optional package (e.g. one of its own
    transitive deps fails an internal version check at import time, raising something other
    than ImportError) must not crash EnvironmentSnapshot.capture() -- and therefore not crash
    every Report/RunManifest construction. See docs/development-log.md."""
    import importlib

    real_import_module = importlib.import_module

    def _flaky_import(name, *args, **kwargs):
        if name == "transformers":
            raise ValueError("some broken transitive dependency of transformers")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", _flaky_import)
    snapshot = EnvironmentSnapshot.capture()  # must not raise
    assert snapshot.transformers_version is None
