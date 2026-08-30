"""In-process tests of `ferret.monitor()` (the Python API, not the subprocess-based CLI
bootstrap tested via fixtures/) — verifies the optimizer step hooks actually fire and detect
real bugs within a single process."""

import json

import torch
import torch.nn as nn

from ferret import monitor

# Deliberately kept alive at module scope, unrelated to any single test -- simulates a
# frozen teacher model / leftover notebook object with requires_grad=True that isn't part of
# whatever training loop happens to be monitored. Regression target for the bug described in
# docs/development-log.md: an early gc.get_objects()-based scan would incorrectly flag this.
_UNRELATED_LIVE_TRAINABLE_MODEL = nn.Linear(3, 3)


def test_monitor_observes_clean_training(tmp_path):
    """Also a regression test: `_UNRELATED_LIVE_TRAINABLE_MODEL` above is a live,
    requires_grad=True module unrelated to this training loop and not reachable from any
    local variable here. It must NOT be flagged as an uncovered trainable parameter."""
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    with monitor(output_dir=tmp_path / "run"):
        for _ in range(5):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(torch.randn(3, 4)), torch.randint(0, 2, (3,)))
            loss.backward()
            optimizer.step()

    report = json.loads((tmp_path / "run" / "report.json").read_text())
    findings = report["check_results"][0]["findings"]
    assert not any(f["status"] == "failed" for f in findings)


def test_monitor_detects_uncovered_trainable_parameter(tmp_path):
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    optimizer = torch.optim.SGD(model[1].parameters(), lr=0.1)  # model[0] never registered

    with monitor(output_dir=tmp_path / "run"):
        for _ in range(3):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(torch.randn(3, 4)), torch.randint(0, 2, (3,)))
            loss.backward()
            optimizer.step()

    report = json.loads((tmp_path / "run" / "report.json").read_text())
    findings = report["check_results"][0]["findings"]
    assert any(f["code"] == "NO_PARAMETER_UPDATE" and f["status"] == "failed" for f in findings)


def test_monitor_detects_skipped_optimizer_step(tmp_path):
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)  # lr=0 -> params never move

    with monitor(output_dir=tmp_path / "run"):
        for _ in range(3):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(torch.randn(3, 4)), torch.randint(0, 2, (3,)))
            loss.backward()
            optimizer.step()

    report = json.loads((tmp_path / "run" / "report.json").read_text())
    findings = report["check_results"][0]["findings"]
    assert any(f["code"] == "SKIPPED_OPTIMIZER_STEP" for f in findings)


def test_monitor_events_jsonl_is_written(tmp_path):
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with monitor(output_dir=tmp_path / "run") as run:
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(torch.randn(3, 4)), torch.randint(0, 2, (3,)))
        loss.backward()
        optimizer.step()
        run.log_loss(loss.item())

    events = (tmp_path / "run" / "events.jsonl").read_text().strip().splitlines()
    types = [json.loads(line)["type"] for line in events]
    assert "monitor_started" in types
    assert "optimizer_step" in types
    assert "loss" in types
    assert "monitor_finished" in types


def test_monitor_max_steps_stops_loop_early(tmp_path):
    model = nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    steps_run = 0

    with monitor(output_dir=tmp_path / "run", max_steps=3) as run:
        for _ in range(100):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(torch.randn(3, 4)), torch.randint(0, 2, (3,)))
            loss.backward()
            optimizer.step()  # raises StepLimitReached inside the 3rd call, before the next line
            steps_run += 1

    # The 3rd optimizer.step() call is where the limit is reached and StepLimitReached is
    # raised (from the post-step hook), so `steps_run += 1` never executes for that iteration.
    assert steps_run == 2
    assert run.step_limit_reached is True
