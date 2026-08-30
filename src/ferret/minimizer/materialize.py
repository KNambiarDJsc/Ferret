"""Writes a minimized failure to disk as a standalone reproduction bundle:
reproduce.py, fixture data, minimal_config.yaml, expected.json, README.md.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from ferret.checks.base import Batch


def materialize_reproduction(
    output_dir: str | Path,
    *,
    name: str,
    finding_code: str,
    batches: list[Batch],
    description: str = "",
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fixture_data = [
        {
            "input_ids": b.input_ids,
            "labels": b.labels,
            "attention_mask": b.attention_mask,
            "text": b.text,
        }
        for b in batches
    ]
    (out / "fixture.json").write_text(json.dumps(fixture_data, indent=2), encoding="utf-8")

    minimal_config = {
        "project": f"repro-{name}",
        "dataset": {"path": "./fixture.json", "format": "input_ids", "max_samples": len(batches)},
        "checks": {"sample_count": len(batches)},
    }
    (out / "minimal_config.yaml").write_text(
        yaml.safe_dump(minimal_config, sort_keys=False), encoding="utf-8"
    )

    expected = {"finding_code": finding_code, "status": "failed", "example_count": len(batches)}
    (out / "expected.json").write_text(json.dumps(expected, indent=2), encoding="utf-8")

    (out / "reproduce.py").write_text(
        REPRODUCE_TEMPLATE.format(name=name, finding_code=finding_code), encoding="utf-8"
    )

    (out / "README.md").write_text(
        f"# Reproduction: {name}\n\n"
        f"{description or 'Minimized fixture that reproduces a Ferret finding.'}\n\n"
        f"**Finding code:** `{finding_code}`\n"
        f"**Example count:** {len(batches)}\n\n"
        "## Reproduce\n\n"
        "```bash\n"
        "python reproduce.py\n"
        "```\n\n"
        "This should print the finding above and exit non-zero.\n",
        encoding="utf-8",
    )
    return out


REPRODUCE_TEMPLATE = '''"""Minimized reproduction for finding: {finding_code}."""
import json
import sys
from pathlib import Path

from ferret.checks.base import Batch, CheckContext
from ferret.checks.supervision import check_zero_supervision
from ferret.config import FerretConfig

HERE = Path(__file__).parent
fixture = json.loads((HERE / "fixture.json").read_text())
batches = [
    Batch(input_ids=b["input_ids"], labels=b["labels"], attention_mask=b["attention_mask"])
    for b in fixture
]

ctx = CheckContext(config=FerretConfig.default(), batches=batches)
findings = check_zero_supervision(ctx)
failed = [f for f in findings if f.status == "failed"]
for f in failed:
    print(f"[{{f.code}}] {{f.message}}")

sys.exit(1 if failed else 0)
'''
