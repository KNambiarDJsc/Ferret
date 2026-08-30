"""Reproduction: ZERO_EFFECTIVE_SUPERVISION.

Every label position across every sampled batch equals the ignored id (-100),
so training on this data computes gradient signal from nothing.
"""

import sys

from ferret.checks.base import Batch, CheckContext
from ferret.checks.supervision import check_zero_supervision
from ferret.config import FerretConfig

batches = [Batch(input_ids=list(range(16)), labels=[-100] * 16) for _ in range(4)]
ctx = CheckContext(config=FerretConfig.default(), batches=batches)
findings = check_zero_supervision(ctx)

failed = [f for f in findings if f.status == "failed"]
for f in findings:
    print(f"[{f.status.upper()}] [{f.code}] {f.message}")

sys.exit(1 if failed else 0)
