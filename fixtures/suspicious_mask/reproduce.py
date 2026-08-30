"""Reproduction: SUSPICIOUS_SUPERVISION_RATIO.

Under 2% of label tokens are valid, and some examples have zero valid labels
while others don't — a common symptom of over-aggressive masking or truncation.
"""

import sys

from ferret.checks.base import Batch, CheckContext
from ferret.checks.supervision import check_zero_supervision
from ferret.config import FerretConfig

batches = [Batch(input_ids=list(range(200)), labels=[-100] * 200) for _ in range(9)]
mostly_masked = [-100] * 199 + [7]
batches.append(Batch(input_ids=list(range(200)), labels=mostly_masked))

ctx = CheckContext(config=FerretConfig.default(), batches=batches)
findings = check_zero_supervision(ctx)

triggered = [f for f in findings if f.status == "warned"]
for f in findings:
    print(f"[{f.status.upper()}] [{f.code}] {f.message}")

sys.exit(1 if triggered else 0)
