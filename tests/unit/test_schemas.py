"""Asserts the checked-in schemas/*.json stay in sync with the pydantic models that generate
them. If this fails, regenerate with:

    python -c "
    import json
    from ferret.models import Report, Finding, RunManifest, ArtifactManifest
    for name, model in [('report', Report), ('finding', Finding),
                         ('run-manifest', RunManifest), ('artifact-manifest', ArtifactManifest)]:
        json.dump(model.model_json_schema(), open(f'schemas/{name}.schema.json', 'w'), indent=2)
    "
"""

import json
from pathlib import Path

from ferret.models import ArtifactManifest, Finding, Report, RunManifest

SCHEMAS_DIR = Path(__file__).parent.parent.parent / "schemas"

MODELS = {
    "report.schema.json": Report,
    "finding.schema.json": Finding,
    "run-manifest.schema.json": RunManifest,
    "artifact-manifest.schema.json": ArtifactManifest,
}


def test_all_schema_files_exist():
    for filename in MODELS:
        assert (SCHEMAS_DIR / filename).exists(), f"missing {filename}"


def test_checked_in_schemas_match_current_models():
    for filename, model in MODELS.items():
        on_disk = json.loads((SCHEMAS_DIR / filename).read_text())
        current = model.model_json_schema()
        assert on_disk == current, (
            f"{filename} is out of date with ferret.models.{model.__name__} -- "
            "regenerate it (see this file's module docstring)"
        )
