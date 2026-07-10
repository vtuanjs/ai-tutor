"""Reads curated few-shot examples from
`data/few_shot_examples/<domain>/<key>.yaml` — the `examples` counterpart of
`prompts.loader`, applied to the few-shot example bank instead of system
prompts. One file per example (filename is its `key`), grouped into
per-domain subdirectories purely for readability — `examples.bank` flattens
them back into one list, same as it always has. Files are the runtime
source of truth; `examples.catalog` mirrors them into Postgres+pgvector
(table `few_shot_examples`) for retrieval, but nothing here is read back
from that table.
"""

from pathlib import Path

import yaml

from examples.common import ExampleSpec

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "data" / "few_shot_examples"


def _read_spec(path: Path) -> ExampleSpec:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return ExampleSpec.model_validate(data)


def load_examples(domain: str) -> list[ExampleSpec]:
    """Every example file under `data/few_shot_examples/<domain>/`, sorted
    by filename. Returns an empty list for a domain with no curated
    examples yet (no directory required)."""
    domain_dir = EXAMPLES_DIR / domain
    if not domain_dir.is_dir():
        return []
    return [_read_spec(path) for path in sorted(domain_dir.glob("*.yaml"))]


def all_examples() -> list[ExampleSpec]:
    """Every example file across every domain, for `examples.catalog.
    sync_examples` to mirror."""
    return [_read_spec(path) for path in sorted(EXAMPLES_DIR.glob("*/*.yaml"))]
