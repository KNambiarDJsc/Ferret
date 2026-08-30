"""Keyword search over the regression catalog."""

from __future__ import annotations

from ferret.catalog.registry import CATALOG, CatalogEntry


def search(query: str) -> list[CatalogEntry]:
    q = query.lower()
    terms = q.split()

    def matches(entry: CatalogEntry) -> bool:
        haystack = " ".join([entry.id, entry.finding_code, entry.title, entry.description]).lower()
        return all(term in haystack for term in terms)

    return [e for e in CATALOG if matches(e)]
