"""What a step does to the data, in numbers a person can check before accepting it."""

from __future__ import annotations

from dataclasses import dataclass, field

import polars as pl

from dataset_wrangler.core.engine.dataset import Dataset
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.commands import RenameColumns

_MAX_EXAMPLES = 5


@dataclass(frozen=True)
class ColumnChange:
    """How the values of one column differ before and after a step."""

    name: str
    #: Cells whose value is different (including new and filled blanks). None if the type changed.
    changed: int | None
    #: Cells that had a value and are empty now.
    blanked: int
    #: Cells that were empty and have a value now.
    filled: int
    old_type: str
    new_type: str
    #: Distinct (before, after) pairs, new blanks first.
    examples: list[tuple[str | None, str | None]] = field(default_factory=list)

    @property
    def type_changed(self) -> bool:
        return self.old_type != self.new_type


@dataclass(frozen=True)
class ChangeSummary:
    rows_before: int
    rows_after: int
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    renamed: dict[str, str] = field(default_factory=dict)
    columns: list[ColumnChange] = field(default_factory=list)
    #: The rows no longer correspond to the old ones (pivot, group by) …
    rebuilt: bool = False
    #: … or are the same ones in another order.
    reordered: bool = False

    @property
    def rows_removed(self) -> int:
        return max(0, self.rows_before - self.rows_after)

    @property
    def blanked(self) -> int:
        return sum(c.blanked for c in self.columns)

    @property
    def loses_data(self) -> bool:
        """True when something that was in the table is gone afterwards."""
        return bool(self.rebuilt or self.rows_removed or self.removed or self.blanked)

    @property
    def is_empty(self) -> bool:
        """True when the step does nothing to this data."""
        return not (
            self.rebuilt or self.reordered or self.rows_before != self.rows_after
            or self.added or self.removed or self.renamed or self.columns
        )


def summarise_change(
    command: Command, before: Dataset, after: Dataset, rows_before: int, rows_after: int
) -> ChangeSummary:
    """Compare a dataset with the result of ``command``."""
    old, new = before.schema, after.schema
    renamed = command.mapping if isinstance(command, RenameColumns) else {}
    frame = before.frame
    if renamed:
        renamed = {a: b for a, b in renamed.items() if a in old and a != b}
        frame = frame.rename(renamed)
        old = {renamed.get(name, name): dtype for name, dtype in old.items()}
    added = [c for c in new if c not in old]
    removed = [c for c in old if c not in new]
    base = ChangeSummary(rows_before, rows_after, added, removed, renamed,
                         rebuilt=command.rebuilds, reordered=command.reorders)
    # Cells can only be compared while row i is still the same person.
    if command.rebuilds or command.reorders or rows_before != rows_after:
        return base
    common = [c for c in new if c in old and not new[c].is_nested() and not old[c].is_nested()]
    changes = _compare(frame, after.frame, common, old, new)
    return ChangeSummary(rows_before, rows_after, added, removed, renamed, changes)


def _compare(
    before: pl.LazyFrame, after: pl.LazyFrame, names: list[str],
    old: dict[str, pl.DataType], new: dict[str, pl.DataType],
) -> list[ColumnChange]:
    if not names:
        return []
    # Short private names: a real column may be called anything.
    both = pl.concat(
        [before.select(pl.col(c).alias(f"o{i}") for i, c in enumerate(names)),
         after.select(pl.col(c).alias(f"n{i}") for i, c in enumerate(names))],
        how="horizontal",
    )
    counts: list[pl.Expr] = []
    for i, name in enumerate(names):
        a, b = pl.col(f"o{i}"), pl.col(f"n{i}")
        counts.append((a.is_not_null() & b.is_null()).sum().alias(f"blanked{i}"))
        counts.append((a.is_null() & b.is_not_null()).sum().alias(f"filled{i}"))
        if old[name] == new[name]:
            counts.append(a.ne_missing(b).sum().alias(f"changed{i}"))
    found = both.select(counts).collect().row(0, named=True)
    result = []
    for i, name in enumerate(names):
        same_type = old[name] == new[name]
        changed = found[f"changed{i}"] if same_type else None
        if changed == 0:
            continue
        a, b = pl.col(f"o{i}"), pl.col(f"n{i}")
        different = a.ne_missing(b) if same_type else (
            a.cast(pl.String).ne_missing(b.cast(pl.String))
        )
        pairs = (
            both.select(a.alias("a"), b.alias("b"), different.alias("d"))
            .filter("d").select(pl.col("a", "b").cast(pl.String))
            .unique(maintain_order=True)
            .sort(pl.col("b").is_not_null(), maintain_order=True)
            .head(_MAX_EXAMPLES).collect()
        )
        result.append(ColumnChange(
            name, changed, found[f"blanked{i}"], found[f"filled{i}"],
            str(old[name]), str(new[name]), pairs.rows(),
        ))
    return result
