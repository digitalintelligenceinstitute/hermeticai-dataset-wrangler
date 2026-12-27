"""Value objects for the validation layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from dataset_wrangler.core.i18n import term, tr


class ExpectationKind(str, Enum):
    NOT_NULL = "not_null"
    UNIQUE = "unique"
    MAX_MISSING = "max_missing"       # params: {"threshold": pct}
    IN_RANGE = "in_range"             # params: {"min": .., "max": .., "inclusive": bool}
    IN_SET = "in_set"                 # params: {"values": [...]}
    MATCHES_REGEX = "matches_regex"   # params: {"pattern": str}
    OF_TYPE = "of_type"               # params: {"dtype": "int"|"float"|"string"|"bool"|"datetime"}


@dataclass
class Expectation:
    """A single validation rule against one column."""

    kind: ExpectationKind
    column: str
    params: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        k = self.kind
        c = self.column
        if k is ExpectationKind.NOT_NULL:
            return tr("rule.not_null", column=c)
        if k is ExpectationKind.UNIQUE:
            return tr("rule.unique", column=c)
        if k is ExpectationKind.MAX_MISSING:
            return tr("rule.max_missing", column=c, limit=self.params.get("threshold", 0))
        if k is ExpectationKind.IN_RANGE:
            return tr("rule.in_range", column=c, lo=self.params.get("min"),
                      hi=self.params.get("max"))
        if k is ExpectationKind.IN_SET:
            vals = self.params.get("values", [])
            shown = ", ".join(map(str, vals[:5])) + (" …" if len(vals) > 5 else "")
            return tr("rule.in_set", column=c, values=shown)
        if k is ExpectationKind.MATCHES_REGEX:
            return tr("rule.regex", column=c, pattern=self.params.get("pattern", ""))
        if k is ExpectationKind.OF_TYPE:
            return tr("rule.of_type", column=c, dtype=term(str(self.params.get("dtype"))))
        return f"'{c}' {k.value}"

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind.value, "column": self.column, "params": self.params}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Expectation":
        return cls(
            kind=ExpectationKind(data["kind"]),
            column=data["column"],
            params=dict(data.get("params", {})),
        )


@dataclass
class ExpectationResult:
    """The outcome of evaluating one :class:`Expectation`."""

    expectation: Expectation
    success: bool
    n_failures: int = 0
    n_considered: int = 0
    message: str = ""

    @property
    def failure_pct(self) -> float:
        return (100.0 * self.n_failures / self.n_considered) if self.n_considered else 0.0


@dataclass
class ValidationReport:
    """The result of validating a dataset against a set of expectations."""

    results: list[ExpectationResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def n_passed(self) -> int:
        return sum(1 for r in self.results if r.success)

    @property
    def n_failed(self) -> int:
        return self.total - self.n_passed

    @property
    def success_rate(self) -> float:
        """Pass fraction in [0, 1]; 1.0 when there are no expectations."""
        return (self.n_passed / self.total) if self.total else 1.0

    @property
    def passed(self) -> bool:
        return self.n_failed == 0

    def failures(self) -> list[ExpectationResult]:
        return [r for r in self.results if not r.success]
