"""A project file: everything needed to go on with yesterday's work, except the data itself.

It points to the source file and lists the steps, so personal data stays in one place and the file
stays small. The path is relative to the project file wherever possible: the two can then be moved
together, and the name of a user or a server does not travel with a file sent to somebody else.

The format is YAML, like saved steps: it keeps whole numbers as keys and dates as dates.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from dataset_wrangler.core.codegen import commands_from
from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.samples import SAMPLE_SURVEY
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.validation import Expectation

EXTENSION = ".hermetic"
_VERSION = 1
_SAMPLE = "sample:"  # the program may be in another place the next time it runs
_ENDS = 1024 * 1024


@dataclass
class Project:
    #: Path of the data, as written in the file.
    source: str
    #: How the data was read (separator, sheet, …).
    read_options: dict[str, Any] = field(default_factory=dict)
    #: Tells whether the data has changed since.
    fingerprint: dict[str, Any] = field(default_factory=dict)
    steps: list[Command] = field(default_factory=list)
    #: How many of the steps are in force; the others have been undone but can be redone.
    applied: int = 0
    #: The rules chosen for validation; None if nothing was chosen.
    rules: list[Expectation] | None = None
    #: Variable -> {"description": …, "measurement_level": …}, for the codebook.
    descriptions: dict[str, dict[str, str]] = field(default_factory=dict)

    def locate(self, project_file: Path) -> Path:
        """Where the data should be."""
        if self.source.startswith(_SAMPLE):
            return SAMPLE_SURVEY
        return Path(os.path.normpath(project_file.parent / self.source))


def reference(source: Path, project_file: Path) -> str:
    """How the project file refers to the data."""
    if source == SAMPLE_SURVEY:
        return _SAMPLE + source.name
    try:
        return Path(os.path.relpath(source, project_file.parent)).as_posix()
    except ValueError:  # on another drive
        return source.as_posix()


def fingerprint(path: Path) -> dict[str, Any]:
    """The size and a checksum of both ends; reading gigabytes just for this would take too long."""
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as file:
        digest.update(file.read(_ENDS))
        file.seek(max(0, size - _ENDS))
        digest.update(file.read(_ENDS))
    return {"size": size, "sha256": digest.hexdigest()}


def write_project(path: Path, project: Project) -> None:
    """Save ``project``. The file that was there stays intact if this fails."""
    doc = {
        "project": {
            "generator": "dataset-wrangler",
            "version": _VERSION,
            "source": project.source,
            "read_options": project.read_options,
            "fingerprint": project.fingerprint,
            "steps": [step.to_dict() for step in project.steps],
            "applied": project.applied,
            "rules": None if project.rules is None else [r.to_dict() for r in project.rules],
            "descriptions": project.descriptions,
        }
    }
    draft = path.with_name(f".saving-{uuid4().hex}{path.suffix}")
    try:
        draft.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), "utf-8")
        os.replace(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def read_project(path: Path) -> Project:
    """Read a file written by :func:`write_project`; ValueError says what is wrong with others."""
    try:
        doc = yaml.safe_load(path.read_text("utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError):
        doc = None
    data = doc.get("project") if isinstance(doc, dict) else None
    if not isinstance(data, dict) or not isinstance(data.get("source"), str):
        raise ValueError(tr("project.unreadable"))
    version = data.get("version", _VERSION)
    if isinstance(version, int) and version > _VERSION:
        raise ValueError(tr("project.too_new"))
    try:
        steps = list(data.get("steps") or [])
        rules = data.get("rules")
        project = Project(
            source=data["source"],
            read_options=dict(data.get("read_options") or {}),
            fingerprint=dict(data.get("fingerprint") or {}),
            applied=min(len(steps), max(0, int(data.get("applied", len(steps))))),
            rules=None if rules is None else [Expectation.from_dict(item) for item in rules],
            descriptions={str(name): dict(info)
                          for name, info in dict(data.get("descriptions") or {}).items()},
        )
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ValueError(tr("project.unreadable")) from exc
    project.steps = commands_from(steps)  # names the step that cannot be read
    return project
