"""Validation & quality-score dialog.

Shows the data-quality score, an editable set of auto-suggested expectations, runs them against the
data, and exports the schema (YAML). Failed expectations lower the validity dimension of the score.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.i18n import tr
from dataset_wrangler.core.quality import compute_quality_score
from dataset_wrangler.core.validation import (
    ValidationReport,
    expectations_from_yaml,
    expectations_to_yaml,
    suggest_expectations,
    validate,
)
from dataset_wrangler.core.validation.models import Expectation
from dataset_wrangler.ui import theme
from dataset_wrangler.ui.session import Session
from dataset_wrangler.ui.workers import CallableWorker, run_worker


def _grade_color(grade: str) -> str:
    pal = theme.current()
    return {"A": pal.success, "B": pal.success, "F": pal.danger}.get(grade, pal.warning)


class ValidationDialog(QDialog):
    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = session
        self._pool = QThreadPool.globalInstance()
        self._report: ValidationReport | None = None
        self.setWindowTitle(tr("validation.title"))
        self.resize(760, 640)

        if session.profile is None and session.dataset is not None:
            session.recompute_profile()

        suggested = (
            suggest_expectations(session.dataset, session.profile)
            if session.dataset is not None and session.profile is not None
            else []
        )
        # The rules chosen earlier, then whatever else suits the data as it is now.
        chosen = session.rules if session.rules is not None else suggested
        known = [rule.to_dict() for rule in chosen]
        self._expectations: list[Expectation] = [
            *chosen, *(rule for rule in suggested if rule.to_dict() not in known)]

        self._build_ui()
        self._populate_expectations(ticked=len(chosen))
        self._untouched = known if session.rules is None else None
        self._refresh_score()

    # -- construction ---------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        self._score_label = QLabel()
        self._score_label.setTextFormat(Qt.TextFormat.RichText)
        self._score_label.setWordWrap(True)
        layout.addWidget(self._score_label)

        self._table = QTableWidget(0, 3)
        self._table.setHorizontalHeaderLabels([tr("validation.include"),
                                               tr("validation.expectation"), tr("validation.result")])
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._table)

        buttons = QHBoxLayout()
        run_btn = QPushButton(tr("validation.run"))
        run_btn.clicked.connect(self._run)
        export_btn = QPushButton(tr("validation.export_schema"))
        export_btn.clicked.connect(self._export_schema)
        close_btn = QPushButton(tr("codebook.close"))
        close_btn.clicked.connect(self.accept)
        load_btn = QPushButton(tr("validation.load_schema"))
        load_btn.clicked.connect(self._load_schema)
        buttons.addWidget(run_btn)
        buttons.addWidget(load_btn)
        buttons.addWidget(export_btn)
        buttons.addStretch(1)
        buttons.addWidget(close_btn)
        layout.addLayout(buttons)

    def _populate_expectations(self, ticked: int) -> None:
        """Show the rules, the first ``ticked`` of them as chosen."""
        self._table.setRowCount(len(self._expectations))
        for row, exp in enumerate(self._expectations):
            check = QTableWidgetItem()
            check.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            check.setCheckState(
                Qt.CheckState.Checked if row < ticked else Qt.CheckState.Unchecked)
            check.setData(Qt.ItemDataRole.UserRole, exp)
            self._table.setItem(row, 0, check)
            self._table.setItem(row, 1, QTableWidgetItem(exp.describe()))
            self._table.setItem(row, 2, QTableWidgetItem(""))

    # -- score ----------------------------------------------------------------------------

    def _refresh_score(self, pass_rate: float | None = None) -> None:
        if self._session.profile is None:
            self._score_label.setText(tr("assistant.no_dataset"))
            return
        score = compute_quality_score(self._session.profile)
        if pass_rate is not None and 100 * pass_rate < score.validity:
            # The suggested rules describe the data as it is, so they always pass. Passing them must
            # not hide problems the profile has already found; failing them does lower the score.
            score = compute_quality_score(self._session.profile, validation_pass_rate=pass_rate)
        color = _grade_color(score.grade)
        bars = "&nbsp;&nbsp;".join(
            f"{tr('validation.' + dim)}: <b>{getattr(score, dim):.0f}</b>"
            for dim in ("completeness", "uniqueness", "consistency", "validity")
        )
        notes = ""
        if score.notes:
            notes = "<br><small>" + " · ".join(score.notes) + "</small>"
        self._score_label.setText(
            f"<h2 style='color:{color};margin:0'>{score.overall:.0f} / 100 "
            f"&nbsp;({score.grade})</h2>{bars}{notes}"
        )

    # -- run ------------------------------------------------------------------------------

    def _checked_expectations(self) -> list[Expectation]:
        out = []
        for row in range(self._table.rowCount()):
            item = self._table.item(row, 0)
            if item.checkState() == Qt.CheckState.Checked:
                out.append(item.data(Qt.ItemDataRole.UserRole))
        return out

    def _run(self) -> None:
        if self._session.dataset is None:
            return
        expectations = self._checked_expectations()
        dataset = self._session.dataset

        def task() -> ValidationReport:
            return validate(dataset, expectations)

        worker = CallableWorker(task)
        worker.signals.finished.connect(self._show_results)
        worker.signals.failed.connect(
            lambda e: QMessageBox.critical(self, tr("validation.title"), e)
        )
        run_worker(worker, self._pool)

    def _show_results(self, report: ValidationReport) -> None:
        self._report = report
        pal = theme.current()
        # Map each result back to its row by matching the expectation object identity.
        checked_rows = [r for r in range(self._table.rowCount())
                        if self._table.item(r, 0).checkState() == Qt.CheckState.Checked]
        for row, result in zip(checked_rows, report.results):
            cell = QTableWidgetItem(
                ("✓ " if result.success else "✗ ") + result.message
            )
            cell.setForeground(QColor(pal.success if result.success else pal.danger))
            cell.setToolTip(result.message)
            self._table.setItem(row, 2, cell)
        self._refresh_score(pass_rate=report.success_rate)

    # -- load / export --------------------------------------------------------------------

    def _load_schema(self) -> None:
        """Replace the suggested rules with the ones from a schema file."""
        path, _ = QFileDialog.getOpenFileName(
            self, tr("validation.load_schema"), self._session.settings.last_directory,
            "YAML (*.yaml *.yml)",
        )
        if not path:
            return
        try:
            expectations = expectations_from_yaml(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError):
            expectations = []
        if not expectations:
            QMessageBox.warning(self, tr("validation.title"), tr("error.not_a_schema"))
            return
        self._expectations = expectations
        self._populate_expectations(ticked=len(expectations))
        self._refresh_score()

    def done(self, result: int) -> None:
        """Remember the choice with the rest of the work, unless it is only the suggestion."""
        chosen = self._checked_expectations()
        if self._session.dataset is not None and (
            [rule.to_dict() for rule in chosen] != self._untouched
        ):
            self._session.rules = chosen
        super().done(result)

    def _export_schema(self) -> None:
        expectations = self._checked_expectations()
        if not expectations:
            return
        name = self._session.dataset.name if self._session.dataset else "schema"
        path, _ = QFileDialog.getSaveFileName(
            self, tr("validation.export_schema"), f"{name}_schema.yaml", "YAML (*.yaml *.yml)"
        )
        if not path:
            return
        Path(path).write_text(expectations_to_yaml(expectations, name=name), encoding="utf-8")
