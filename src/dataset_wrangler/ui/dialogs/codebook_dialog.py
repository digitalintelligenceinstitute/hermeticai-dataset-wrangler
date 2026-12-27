"""Codebook / data-dictionary dialog.

Builds a :class:`DataDictionary` from the current profile and labels, previews it (as the data
dictionary or an APA-style codebook), optionally enriches it with the local LLM, and exports to
Markdown / HTML / JSON / APA.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.codebook import (
    build_data_dictionary,
    to_apa_markdown,
    to_html,
    to_json,
    to_markdown,
)
from dataset_wrangler.core.codebook.enrich import apply_enrichment, enrich_dictionary
from dataset_wrangler.core.i18n import LANGUAGE_NAMES, Translator, available_languages, tr
from dataset_wrangler.ui.session import Session
from dataset_wrangler.ui.workers import CallableWorker, run_worker


class CodebookDialog(QDialog):
    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = session
        self._pool = QThreadPool.globalInstance()
        self.setWindowTitle(tr("codebook.title"))
        self.resize(820, 640)

        # Ensure we have a profile to build from.
        if session.profile is None and session.dataset is not None:
            session.recompute_profile()
        self._dictionary = (
            build_data_dictionary(session.dataset, session.profile)
            if session.dataset is not None and session.profile is not None
            else None
        )
        if self._dictionary is not None:  # written in an earlier session, or before a step
            apply_enrichment(self._dictionary, session.descriptions)

        self._build_ui()
        self._render()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)

        top = QHBoxLayout()
        self._view_selector = QComboBox()
        self._view_selector.addItem(tr("codebook.view_dictionary"), "dictionary")
        self._view_selector.addItem(tr("codebook.view_apa"), "apa")
        self._view_selector.currentIndexChanged.connect(self._render)
        top.addWidget(QLabel(tr("codebook.view")))
        top.addWidget(self._view_selector)
        # The document can be for other readers than the person working on it.
        self._language = QComboBox()
        for code in available_languages():
            self._language.addItem(LANGUAGE_NAMES.get(code, code), code)
        self._language.setCurrentIndex(
            max(0, self._language.findData(self._session.settings.ui.language)))
        self._language.currentIndexChanged.connect(self._render)
        top.addWidget(QLabel(tr("codebook.language")))
        top.addWidget(self._language)
        top.addStretch(1)

        self._enrich_btn = QPushButton(tr("codebook.enrich"))
        self._enrich_btn.clicked.connect(self._enrich)
        top.addWidget(self._enrich_btn)
        layout.addLayout(top)

        self._preview = QTextBrowser()
        self._preview.setOpenExternalLinks(False)
        # Render the codebook as a light "paper" regardless of the app theme, so the document
        # (which uses dark ink on a white page) is always legible and matches the exported HTML.
        self._preview.setStyleSheet(
            "QTextBrowser { background:#ffffff; color:#1a202c;"
            " border:1px solid rgba(0,0,0,0.15); border-radius:8px; }"
        )
        layout.addWidget(self._preview)

        self._status = QLabel("")
        layout.addWidget(self._status)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        for label, fmt in (
            ("Markdown (.md)", "markdown"),
            ("HTML (.html)", "html"),
            ("JSON (.json)", "json"),
            ("APA (.md)", "apa"),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, f=fmt: self._export(f))
            bottom.addWidget(btn)
        close_btn = QPushButton(tr("codebook.close"))
        close_btn.clicked.connect(self.accept)
        bottom.addWidget(close_btn)
        layout.addLayout(bottom)

    # -- rendering ------------------------------------------------------------------------

    def _render(self) -> None:
        if self._dictionary is None:
            self._preview.setPlainText(tr("assistant.no_dataset"))
            self._enrich_btn.setEnabled(False)
            return
        language = self._language.currentData()
        if self._view_selector.currentData() == "apa":
            self._preview.setMarkdown(to_apa_markdown(self._dictionary, language))
        else:
            self._preview.setHtml(to_html(self._dictionary, language))

    # -- enrichment -----------------------------------------------------------------------

    def _enrich(self) -> None:
        if self._dictionary is None:
            return
        self._enrich_btn.setEnabled(False)
        self._status.setText(tr("assistant.thinking"))
        language = self._language.currentData()  # the descriptions are part of the document
        dictionary = self._dictionary

        def task() -> int:
            return enrich_dictionary(dictionary, self._session.llm, language=language)

        worker = CallableWorker(task)
        worker.signals.finished.connect(self._on_enriched)
        worker.signals.failed.connect(self._on_enrich_failed)
        run_worker(worker, self._pool)

    def _on_enriched(self, updated: int) -> None:
        self._enrich_btn.setEnabled(True)
        if updated == 0:
            self._status.setText(tr("codebook.not_enriched"))
            return
        self._status.setText(tr("codebook.enriched", count=updated))
        assert self._dictionary is not None
        for variable in self._dictionary.variables:
            if variable.enriched:
                self._session.descriptions[variable.name] = {
                    "description": variable.description,
                    "measurement_level": variable.measurement_level,
                }
        self._render()

    def _on_enrich_failed(self, error: str) -> None:
        self._enrich_btn.setEnabled(True)
        self._status.setText(error)

    # -- export ---------------------------------------------------------------------------

    def _export(self, fmt: str) -> None:
        if self._dictionary is None:
            return
        dictionary, language = self._dictionary, self._language.currentData()
        render, file_filter, suffix = {
            "markdown": (lambda: to_markdown(dictionary, language), "Markdown (*.md)", ".md"),
            "html": (lambda: to_html(dictionary, language), "HTML (*.html)", ".html"),
            "json": (lambda: to_json(dictionary), "JSON (*.json)", ".json"),
            "apa": (lambda: to_apa_markdown(dictionary, language), "Markdown (*.md)", ".md"),
        }[fmt]
        default = f"{dictionary.dataset_name}_{Translator(language).gettext('codebook.file')}{suffix}"
        path, _ = QFileDialog.getSaveFileName(self, tr("codebook.export"), default, file_filter)
        if not path:
            return
        try:
            Path(path).write_text(render(), encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, tr("codebook.title"), str(exc))
            return
        self._status.setText(f"{tr('codebook.exported')} → {path}")
