"""Settings dialog: language, confirmation of changes, and the local AI server."""

from __future__ import annotations

from urllib.parse import urlsplit

from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.config import AppSettings, LLMSettings
from dataset_wrangler.core.i18n import available_languages, tr
from dataset_wrangler.core.llm import LLMClient, is_local_address
from dataset_wrangler.ui.workers import CallableWorker, run_worker

_LANGUAGE_NAMES = {"en": "English", "tr": "Türkçe"}


class SettingsDialog(QDialog):
    """Edits a copy; :meth:`apply_to` writes the choices into the settings."""

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._llm = settings.llm
        self.setWindowTitle(tr("settings.title"))
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)

        general = QFormLayout()
        self._language = QComboBox()
        for code in available_languages():
            self._language.addItem(_LANGUAGE_NAMES.get(code, code), code)
        self._language.setCurrentIndex(max(0, self._language.findData(settings.ui.language)))
        general.addRow(tr("settings.language"), self._language)
        self._confirm = QComboBox()
        for mode in ("always", "loss", "never"):
            self._confirm.addItem(tr(f"settings.confirm.{mode}"), mode)
        self._confirm.setCurrentIndex(max(0, self._confirm.findData(settings.ui.confirm_steps)))
        general.addRow(tr("settings.confirm"), self._confirm)
        layout.addLayout(general)

        box = QGroupBox(tr("settings.ai"))
        form = QFormLayout(box)
        self._enabled = QCheckBox(tr("settings.ai_enabled"))
        self._enabled.setChecked(settings.llm.enabled)
        form.addRow(self._enabled)
        self._url = QLineEdit(settings.llm.base_url)
        self._url.textChanged.connect(self._check_address)
        form.addRow(tr("settings.ai_url"), self._url)
        self._model = QComboBox()
        self._model.setEditable(True)
        self._model.addItem(settings.llm.model)
        self._model.lineEdit().setPlaceholderText(tr("settings.ai_model_hint"))
        form.addRow(tr("settings.ai_model"), self._model)
        row = QHBoxLayout()
        self._test = QPushButton(tr("settings.ai_test"))
        self._test.clicked.connect(self._test_connection)
        row.addWidget(self._test)
        row.addStretch(1)
        form.addRow(row)
        self._status = QLabel()
        self._status.setWordWrap(True)
        form.addRow(self._status)
        self._warning = QLabel(tr("settings.ai_remote"))
        self._warning.setWordWrap(True)
        self._warning.setStyleSheet("color: #dd6b20;")
        form.addRow(self._warning)
        layout.addWidget(box)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText(tr("settings.ok"))
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText(tr("unsaved.cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        layout.addWidget(buttons)
        self._check_address()

    # -- result ---------------------------------------------------------------------------

    def apply_to(self, settings: AppSettings) -> None:
        settings.ui.language = self._language.currentData()
        settings.ui.confirm_steps = self._confirm.currentData()
        settings.llm.enabled = self._enabled.isChecked()
        settings.llm.base_url = self._url.text().strip()
        settings.llm.model = self._model.currentText().strip()

    # -- AI server ------------------------------------------------------------------------

    def _check_address(self) -> None:
        url = self._url.text().strip()
        parts = urlsplit(url)
        valid = parts.scheme in ("http", "https") and bool(parts.hostname)
        self._ok.setEnabled(valid)
        self._test.setEnabled(valid)
        self._warning.setVisible(valid and not is_local_address(url))
        self._status.setText("" if valid else tr("settings.ai_bad_url"))

    def _test_connection(self) -> None:
        self._status.setText(tr("settings.ai_testing"))
        self._test.setEnabled(False)
        client = LLMClient(LLMSettings(
            base_url=self._url.text().strip(), api_key=self._llm.api_key, request_timeout_s=8
        ))

        def found(models: list[str]) -> None:
            self._test.setEnabled(True)
            self._status.setText(tr("settings.ai_ok", count=len(models)))
            current = self._model.currentText()
            self._model.clear()
            self._model.addItems(["", *models])
            self._model.setCurrentText(current)

        def failed(error: str) -> None:
            self._test.setEnabled(True)
            self._status.setText(tr("settings.ai_failed", error=error))

        worker = CallableWorker(client.list_models)
        worker.signals.finished.connect(found)
        worker.signals.failed.connect(failed)
        run_worker(worker, QThreadPool.globalInstance())
