"""Settings dialog: language, confirmation of changes, and which local model answers."""

from __future__ import annotations

import time
from pathlib import Path
from urllib.parse import urlsplit

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.config import AppSettings, LLMSettings
from dataset_wrangler.core.i18n import LANGUAGE_NAMES, available_languages, tr
from dataset_wrangler.core.llm import LLMClient, is_local_address
from dataset_wrangler.core.llm.local_engine import (
    LocalModel,
    find_engine,
    find_models,
    suggested_model,
)
from dataset_wrangler.ui import theme
from dataset_wrangler.ui.workers import CallableWorker, run_worker



def _label(model: LocalModel) -> str:
    return f"{model.name}  ({model.size / 1e9:.1f} GB)"


class SettingsDialog(QDialog):
    """Edits a copy; :meth:`apply_to` writes the choices into the settings."""

    def __init__(self, settings: AppSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._llm = settings.llm
        self._engine_file = settings.llm.engine_file
        self._trial: LLMClient | None = None  # a model being tried out
        self._searching = True  # for downloaded models
        self.setWindowTitle(tr("settings.title"))
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)

        general = QFormLayout()
        self._language = QComboBox()
        for code in available_languages():
            self._language.addItem(LANGUAGE_NAMES.get(code, code), code)
        self._language.setCurrentIndex(max(0, self._language.findData(settings.ui.language)))
        general.addRow(tr("settings.language"), self._language)
        self._confirm = QComboBox()
        for mode in ("always", "loss", "never"):
            self._confirm.addItem(tr(f"settings.confirm.{mode}"), mode)
        self._confirm.setCurrentIndex(max(0, self._confirm.findData(settings.ui.confirm_steps)))
        general.addRow(tr("settings.confirm"), self._confirm)
        layout.addLayout(general)

        box = QGroupBox(tr("settings.ai"))
        inside = QVBoxLayout(box)
        self._enabled = QCheckBox(tr("settings.ai_enabled"))
        self._enabled.setChecked(settings.llm.enabled)
        self._enabled.toggled.connect(self._check)
        inside.addWidget(self._enabled)
        self._where = QComboBox()
        self._where.addItem(tr("settings.ai_in_app"), True)
        self._where.addItem(tr("settings.ai_on_server"), False)
        self._where.setCurrentIndex(self._where.findData(settings.llm.run_in_app))
        self._pages = QStackedWidget()
        self._pages.addWidget(self._build_own_page())
        self._pages.addWidget(self._build_server_page())
        self._pages.setCurrentIndex(self._where.currentIndex())
        self._where.currentIndexChanged.connect(self._pages.setCurrentIndex)
        self._where.currentIndexChanged.connect(self._check)
        where = QFormLayout()
        where.addRow(tr("settings.ai_where"), self._where)
        inside.addLayout(where)
        inside.addWidget(self._pages)
        row = QHBoxLayout()
        self._test = QPushButton(tr("settings.ai_test"))
        self._test.clicked.connect(self._try_out)
        row.addWidget(self._test)
        row.addStretch(1)
        inside.addLayout(row)
        self._status = QLabel()
        self._status.setWordWrap(True)
        inside.addWidget(self._status)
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
        self._check()
        self._look_for_models()

    def _build_own_page(self) -> QWidget:
        """Choosing a downloaded model that the program runs itself."""
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self._file = QComboBox()
        self._file.currentIndexChanged.connect(self._check)
        row.addWidget(self._file, stretch=1)
        other = QPushButton(tr("settings.ai_browse"))
        other.clicked.connect(self._choose_model)
        row.addWidget(other)
        form.addRow(tr("settings.ai_model"), row)
        self._own_hint = QLabel(tr("settings.ai_in_app_hint"))
        self._own_hint.setWordWrap(True)
        form.addRow(self._own_hint)
        self._find_engine = QPushButton(tr("settings.ai_find_engine"))
        self._find_engine.clicked.connect(self._choose_engine)
        form.addRow(self._find_engine)
        return page

    def _build_server_page(self) -> QWidget:
        """The address of a server that another program runs."""
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(0, 0, 0, 0)
        self._url = QLineEdit(self._llm.base_url)
        self._url.textChanged.connect(self._check)
        form.addRow(tr("settings.ai_url"), self._url)
        self._model = QComboBox()
        self._model.setEditable(True)
        self._model.addItem(self._llm.model)
        self._model.lineEdit().setPlaceholderText(tr("settings.ai_model_hint"))
        form.addRow(tr("settings.ai_model"), self._model)
        self._warning = QLabel(tr("settings.ai_remote"))
        self._warning.setWordWrap(True)
        self._warning.setStyleSheet(f"color: {theme.current().warning};")
        form.addRow(self._warning)
        return page

    # -- result ---------------------------------------------------------------------------

    def apply_to(self, settings: AppSettings) -> None:
        settings.ui.language = self._language.currentData()
        settings.ui.confirm_steps = self._confirm.currentData()
        settings.llm.enabled = self._enabled.isChecked()
        settings.llm.run_in_app = self._where.currentData()
        settings.llm.model_file = self._file.currentData() or ""
        settings.llm.engine_file = self._engine_file
        settings.llm.base_url = self._url.text().strip()
        settings.llm.model = self._model.currentText().strip()

    def done(self, result: int) -> None:
        if self._trial is not None:
            self._trial.close()
        super().done(result)

    # -- checking and trying out ----------------------------------------------------------

    def _check(self) -> None:
        """Allow saving and trying only what can work, and say what is missing."""
        url = self._url.text().strip()
        parts = urlsplit(url)
        address = parts.scheme in ("http", "https") and bool(parts.hostname)
        self._warning.setVisible(address and not is_local_address(url))
        if self._where.currentData():
            engine = bool(self._engine_file or find_engine())
            self._find_engine.setVisible(not engine)
            valid = engine and bool(self._file.currentData())
            problem = "settings.ai_no_model" if engine else "engine.not_found"
            if engine and self._searching:
                problem = "settings.ai_searching"
        else:
            valid, problem = address, "settings.ai_bad_url"
        self._ok.setEnabled(valid or not self._enabled.isChecked())
        self._test.setEnabled(valid and self._trial is None)
        self._status.setText("" if valid else tr(problem))

    def _try_out(self) -> None:
        if self._where.currentData():
            self._try_model()
        else:
            self._test_connection()

    # -- a model the program runs ---------------------------------------------------------

    def _look_for_models(self) -> None:
        saved = self._llm.model_file
        if saved:
            self._add_model(Path(saved))

        def found(models: list[LocalModel]) -> None:
            self._searching = False
            chosen = self._file.currentData()
            self._file.blockSignals(True)
            for model in models:
                if self._file.findData(str(model.path)) < 0:
                    self._add_model(model.path, model)
                else:
                    self._file.setItemText(self._file.findData(str(model.path)), _label(model))
            suggested = suggested_model(models)
            if not chosen and suggested:
                chosen = str(suggested.path)
            self._file.setCurrentIndex(self._file.findData(chosen))
            self._file.blockSignals(False)
            self._check()

        worker = CallableWorker(find_models)
        worker.signals.finished.connect(found)
        run_worker(worker, QThreadPool.globalInstance())

    def _add_model(self, path: Path, model: LocalModel | None = None) -> None:
        if self._file.findData(str(path)) < 0:
            self._file.addItem(_label(model) if model else path.stem, str(path))
            self._file.setItemData(self._file.count() - 1, str(path), Qt.ItemDataRole.ToolTipRole)

    def _choose_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("settings.ai_browse_title"), "", tr("settings.ai_gguf") + " (*.gguf)"
        )
        if path:
            self._add_model(Path(path))
            self._file.setCurrentIndex(self._file.findData(str(Path(path))))

    def _choose_engine(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("settings.ai_find_engine"), "",
                                              "llama-server (llama-server*)")
        if path:
            self._engine_file = path
            self._check()

    def _try_model(self) -> None:
        """Load the chosen model, let it say something, and free the memory again."""
        client = LLMClient(LLMSettings(
            run_in_app=True, model_file=self._file.currentData(), engine_file=self._engine_file
        ))
        self._trial = client
        self._test.setEnabled(False)
        self._status.setText(tr("settings.ai_loading"))

        def answer() -> float:
            started = time.perf_counter()
            try:
                client.chat([{"role": "user", "content": "Say OK."}], think=False)
            finally:
                client.close()
            return time.perf_counter() - started

        def show(text: str) -> None:
            self._trial = None
            self._check()
            self._status.setText(text)

        worker = CallableWorker(answer)
        worker.signals.finished.connect(
            lambda seconds: show(tr("settings.ai_model_ok", s=f"{seconds:.0f}")))
        worker.signals.failed.connect(show)
        run_worker(worker, QThreadPool.globalInstance())

    # -- a server somebody else runs ------------------------------------------------------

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
