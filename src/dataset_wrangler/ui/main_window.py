"""The main application window: table view, filter bar, and dockable panels.

Wires together the :class:`Session` (state) with the visual panels. Long-running work (loading,
profiling) runs in the global thread pool so the window stays responsive on large files.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QAction, QActionGroup, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.codegen import to_pandas_script, to_polars_script, to_yaml_pipeline
from dataset_wrangler.core.config import save_settings
from dataset_wrangler.core.i18n import set_language, tr
from dataset_wrangler.core.io import read_filter_string
from dataset_wrangler.core.profiling import DatasetProfile
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.commands import FilterRows
from dataset_wrangler.ui import theme
from dataset_wrangler.ui.dialogs import CodebookDialog, GuideDialog, ValidationDialog
from dataset_wrangler.ui.models import PolarsTableModel
from dataset_wrangler.ui.panels import (
    AssistantPanel,
    HistoryPanel,
    ProfilePanel,
    QualityPanel,
    VizPanel,
)
from dataset_wrangler.ui.session import Session
from dataset_wrangler.ui.workers import CallableWorker, run_worker


class MainWindow(QMainWindow):
    def __init__(self, session: Session | None = None) -> None:
        super().__init__()
        self.session = session or Session()
        set_language(self.session.settings.ui.language)
        self._pool = QThreadPool.globalInstance()
        self._busy = False  # True while a heavy (model) command runs off-thread
        self._docks: list[QDockWidget] = []  # for the View menu's show/hide toggles

        self.setWindowTitle(f"{theme.APP_NAME} — {tr('app.subtitle')}")
        self.setWindowIcon(theme.brand_icon())
        self.resize(1320, 840)

        self._build_central()
        self._build_panels()
        self._build_menus()
        self.statusBar().showMessage(tr("status.ready"))

    # -- construction ---------------------------------------------------------------------

    def _build_central(self) -> None:
        central = QWidget()
        layout = QVBoxLayout(central)

        # SQL-like filter bar.
        filter_row = QHBoxLayout()
        self._filter_input = QLineEdit()
        self._filter_input.setPlaceholderText("SQL filter, e.g.  age > 35 AND gender = 'F'")
        self._filter_input.returnPressed.connect(self._apply_filter)
        filter_btn = QPushButton("Filter")
        filter_btn.setProperty("primary", True)
        filter_btn.clicked.connect(self._apply_filter)
        filter_row.addWidget(self._filter_input)
        filter_row.addWidget(filter_btn)
        layout.addLayout(filter_row)

        self._table_view = QTableView()
        self._table_model = PolarsTableModel()
        self._table_view.setModel(self._table_model)
        self._table_view.setSortingEnabled(False)
        self._table_view.setAlternatingRowColors(True)
        layout.addWidget(self._table_view)

        self.setCentralWidget(central)

    def _build_panels(self) -> None:
        self._profile_panel = ProfilePanel()
        self._history_panel = HistoryPanel()
        self._quality_panel = QualityPanel(self.session)
        self._viz_panel = VizPanel(self.session)
        self._assistant_panel = AssistantPanel(self.session)

        self._history_panel.undo_requested.connect(self._on_undo)
        self._history_panel.redo_requested.connect(self._on_redo)
        self._quality_panel.command_approved.connect(self._apply_command)
        self._assistant_panel.command_approved.connect(self._apply_command)

        self._add_dock(tr("panel.profile"), self._profile_panel, Qt.DockWidgetArea.RightDockWidgetArea)
        self._add_dock(tr("panel.history"), self._history_panel, Qt.DockWidgetArea.RightDockWidgetArea)
        self._add_dock(
            tr("panel.quality_tools"), self._quality_panel, Qt.DockWidgetArea.LeftDockWidgetArea
        )
        self._add_dock(
            tr("panel.assistant"), self._assistant_panel, Qt.DockWidgetArea.RightDockWidgetArea
        )
        self._add_dock(
            tr("panel.visualization"), self._viz_panel, Qt.DockWidgetArea.BottomDockWidgetArea
        )

    def _add_dock(self, title: str, widget: QWidget, area: Qt.DockWidgetArea) -> QDockWidget:
        dock = QDockWidget(title, self)
        dock.setWidget(widget)
        dock.setObjectName(title)
        self.addDockWidget(area, dock)
        self._docks.append(dock)
        return dock

    def _build_menus(self) -> None:
        menubar = self.menuBar()
        menubar.setCornerWidget(theme.make_brand_widget(), Qt.Corner.TopRightCorner)

        file_menu = menubar.addMenu(tr("menu.file"))
        open_action = QAction(tr("menu.file.open"), self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._open_file)
        file_menu.addAction(open_action)

        save_action = QAction(tr("menu.file.save"), self)
        save_action.setShortcut(QKeySequence.StandardKey.SaveAs)
        save_action.triggered.connect(self._save_file)
        file_menu.addAction(save_action)

        file_menu.addSeparator()
        export_menu = file_menu.addMenu("Export pipeline")
        for label, handler in (
            ("Polars script (.py)", lambda: self._export_script("polars")),
            ("pandas script (.py)", lambda: self._export_script("pandas")),
            ("YAML pipeline (.yaml)", self._export_yaml),
        ):
            action = QAction(label, self)
            action.triggered.connect(handler)
            export_menu.addAction(action)

        file_menu.addSeparator()
        exit_action = QAction(tr("menu.file.exit"), self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        edit_menu = menubar.addMenu("Edit")
        undo_action = QAction(tr("history.undo"), self)
        undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        undo_action.triggered.connect(self._on_undo)
        redo_action = QAction(tr("history.redo"), self)
        redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        redo_action.triggered.connect(self._on_redo)
        edit_menu.addAction(undo_action)
        edit_menu.addAction(redo_action)

        self._build_view_menu(menubar)

        docs_menu = menubar.addMenu(tr("menu.docs"))
        codebook_action = QAction(tr("menu.docs.codebook"), self)
        codebook_action.triggered.connect(self._open_codebook)
        docs_menu.addAction(codebook_action)

        validation_action = QAction(tr("menu.docs.validation"), self)
        validation_action.triggered.connect(self._open_validation)
        docs_menu.addAction(validation_action)

        guide_action = QAction(tr("menu.docs.guide"), self)
        guide_action.triggered.connect(self._open_guide)
        docs_menu.addAction(guide_action)

        help_menu = menubar.addMenu(tr("menu.help"))
        about_action = QAction(tr("menu.help.about"), self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _build_view_menu(self, menubar) -> None:
        view_menu = menubar.addMenu(tr("menu.view"))

        # Theme picker (exclusive).
        theme_menu = view_menu.addMenu(tr("view.theme"))
        self._theme_group = QActionGroup(self)
        self._theme_group.setExclusive(True)
        for name in theme.THEME_LABELS:
            action = QAction(tr(f"view.theme.{name}"), self, checkable=True)
            action.setChecked(self.session.settings.ui.theme == name)
            action.triggered.connect(lambda _=False, n=name: self._set_theme(n))
            self._theme_group.addAction(action)
            theme_menu.addAction(action)

        # Font size (exclusive).
        font_menu = view_menu.addMenu(tr("view.font"))
        self._font_group = QActionGroup(self)
        self._font_group.setExclusive(True)
        for size in theme.FONT_SIZES:
            action = QAction(tr(f"view.font.{size}"), self, checkable=True)
            action.setChecked(self.session.settings.ui.font_size == size)
            action.triggered.connect(lambda _=False, s=size: self._set_font_size(s))
            self._font_group.addAction(action)
            font_menu.addAction(action)

        view_menu.addSeparator()
        # Show/hide panels — each dock's built-in toggle re-opens it after it was closed.
        panels_menu = view_menu.addMenu(tr("view.panels"))
        for dock in self._docks:
            panels_menu.addAction(dock.toggleViewAction())

    def _apply_appearance(self) -> None:
        app = QApplication.instance()
        theme.apply_theme(app, self.session.settings.ui.theme, self.session.settings.ui.font_size)
        # The brand wordmark colour depends on the theme, so rebuild the corner widget.
        self.menuBar().setCornerWidget(theme.make_brand_widget(), Qt.Corner.TopRightCorner)
        save_settings(self.session.settings)

    def _set_theme(self, name: str) -> None:
        self.session.settings.ui.theme = name
        self._apply_appearance()

    def _set_font_size(self, size: str) -> None:
        self.session.settings.ui.font_size = size
        self._apply_appearance()

    def _open_guide(self) -> None:
        GuideDialog(self).exec()

    # -- file IO --------------------------------------------------------------------------

    def _open_file(self) -> None:
        start_dir = self.session.settings.last_directory or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, tr("menu.file.open"), start_dir, read_filter_string()
        )
        if not path:
            return
        self.statusBar().showMessage(tr("status.loading", name=Path(path).name))

        def load() -> DatasetProfile:
            self.session.open_path(path)
            return self.session.recompute_profile()

        worker = CallableWorker(load)
        worker.signals.finished.connect(lambda profile: self._on_loaded(path, profile))
        worker.signals.failed.connect(self._on_load_failed)
        run_worker(worker, self._pool)

    def _on_loaded(self, path: str, profile: DatasetProfile) -> None:
        self.session.settings.last_directory = str(Path(path).parent)
        self._refresh_all(profile)
        ov = profile.overview
        self.statusBar().showMessage(tr("status.loaded", rows=ov.n_rows, cols=ov.n_columns))

    def _on_load_failed(self, error: str) -> None:
        QMessageBox.critical(self, tr("app.title"), tr("error.open_failed", error=error))
        self.statusBar().showMessage(tr("status.ready"))

    def _save_file(self) -> None:
        if self.session.dataset is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, tr("menu.file.save"), self.session.settings.last_directory
        )
        if not path:
            return
        try:
            self.session.save_path(path)
            self.statusBar().showMessage(f"Saved → {path}")
        except Exception as exc:  # noqa: BLE001 - surfaced to the user
            QMessageBox.critical(self, tr("app.title"), str(exc))

    # -- transformations ------------------------------------------------------------------

    def _apply_filter(self) -> None:
        predicate = self._filter_input.text().strip()
        if predicate and self.session.dataset is not None:
            self._apply_command(FilterRows(predicate))

    def _apply_command(self, command: Command) -> None:
        if self._busy:
            return  # a heavy operation is in progress; ignore new work until it finishes
        if getattr(command, "heavy", False):
            self._apply_command_async(command)
            return
        try:
            self.session.apply_command(command)
        except Exception as exc:  # noqa: BLE001 - bad filter etc. surfaced to the user
            QMessageBox.warning(self, tr("app.title"), str(exc))
            return
        self._reprofile_and_refresh()

    def _apply_command_async(self, command: Command) -> None:
        """Apply a heavy command (model fit / embedding) off the main thread."""
        self._set_busy(True)

        def work() -> None:
            self.session.apply_command(command)

        worker = CallableWorker(work)
        worker.signals.finished.connect(lambda _=None: self._on_heavy_finished())
        worker.signals.failed.connect(self._on_heavy_failed)
        run_worker(worker, self._pool)

    def _on_heavy_finished(self) -> None:
        self._set_busy(False)
        self._reprofile_and_refresh()

    def _on_heavy_failed(self, error: str) -> None:
        self._set_busy(False)
        self.statusBar().showMessage(tr("status.ready"))
        QMessageBox.warning(self, tr("app.title"), error)

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            self.statusBar().showMessage(tr("status.working"))
        else:
            QGuiApplication.restoreOverrideCursor()
            self.statusBar().showMessage(tr("status.ready"))

    def _on_undo(self) -> None:
        if self._busy:
            return
        self.session.undo()
        self._reprofile_and_refresh()

    def _on_redo(self) -> None:
        if self._busy:
            return
        self.session.redo()
        self._reprofile_and_refresh()

    def _reprofile_and_refresh(self) -> None:
        if self.session.dataset is None:
            return

        def work() -> DatasetProfile:
            return self.session.recompute_profile()

        worker = CallableWorker(work)
        worker.signals.finished.connect(self._refresh_all)
        worker.signals.failed.connect(lambda e: self.statusBar().showMessage(e))
        run_worker(worker, self._pool)

    # -- refresh --------------------------------------------------------------------------

    def _refresh_all(self, profile: DatasetProfile | None = None) -> None:
        dataset = self.session.dataset
        if dataset is not None:
            page = dataset.head(self.session.settings.ui.table_page_size)
            self._table_model.set_frame(page)
        if profile is not None:
            self._profile_panel.show_profile(profile)
        self._history_panel.update_history(self.session.history)
        self._quality_panel.refresh_columns()
        self._viz_panel.refresh_columns()

    # -- exports --------------------------------------------------------------------------

    def _commands(self) -> list[Command]:
        return self.session.history.applied_commands() if self.session.history else []

    def _export_script(self, flavour: str) -> None:
        if not self._commands():
            QMessageBox.information(self, tr("app.title"), tr("history.empty"))
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export script", "", "Python (*.py)")
        if not path:
            return
        code = (to_polars_script if flavour == "polars" else to_pandas_script)(self._commands())
        Path(path).write_text(code, encoding="utf-8")
        self.statusBar().showMessage(f"Exported {flavour} script → {path}")

    def _export_yaml(self) -> None:
        if not self._commands():
            QMessageBox.information(self, tr("app.title"), tr("history.empty"))
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export pipeline", "", "YAML (*.yaml *.yml)")
        if not path:
            return
        Path(path).write_text(to_yaml_pipeline(self._commands()), encoding="utf-8")
        self.statusBar().showMessage(f"Exported pipeline → {path}")

    # -- misc -----------------------------------------------------------------------------

    def closeEvent(self, event: object) -> None:  # noqa: N802 - Qt override
        """Let in-flight profiling/IO workers finish before the widgets are torn down."""
        self._pool.waitForDone(3000)
        super().closeEvent(event)

    def _open_codebook(self) -> None:
        if self.session.dataset is None:
            QMessageBox.information(self, tr("app.title"), tr("history.empty"))
            return
        CodebookDialog(self.session, self).exec()

    def _open_validation(self) -> None:
        if self.session.dataset is None:
            QMessageBox.information(self, tr("app.title"), tr("history.empty"))
            return
        ValidationDialog(self.session, self).exec()

    def _show_about(self) -> None:
        pal = theme.current()
        box = QMessageBox(self)
        box.setWindowTitle(tr("menu.help.about"))
        box.setIconPixmap(theme.render_tower(96))
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(
            f"<div style='font-family:Georgia,serif;font-size:20px;color:{pal.heading};'>"
            f"Hermetic<span style='color:{pal.amber};'>AI</span></div>"
            f"<div style='color:{pal.accent};font-size:12px;margin-bottom:10px;'>"
            f"by {theme.ORG_NAME}</div>"
            f"<p style='color:{pal.text};'>A local-first, AI-assisted data wrangling workbench "
            f"for researchers.</p>"
            f"<p style='color:{pal.muted};'>Everything runs on your machine. "
            f"No data leaves the computer.</p>"
            f"<p style='color:{pal.muted};font-size:11px;letter-spacing:1px;'>"
            f"{theme.CITIES}</p>"
        )
        box.exec()
