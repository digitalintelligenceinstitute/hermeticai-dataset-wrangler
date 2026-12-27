"""The main application window: table view, filter bar, and dockable panels.

Wires together the :class:`Session` (state) with the visual panels. Long-running work (loading,
profiling) runs in the global thread pool so the window stays responsive on large files.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QPoint, Qt, QThreadPool, QTimer
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QDragEnterEvent,
    QDropEvent,
    QKeySequence,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableView,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.codegen import (
    from_yaml_pipeline,
    to_pandas_script,
    to_polars_script,
    to_yaml_pipeline,
)
from dataset_wrangler.core.config import save_settings
from dataset_wrangler.core.errors import explain
from dataset_wrangler.core.i18n import grouped, set_language, tr
from dataset_wrangler.core.io import (
    read_filter_string,
    supported_read_extensions,
    supported_write_extensions,
    with_known_extension,
    write_filter_for,
    write_filters,
)
from dataset_wrangler.core.progress import Task
from dataset_wrangler.core.project import EXTENSION, read_project
from dataset_wrangler.core.samples import SAMPLE_SURVEY
from dataset_wrangler.core.transform.base import Command
from dataset_wrangler.core.transform.commands import FilterRows
from dataset_wrangler.core.transform.conditions import readable_condition
from dataset_wrangler.ui import theme
from dataset_wrangler.ui.column_menu import build_column_menu
from dataset_wrangler.ui.dialogs import (
    ChangeDialog,
    CodeAnswersDialog,
    CodebookDialog,
    EditStepDialog,
    FilterDialog,
    GroupByDialog,
    GuideDialog,
    ImportDialog,
    MergeDialog,
    MissingCodesDialog,
    PivotDialog,
    ReverseDialog,
    ScaleDialog,
    SettingsDialog,
    SortDialog,
    SplitDialog,
    StepDialog,
    UnpivotDialog,
    ValidationDialog,
    allow_download,
    effects,
    needs_import_dialog,
)
from dataset_wrangler.ui.models import PolarsTableModel
from dataset_wrangler.ui.panels import (
    AssistantPanel,
    HistoryPanel,
    ProfilePanel,
    QualityPanel,
    VizPanel,
)
from dataset_wrangler.ui.session import Loaded, Prepared, Session
from dataset_wrangler.ui.widgets import (
    ColumnFinder,
    ColumnHeader,
    FilterInput,
    MemoryNote,
    StartPage,
    WorkStrip,
)
from dataset_wrangler.ui.workers import CallableWorker, run_worker

_RECENT_FILES = 5


class MainWindow(QMainWindow):
    def __init__(self, session: Session | None = None) -> None:
        super().__init__()
        self.session = session or Session()
        set_language(self.session.settings.ui.language)
        self._pool = QThreadPool.globalInstance()
        self._task: Task | None = None  # the file or step being worked on off-thread
        self._shown = False
        self._closing = False  # True once the user has decided what happens to unsaved steps
        self._docks: list[QDockWidget] = []  # for the View menu's show/hide toggles
        self._need_data: list[QAction] = []  # menu entries that make no sense without data

        self.setWindowIcon(theme.brand_icon())
        self.setDockNestingEnabled(True)
        self.setAcceptDrops(True)
        self._build()
        self._default_state = self.saveState()
        self._restore_window()
        self._update_title()

    def _build(self) -> None:
        self._build_central()
        self._build_panels()
        self._build_menus()
        self._build_status_bar()
        self._show_recent()
        self._show_what_is_possible()

    def _rebuild(self) -> None:
        """Create every widget again, e.g. in another language, and keep the open work."""
        state = self.saveState()
        for dock in self._docks:
            self.removeDockWidget(dock)
            dock.deleteLater()
        self._docks.clear()
        self._need_data.clear()
        self.menuBar().clear()
        self._build()
        self.restoreState(state)
        self._refresh_all()

    def _restore_window(self) -> None:
        """Bring back the size and arrangement of the last session, if they still fit."""
        ui = self.session.settings.ui
        available = self.screen().availableGeometry()
        self.resize(min(1320, available.width() - 40), min(840, available.height() - 60))
        self._set_default_widths()
        if ui.window_geometry:
            self.restoreGeometry(QByteArray.fromBase64(ui.window_geometry.encode()))
        if ui.window_state:
            self.restoreState(QByteArray.fromBase64(ui.window_state.encode()))

    def _reset_layout(self) -> None:
        self.restoreState(self._default_state)
        for dock in self._docks:
            dock.show()
        self._set_default_widths()

    def _set_default_widths(self) -> None:
        self.resizeDocks(self._docks[:2], [370, 400], Qt.Orientation.Horizontal)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        # Qt only honours dock widths once the window is on screen.
        if not self._shown and not self.session.settings.ui.window_state:
            self._set_default_widths()
        self._shown = True

    # -- construction ---------------------------------------------------------------------

    def _build_central(self) -> None:
        data_tab = QWidget()
        layout = QVBoxLayout(data_tab)
        layout.setContentsMargins(8, 8, 8, 4)

        # SQL-like filter bar.
        filter_row = QHBoxLayout()
        self._filter_input = FilterInput()
        self._filter_input.setPlaceholderText(tr("filter.placeholder"))
        self._filter_input.returnPressed.connect(self._apply_filter)
        filter_btn = QPushButton(tr("filter.apply"))
        filter_btn.setProperty("primary", True)
        filter_btn.clicked.connect(self._apply_filter)
        choose_btn = QPushButton(tr("filter.build"))
        choose_btn.setToolTip(tr("filter.build_hint"))
        choose_btn.clicked.connect(lambda: self._choose_filter())
        filter_row.addWidget(self._filter_input)
        filter_row.addWidget(filter_btn)
        filter_row.addWidget(choose_btn)
        layout.addLayout(filter_row)

        self._table_view = QTableView()
        self._table_model = PolarsTableModel()
        self._table_view.setModel(self._table_model)
        self._table_view.setSortingEnabled(False)
        self._table_view.setAlternatingRowColors(True)
        self._header = ColumnHeader(self._table_view)
        self._header.menu_requested.connect(self._show_column_menu)
        self._table_view.setHorizontalHeader(self._header)
        layout.addWidget(self._table_view)

        below = QHBoxLayout()
        self._size_label = QLabel()
        below.addWidget(self._size_label, 1)
        self._finder = ColumnFinder()
        self._finder.found.connect(self._show_column)
        below.addWidget(self._finder)
        layout.addLayout(below)

        self._viz_panel = VizPanel(self.session)
        self._tabs = QTabWidget()
        self._tabs.setDocumentMode(True)
        self._tabs.addTab(data_tab, tr("panel.data"))
        self._tabs.addTab(self._viz_panel, tr("panel.visualization"))
        self._start_page = StartPage()
        self._start_page.open_requested.connect(self._open_file)
        self._start_page.sample_requested.connect(self._open_sample)
        self._start_page.path_chosen.connect(self._open_recent)
        self._pages = QStackedWidget()
        self._pages.addWidget(self._start_page)
        self._pages.addWidget(self._tabs)
        self.setCentralWidget(self._pages)

    def _build_panels(self) -> None:
        self._profile_panel = ProfilePanel()
        self._profile_panel.column_chosen.connect(self._show_column)
        self._history_panel = HistoryPanel()
        self._quality_panel = QualityPanel(self.session, self._run)
        self._assistant_panel = AssistantPanel(self.session)

        self._history_panel.undo_requested.connect(self._on_undo)
        self._history_panel.redo_requested.connect(self._on_redo)
        self._history_panel.go_requested.connect(self._go_to_step)
        self._history_panel.change_requested.connect(self._change_step)
        self._history_panel.remove_requested.connect(self._remove_step)
        self._quality_panel.command_approved.connect(self._apply_command)
        self._assistant_panel.steps_approved.connect(self._apply_proposals)

        left, right = Qt.DockWidgetArea.LeftDockWidgetArea, Qt.DockWidgetArea.RightDockWidgetArea
        self._add_dock("quality_tools", self._quality_panel, left)
        profile = self._add_dock("profile", self._profile_panel, right)
        # One on top of the other: side by side they need more height than a laptop screen has.
        for name, panel in (("history", self._history_panel), ("assistant", self._assistant_panel)):
            self.tabifyDockWidget(profile, self._add_dock(name, panel, right))
        self.setTabPosition(right, QTabWidget.TabPosition.North)
        profile.raise_()

    def _add_dock(self, name: str, widget: QWidget, area: Qt.DockWidgetArea) -> QDockWidget:
        dock = QDockWidget(tr(f"panel.{name}"), self)
        dock.setWidget(widget)
        # Identifies the dock in the saved layout, so it must not depend on the language.
        dock.setObjectName(name)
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
        self._recent_menu = file_menu.addMenu(tr("menu.file.recent"))

        keep_action = QAction(tr("menu.file.save_work"), self)
        keep_action.setShortcut(QKeySequence.StandardKey.Save)
        keep_action.triggered.connect(lambda: self._save_work())
        file_menu.addAction(keep_action)
        save_action = QAction(tr("menu.file.save"), self)
        save_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        save_action.triggered.connect(lambda: self._save_file())
        file_menu.addAction(save_action)

        file_menu.addSeparator()
        export_menu = file_menu.addMenu(tr("menu.file.export_pipeline"))
        for label, handler in (
            (tr("export.polars"), lambda: self._export_script("polars")),
            (tr("export.pandas"), lambda: self._export_script("pandas")),
            (tr("export.yaml"), self._export_yaml),
        ):
            action = QAction(label, self)
            action.triggered.connect(handler)
            export_menu.addAction(action)
        load_action = QAction(tr("menu.file.load_pipeline"), self)
        load_action.triggered.connect(self._load_pipeline)
        file_menu.addAction(load_action)

        file_menu.addSeparator()
        settings_action = QAction(tr("menu.settings"), self)
        settings_action.triggered.connect(self._open_settings)
        file_menu.addAction(settings_action)

        file_menu.addSeparator()
        exit_action = QAction(tr("menu.file.exit"), self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        self._need_data += [keep_action, save_action, export_menu.menuAction(), load_action]

        edit_menu = menubar.addMenu(tr("menu.edit"))
        undo_action = QAction(tr("history.undo"), self)
        undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        undo_action.triggered.connect(self._on_undo)
        redo_action = QAction(tr("history.redo"), self)
        redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        redo_action.triggered.connect(self._on_redo)
        edit_menu.addAction(undo_action)
        edit_menu.addAction(redo_action)
        edit_menu.addSeparator()
        find_action = QAction(tr("menu.edit.find_column"), self)
        find_action.setShortcut(QKeySequence.StandardKey.Find)
        find_action.triggered.connect(self._find_column)
        edit_menu.addAction(find_action)
        self._need_data += [undo_action, redo_action, find_action]

        for title, entries in (
            ("menu.transform", (
                ("menu.transform.sort", SortDialog), ("menu.transform.split", SplitDialog),
                ("menu.transform.merge", MergeDialog), ("menu.transform.group", GroupByDialog),
                ("menu.transform.pivot", PivotDialog), ("menu.transform.unpivot", UnpivotDialog),
            )),
            ("menu.survey", (
                ("menu.survey.missing", MissingCodesDialog),
                ("menu.survey.code", CodeAnswersDialog),
                ("menu.survey.reverse", ReverseDialog), ("menu.survey.scale", ScaleDialog),
            )),
        ):
            menu = menubar.addMenu(tr(title))
            self._need_data.append(menu.menuAction())
            for label, dialog in entries:
                action = QAction(tr(label), self)
                action.triggered.connect(lambda _=False, d=dialog: self._open_step_dialog(d))
                menu.addAction(action)

        self._build_view_menu(menubar)

        docs_menu = menubar.addMenu(tr("menu.docs"))
        codebook_action = QAction(tr("menu.docs.codebook"), self)
        codebook_action.triggered.connect(self._open_codebook)
        docs_menu.addAction(codebook_action)

        validation_action = QAction(tr("menu.docs.validation"), self)
        validation_action.triggered.connect(self._open_validation)
        docs_menu.addAction(validation_action)
        self._need_data += [codebook_action, validation_action]

        guide_action = QAction(tr("menu.docs.guide"), self)
        guide_action.triggered.connect(self._open_guide)
        docs_menu.addAction(guide_action)

        help_menu = menubar.addMenu(tr("menu.help"))
        about_action = QAction(tr("menu.help.about"), self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _build_status_bar(self) -> None:
        bar = self.statusBar()
        for name in ("_strip", "_memory"):  # from before the language was changed
            old = getattr(self, name, None)
            if old is not None:
                bar.removeWidget(old)
                old.deleteLater()
        self._memory = MemoryNote(self.session.loaded_models)
        self._memory.free_requested.connect(self._free_memory)
        bar.addPermanentWidget(self._memory)
        self._strip = WorkStrip()
        self._strip.cancelled.connect(self._cancel_work)
        bar.addPermanentWidget(self._strip)
        bar.showMessage(tr("status.ready"))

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
        panels_menu.addSeparator()
        reset_action = QAction(tr("view.reset_layout"), self)
        reset_action.triggered.connect(self._reset_layout)
        panels_menu.addAction(reset_action)

    def _apply_appearance(self) -> None:
        app = QApplication.instance()
        theme.apply_theme(app, self.session.settings.ui.theme, self.session.settings.ui.font_size)
        # The brand wordmark colour depends on the theme, so rebuild the corner widget.
        self.menuBar().setCornerWidget(theme.make_brand_widget(), Qt.Corner.TopRightCorner)
        # These colour single cells and lines themselves, which a style sheet does not reach.
        if self.session.profile is not None:
            self._profile_panel.show_profile(self.session.profile)
        self._history_panel.update_history(self.session.history)
        self._assistant_panel.restyle()
        self._header.updateGeometry()
        save_settings(self.session.settings)

    def _set_theme(self, name: str) -> None:
        self.session.settings.ui.theme = name
        self._apply_appearance()

    def _set_font_size(self, size: str) -> None:
        self.session.settings.ui.font_size = size
        self._apply_appearance()

    def _open_guide(self) -> None:
        GuideDialog(self).exec()

    # -- background work ------------------------------------------------------------------

    def _run(
        self,
        task: Callable[[], Any],
        done: Callable[[Any], None],
        *,
        message: str,
        failed: Callable[[str], None] | None = None,
        cancelled: Callable[[], None] | None = None,
        can_cancel: bool = True,
    ) -> bool:
        """Run ``task`` off-thread, then ``done(result)`` or ``failed(message)`` in the window.

        Only one task runs at a time, because each one builds on the dataset the previous one left.
        Returns False, without doing anything, when another task is still running.

        When the user cancels, ``cancelled`` is called at once. The task itself ends at its next
        checkpoint, or runs to its end unseen; either way its result is dropped.
        """
        if self._busy:
            self.statusBar().showMessage(tr("status.busy"), 4000)
            return False
        work = Task()

        def finish(result: Any) -> None:
            if not work.cancelled:
                self._end_work()
                done(result)

        def fail(error: str) -> None:
            if not work.cancelled:
                self._end_work()
                (failed or self._show_error)(error)

        self._task, self._when_cancelled = work, cancelled
        self.statusBar().showMessage(message)
        self._strip.begin(work, can_cancel=can_cancel)
        worker = CallableWorker(task, task=work)
        worker.signals.finished.connect(finish)
        worker.signals.failed.connect(fail)
        run_worker(worker, self._pool)
        return True

    @property
    def _busy(self) -> bool:
        return self._task is not None

    def _end_work(self) -> None:
        self._task = None
        self._strip.end()
        self._memory.look()
        self.statusBar().showMessage(tr("status.ready"))

    def _cancel_work(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        self._end_work()
        self.statusBar().showMessage(tr("status.cancelled"))
        if self._when_cancelled is not None:
            self._when_cancelled()

    def _free_memory(self) -> None:
        if self._busy or self._assistant_panel.waiting:
            self.statusBar().showMessage(tr("status.busy"), 4000)
            return
        self.session.free_memory()
        self._memory.look()
        self.statusBar().showMessage(tr("memory.freed"))

    def _show_error(self, message: str) -> None:
        QMessageBox.warning(self, tr("app.title"), message)

    # -- unsaved work ---------------------------------------------------------------------

    def _ask_about_unsaved(self) -> QMessageBox.StandardButton:
        buttons = QMessageBox.StandardButton
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("app.title"))
        box.setText(tr("unsaved.title"))
        box.setInformativeText(tr("unsaved.text"))
        box.setStandardButtons(buttons.Save | buttons.SaveAll | buttons.Discard | buttons.Cancel)
        box.button(buttons.Save).setText(tr("menu.file.save_work"))
        box.button(buttons.SaveAll).setText(tr("menu.file.save"))
        box.button(buttons.Discard).setText(tr("unsaved.discard"))
        box.button(buttons.Cancel).setText(tr("unsaved.cancel"))
        box.setDefaultButton(buttons.Save)
        return buttons(box.exec())

    def _when_safe(self, proceed: Callable[[], None]) -> None:
        """Call ``proceed`` once the unsaved steps are saved or knowingly given up."""
        if not self.session.has_unsaved_steps():
            proceed()
            return
        answer = self._ask_about_unsaved()
        if answer == QMessageBox.StandardButton.Discard:
            proceed()
        else:
            self._save_as_answered(answer, proceed)

    def _save_as_answered(
        self, answer: QMessageBox.StandardButton, then: Callable[[], None]
    ) -> None:
        if answer == QMessageBox.StandardButton.Save:
            self._save_work(then)
        elif answer == QMessageBox.StandardButton.SaveAll:
            self._save_file(then)

    # -- file IO --------------------------------------------------------------------------

    def _open_file(self) -> None:
        if self._busy:
            self.statusBar().showMessage(tr("status.busy"), 4000)
            return
        self._when_safe(self._choose_file)

    def _choose_file(self) -> None:
        start_dir = self.session.settings.last_directory or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, tr("menu.file.open"), start_dir, read_filter_string(EXTENSION)
        )
        if not path:
            return
        self._open_path(path)

    def _open_path(self, path: str) -> None:
        """Open a file whose unsaved predecessor has been taken care of."""
        if Path(path).suffix.lower() == EXTENSION:
            self._load_work(path)
            return
        if not needs_import_dialog(Path(path)):
            self._load_file(path)
            return
        try:
            dialog = ImportDialog(Path(path), self)
        except Exception as exc:  # noqa: BLE001 - e.g. a damaged workbook
            self._show_error(tr("error.open_failed", error=explain(exc)))
            return
        if dialog.exec() == ImportDialog.DialogCode.Accepted:
            self._load_file(path, **dialog.options())

    def _load_file(self, path: str, **options: object) -> None:
        self._run(
            lambda: self.session.load(path, **options),
            lambda loaded: self._on_loaded(path, loaded),
            message=tr("status.loading", name=Path(path).name),
            failed=lambda error: self._show_error(tr("error.open_failed", error=error)),
        )

    def _load_work(self, path: str, source: str | None = None) -> None:
        """Go on with work saved earlier: read its data and carry out its steps."""
        try:
            data = Path(source) if source else read_project(Path(path)).locate(Path(path))
        except (OSError, ValueError) as exc:
            self._show_error(tr("error.open_failed", error=explain(exc)))
            return
        if not data.exists():
            box = QMessageBox(QMessageBox.Icon.Question, tr("app.title"),
                              tr("project.source_missing", path=data), parent=self)
            box.setStandardButtons(QMessageBox.StandardButton.Open | QMessageBox.StandardButton.Cancel)
            box.button(QMessageBox.StandardButton.Open).setText(tr("project.locate"))
            box.button(QMessageBox.StandardButton.Cancel).setText(tr("unsaved.cancel"))
            if QMessageBox.StandardButton(box.exec()) == QMessageBox.StandardButton.Open:
                found, _ = QFileDialog.getOpenFileName(
                    self, tr("project.locate"), str(Path(path).parent), read_filter_string())
                if found:
                    self._load_work(path, found)
            return
        self._run(
            lambda: self.session.load_project(path, source),
            lambda loaded: self._on_loaded(path, loaded),
            message=tr("status.loading", name=Path(path).name),
            failed=lambda error: self._show_error(tr("error.open_failed", error=error)),
        )

    def _on_loaded(self, path: str, loaded: Loaded) -> None:
        self.session.adopt(loaded)
        if Path(path) != SAMPLE_SURVEY:
            self._remember_directory(path)
            self._remember_file(path)
        # Proposals and answers about the previous file do not apply to this one.
        self._assistant_panel.reset()
        self._filter_input.clear()
        self._header.forget_widths()
        self._refresh_all()
        ov = loaded.profile.overview
        self.statusBar().showMessage(
            tr("status.loaded", rows=grouped(ov.n_rows), cols=grouped(ov.n_columns))
        )
        notes = [tr("project.source_changed")] if loaded.source_changed else []
        if loaded.problem:
            notes.append(tr("project.steps_left", problem=loaded.problem))
        if notes:
            QMessageBox.information(self, tr("app.title"), "\n\n".join(notes))

    # Three more ways to a file than the file dialog.

    def _open_sample(self) -> None:
        self._when_safe(lambda: self._load_file(str(SAMPLE_SURVEY)))

    def _open_recent(self, path: str) -> None:
        if not Path(path).exists():
            self._forget_file(path)
            self._show_error(tr("start.gone", path=path))
            return
        self._when_safe(lambda: self._open_path(path))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802 - Qt override
        if self._dropped_file(event):
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802 - Qt override
        path = self._dropped_file(event)
        if not path:
            return
        event.acceptProposedAction()
        # Not now: the program the file comes from waits until this has returned.
        QTimer.singleShot(0, self, lambda: self._when_safe(lambda: self._open_path(path)))

    @staticmethod
    def _dropped_file(event: QDropEvent) -> str:
        """The first file that can be opened, or nothing."""
        known = [EXTENSION, *supported_read_extensions()]
        paths = (url.toLocalFile() for url in event.mimeData().urls())
        return next((path for path in paths if Path(path).suffix.lower() in known), "")

    def _remember_file(self, path: str) -> None:
        others = [known for known in self.session.settings.recent_files if known != path]
        self.session.settings.recent_files = [path, *others][:_RECENT_FILES]
        save_settings(self.session.settings)
        self._show_recent()

    def _forget_file(self, path: str) -> None:
        files = self.session.settings.recent_files
        self.session.settings.recent_files = [known for known in files if known != path]
        save_settings(self.session.settings)
        self._show_recent()

    def _show_recent(self) -> None:
        files = self.session.settings.recent_files
        self._start_page.set_recent(files)
        self._recent_menu.clear()
        self._recent_menu.menuAction().setEnabled(bool(files))
        for path in files:
            action = self._recent_menu.addAction(Path(path).name.replace("&", "&&"))
            action.setToolTip(path)
            action.triggered.connect(lambda _=False, p=path: self._open_recent(p))
        self._recent_menu.setToolTipsVisible(True)

    def _remember_directory(self, path: str) -> None:
        self.session.settings.last_directory = str(Path(path).parent)
        save_settings(self.session.settings)

    def _save_work(self, then: Callable[[], None] | None = None) -> None:
        """Save the steps and where the data is; ``then`` runs only if that worked."""
        dataset = self.session.dataset
        if dataset is None or self._busy:
            self.statusBar().showMessage(tr("status.busy" if self._busy else "assistant.no_dataset"))
            return
        path = self.session.project_path
        if path is None:
            source = dataset.source_path
            # Next to the data, so that the two stay together.
            folder = source.parent if source is not None and source != SAMPLE_SURVEY else (
                Path(self.session.settings.last_directory or Path.home()))
            chosen, _ = QFileDialog.getSaveFileName(
                self, tr("menu.file.save_work"), str(folder / f"{dataset.name}{EXTENSION}"),
                f"{tr('project.kind')} (*{EXTENSION})",
            )
            if not chosen:
                return
            path = Path(chosen)
            if path.suffix.lower() != EXTENSION:
                path = path.with_name(path.name + EXTENSION)
                if path.exists() and not self._may_overwrite(path):
                    return
        try:
            self.session.save_project(path)
        except (OSError, RuntimeError) as exc:
            self._show_error(tr("error.save_failed", error=explain(exc)))
            return
        self._remember_directory(str(path))
        self._remember_file(str(path))
        self._update_title()
        self.statusBar().showMessage(tr("status.saved", path=path))
        if then is not None:
            then()

    def _save_file(self, then: Callable[[], None] | None = None) -> None:
        """Ask for a file name and save; ``then`` runs only if the data was really saved."""
        dataset = self.session.dataset
        if dataset is None:
            return
        source_ext = dataset.source_path.suffix.lower() if dataset.source_path else ""
        ext = source_ext if source_ext in supported_write_extensions() else ".csv"
        suggestion = Path(self.session.settings.last_directory) / (
            f"{dataset.name}_{tr('file.cleaned')}{ext}"
        )
        chosen, chosen_filter = QFileDialog.getSaveFileName(
            self, tr("menu.file.save"), str(suggestion), ";;".join(write_filters()),
            write_filter_for(ext),
        )
        if not chosen:
            return
        path = with_known_extension(chosen, chosen_filter)
        # The file dialog asked about the name as typed; this is a different one.
        if str(path) != str(Path(chosen)) and path.exists() and not self._may_overwrite(path):
            return

        def saved(notes: list[str]) -> None:
            if self.session.project_path is None:  # the work file does not have the steps yet
                self.session.mark_saved()
            self._remember_directory(str(path))
            self._update_title()
            if notes:
                QMessageBox.information(self, tr("app.title"), "\n\n".join(notes))
            self.statusBar().showMessage(tr("status.saved", path=path))
            if then is not None:
                then()

        self._run(
            lambda: self.session.save_path(path),
            saved,
            message=tr("status.saving", name=path.name),
            failed=lambda error: self._show_error(tr("error.save_failed", error=error)),
            can_cancel=False,  # half a file would be worse than waiting
        )

    def _may_overwrite(self, path: Path) -> bool:
        answer = QMessageBox.question(self, tr("app.title"), tr("file.overwrite", name=path.name))
        return answer == QMessageBox.StandardButton.Yes

    # -- transformations ------------------------------------------------------------------

    def _apply_filter(self) -> None:
        text = self._filter_input.text().strip()
        if not text or self.session.dataset is None:
            return
        try:
            condition = readable_condition(text, self.session.dataset.schema)
        except ValueError as exc:
            self._show_error(str(exc))
            self._filter_input.setFocus()
            return
        self._filter_input.setText(condition)  # with whatever had to be mended
        self._apply_command(FilterRows(condition))

    def _choose_filter(self, column: str = "") -> None:
        """Put a condition together from lists; it is shown in the box, too, to learn from."""
        if self.session.dataset is None:
            return
        dialog = FilterDialog(self.session.dataset, self, column)
        if dialog.exec() == FilterDialog.DialogCode.Accepted:
            self._filter_input.setText(dialog.condition())
            self._apply_filter()

    def _apply_command(self, command: Command) -> None:
        self._apply_steps([command])

    def _apply_steps(self, commands: list[Command], *, review: bool = False) -> None:
        """Apply steps chosen in the window; several are applied together or not at all.

        ``review`` shows what will change whatever the settings say.
        """

        def report(applied: bool, message: str) -> None:
            if not applied and message:
                self._show_error(message)

        self._try_steps(commands, report, review=review)

    def _apply_proposals(self, commands: list[Command]) -> None:
        """Apply steps the assistant proposed, all or none, and tell the panel how it went."""
        self._try_steps(commands, lambda applied, message: self._assistant_panel.report(
            commands, applied, message
        ))

    def _try_steps(
        self, commands: list[Command], report: Callable[[bool, str], None], *, review: bool = False
    ) -> None:
        """Carry out ``commands``; they join the history only if they work on the whole dataset.

        ``report`` gets (True, "") when they were applied, (False, reason) when they could not be,
        and (False, "") when the user decided against them after seeing what would change.
        """
        if self.session.dataset is None:
            report(False, tr("assistant.no_dataset"))
            return
        download = sum(command.download_bytes(self.session.dataset) for command in commands)
        if not allow_download(download, self):
            report(False, "")
            return

        def done(steps: list[Prepared]) -> None:
            if not self._confirm(steps, review):
                report(False, "")
                return
            for step in steps:
                self.session.commit(step)
            self._refresh_all()
            what = steps[0].command.describe() if len(steps) == 1 else tr(
                "change.applied_steps", n=len(steps)
            )
            effect = " · ".join(effects(steps[-1].change, done=True)) if len(steps) == 1 else ""
            self.statusBar().showMessage(f"{what} · {effect}" if effect else what)
            report(True, "")

        started = self._run(
            lambda: self.session.prepare_all(commands),
            done,
            message=tr("status.applying", step=commands[0].describe()) if len(commands) == 1
            else tr("status.applying_steps", n=len(commands)),
            failed=lambda error: report(False, error),
            cancelled=lambda: report(False, ""),
        )
        if not started:
            report(False, tr("status.busy"))

    def _confirm(self, steps: list[Prepared], review: bool) -> bool:
        """Show what the steps change, unless the settings say not to."""
        ui = self.session.settings.ui
        loses_data = any(step.change.loses_data for step in steps)
        if not review and (
            ui.confirm_steps == "never" or (ui.confirm_steps == "loss" and not loses_data)
        ):
            return True
        offer = not review and ui.confirm_steps == "always"
        dialog = ChangeDialog(steps, offer_fewer=offer, parent=self)
        accepted = dialog.exec() == ChangeDialog.DialogCode.Accepted
        if accepted and dialog.ask_less:
            ui.confirm_steps = "loss"
            save_settings(self.session.settings)
        return accepted

    def _open_step_dialog(self, make: type[StepDialog]) -> None:
        if self.session.dataset is None:
            QMessageBox.information(self, tr("app.title"), tr("assistant.no_dataset"))
            return
        dialog = make(self.session.dataset, self)
        if dialog.exec() == StepDialog.DialogCode.Accepted:
            self._apply_steps(dialog.commands())

    def _load_pipeline(self) -> None:
        if self.session.dataset is None:
            QMessageBox.information(self, tr("app.title"), tr("assistant.no_dataset"))
            return
        path, _ = QFileDialog.getOpenFileName(
            self, tr("menu.file.load_pipeline"), self.session.settings.last_directory,
            "YAML (*.yaml *.yml)",
        )
        if not path:
            return
        try:
            commands = from_yaml_pipeline(Path(path).read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            self._show_error(tr("error.not_a_pipeline"))
            return
        except (OSError, ValueError) as exc:
            self._show_error(explain(exc))
            return
        self._apply_steps(commands, review=True)  # nobody has seen these steps yet

    def _show_column_menu(self, section: int, position: QPoint) -> None:
        if self.session.dataset is None or self._busy:
            return
        menu = build_column_menu(
            self.session, self._table_model.column_name(section), self._apply_command,
            self._choose_filter, self,
        )
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        menu.popup(position)

    def _find_column(self) -> None:
        self._tabs.setCurrentIndex(0)
        self._finder.start()

    def _show_column(self, name: str) -> None:
        """Bring a column into view and mark it, without moving up or down."""
        section = self._table_model.section_of(name)
        if section < 0:
            return
        self._tabs.setCurrentIndex(0)
        row = max(0, self._table_view.rowAt(0))
        if self._table_model.rowCount():
            self._table_view.scrollTo(
                self._table_model.index(row, section), QTableView.ScrollHint.PositionAtCenter)
            self._table_view.scrollTo(
                self._table_model.index(row, section), QTableView.ScrollHint.PositionAtTop)
        self._table_view.selectColumn(section)

    def _on_undo(self) -> None:
        if not self._busy and self.session.can_undo():
            self.session.undo()
            self._refresh_after_moving()

    def _on_redo(self) -> None:
        if not self._busy and self.session.can_redo():
            self.session.redo()
            self._refresh_after_moving()

    # -- earlier steps --------------------------------------------------------------------

    def _go_to_step(self, step: int) -> None:
        if not self._busy and self.session.history is not None:
            self.session.history.go_to(step)
            self._refresh_after_moving()

    def _change_step(self, index: int) -> None:
        history = self.session.history
        if self._busy or history is None:
            return
        entries = history.entries()
        base = entries[index - 1].result if index else history.initial
        dialog = EditStepDialog(base, entries[index].command, self)
        if dialog.exec() == EditStepDialog.DialogCode.Accepted:
            self._revise(index, dialog.command())

    def _remove_step(self, index: int) -> None:
        self._revise(index, None)

    def _revise(self, index: int, command: Command | None) -> None:
        """Change a step (or take it out) and carry out the later ones again, all or none."""
        history = self.session.history
        if history is None:
            return
        old = history.entries()[index].command
        if command is not None and not allow_download(
            command.download_bytes(history.current), self
        ):
            return

        def done(steps: list[Prepared]) -> None:
            if steps:
                key = "revise.removed" if command is None else "revise.changed"
                intro = tr(key, step=old.describe(), n=len(steps) - (command is not None))
                dialog = ChangeDialog(steps, intro=intro, parent=self)
                if dialog.exec() != ChangeDialog.DialogCode.Accepted:
                    return
            self.session.commit_revision(index, steps)
            self._refresh_after_moving()
            self.statusBar().showMessage(tr(
                "revise.done_removed" if command is None else "revise.done_changed", n=index + 1))

        self._run(
            lambda: self.session.prepare_revision(index, command), done,
            message=tr("status.applying", step=(command or old).describe()),
        )

    def _refresh_after_moving(self) -> None:
        if self.session.profile is not None:
            self._refresh_all()
            return
        self._run(
            self.session.recompute_profile,
            lambda _: self._refresh_all(),
            message=tr("status.working"),
        )

    # -- refresh --------------------------------------------------------------------------

    def _refresh_all(self) -> None:
        """Show the current dataset in the table and in every panel."""
        self._refresh_table()
        if self.session.profile is not None:
            self._profile_panel.show_profile(self.session.profile)
        self._history_panel.update_history(self.session.history)
        self._quality_panel.refresh_columns()
        self._viz_panel.refresh_columns()
        self._assistant_panel.refresh_examples()
        self._show_what_is_possible()
        self._update_title()

    def _show_what_is_possible(self) -> None:
        """Before there is data, show the ways to get to some and nothing that cannot work yet."""
        is_open = self.session.dataset is not None
        self._pages.setCurrentWidget(self._tabs if is_open else self._start_page)
        self._quality_panel.setEnabled(is_open)
        for action in self._need_data:
            action.setEnabled(is_open)

    def _refresh_table(self) -> None:
        dataset, profile = self.session.dataset, self.session.profile
        if dataset is None:
            return
        rows = profile.overview.n_rows if profile is not None else dataset.row_count()
        # Stay where the user was looking; most steps change one column.
        bars = (self._table_view.horizontalScrollBar(), self._table_view.verticalScrollBar())
        positions = [bar.value() for bar in bars]
        self._table_model.set_dataset(dataset, rows, self.session.settings.ui.table_page_size)
        self._header.fit(self._table_model.longest_values())
        self._finder.set_columns(dataset.columns, dataset.variable_labels)
        self._filter_input.set_columns(dataset.columns)
        for bar, position in zip(bars, positions):
            bar.setValue(position)
        self._size_label.setText(
            tr("table.size", rows=grouped(rows), cols=grouped(len(dataset.columns)))
        )

    def _update_title(self) -> None:
        name = f"{theme.APP_NAME} · {tr('app.subtitle')}"
        dataset = self.session.dataset
        project = self.session.project_path
        open_file = project.stem if project is not None else dataset.name if dataset else ""
        # Qt shows "[*]" as an asterisk while the window is marked as modified.
        self.setWindowTitle(f"{open_file}[*] · {name}" if open_file else name)
        self.setWindowModified(dataset is not None and self.session.has_unsaved_steps())

    # -- exports --------------------------------------------------------------------------

    def _commands(self) -> list[Command]:
        return self.session.history.applied_commands() if self.session.history else []

    def _export_script(self, flavour: str) -> None:
        make = to_polars_script if flavour == "polars" else to_pandas_script
        self._export(
            lambda: make(self._commands(), self.session.history.initial), "Python (*.py)", ".py"
        )

    def _export_yaml(self) -> None:
        self._export(lambda: to_yaml_pipeline(self._commands()), "YAML (*.yaml *.yml)", ".yaml")

    def _export(self, make: Callable[[], str], file_filter: str, ext: str) -> None:
        if not self._commands():
            QMessageBox.information(self, tr("app.title"), tr("history.empty"))
            return
        folder = self.session.settings.last_directory
        name, _ = QFileDialog.getSaveFileName(
            self, tr("menu.file.export_pipeline"), folder, file_filter
        )
        if not name:
            return
        path = Path(name) if Path(name).suffix else Path(name + ext)
        try:
            path.write_text(make(), encoding="utf-8")
        except OSError as exc:
            self._show_error(tr("error.save_failed", error=explain(exc)))
            return
        self.statusBar().showMessage(tr("status.saved", path=path))

    # -- misc -----------------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override
        if not self._closing and self.session.has_unsaved_steps():
            answer = self._ask_about_unsaved()
            if answer != QMessageBox.StandardButton.Discard:
                event.ignore()
                self._save_as_answered(answer, self._close_for_good)
                return
        ui = self.session.settings.ui
        ui.window_geometry = self.saveGeometry().toBase64().data().decode()
        ui.window_state = self.saveState().toBase64().data().decode()
        save_settings(self.session.settings)
        # Let in-flight workers finish before the widgets are torn down; one that waits for a model
        # run by the program ends as soon as the model does.
        if self._task is not None:
            self._task.cancel()
        self.session.close()
        self._pool.waitForDone(3000)
        super().closeEvent(event)

    def _close_for_good(self) -> None:
        self._closing = True
        # Not now: a window that is just being asked to close ignores a second request.
        QTimer.singleShot(0, self, self.close)

    def _open_settings(self) -> None:
        settings = self.session.settings
        dialog = SettingsDialog(settings, self)
        if dialog.exec() != SettingsDialog.DialogCode.Accepted:
            return
        language = settings.ui.language
        dialog.apply_to(settings)
        save_settings(settings)
        self.session.reload_assistant()
        if settings.ui.language != language:
            set_language(settings.ui.language)
            self._rebuild()

    def _open_codebook(self) -> None:
        if self.session.dataset is None:
            QMessageBox.information(self, tr("app.title"), tr("assistant.no_dataset"))
            return
        CodebookDialog(self.session, self).exec()
        self._update_title()  # descriptions are part of the work

    def _open_validation(self) -> None:
        if self.session.dataset is None:
            QMessageBox.information(self, tr("app.title"), tr("assistant.no_dataset"))
            return
        ValidationDialog(self.session, self).exec()
        self._update_title()  # so are the chosen rules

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
            f"<p style='color:{pal.text};'>{tr('about.tagline')}</p>"
            f"<p style='color:{pal.muted};'>{tr('about.privacy')}</p>"
            f"<p style='color:{pal.muted};font-size:11px;letter-spacing:1px;'>"
            f"{theme.CITIES}</p>"
        )
        box.exec()
