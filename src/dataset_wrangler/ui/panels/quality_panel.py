"""Quality / Tools panel: interactive outlier detection and category-variant clustering.

Both tools follow the same detect → preview → approve pattern as the AI assistant: the panel
*shows* what it found, and only emits a :class:`Command` (via ``command_approved``) when the user
clicks Apply. Detection runs off-thread so large columns don't freeze the UI.
"""

from __future__ import annotations

from typing import Any

import polars as pl
from PySide6.QtCore import QEvent, QObject, QSize, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.i18n import grouped, term, tr
from dataset_wrangler.core.impute import available_backends
from dataset_wrangler.core.quality import (
    OutlierResult,
    ValueCluster,
    detect_outliers,
    guess_temporal_encoding,
)
from dataset_wrangler.core.quality.clustering import cluster_column
from dataset_wrangler.core.quality.text_clustering import (
    cluster_texts,
    download_bytes,
    is_available as text_clustering_available,
    label_clusters,
    samples_by_cluster,
)
from dataset_wrangler.core.transform.commands import (
    CleanText,
    NumericToDatetime,
    TextClusterCommand,
)
from dataset_wrangler.core.transform.impute_commands import AIImpute
from dataset_wrangler.core.transform.quality_commands import HandleOutliers, RemapValues
from dataset_wrangler.core.transform.reshape_commands import (
    Bin,
    LabelEncode,
    Normalize,
    OneHotEncode,
    Rank,
    Standardize,
)
from dataset_wrangler.ui.dialogs.download_question import allow_download
from dataset_wrangler.ui.session import Session
from dataset_wrangler.ui.widgets import (
    CollapsibleSection,
    NameField,
    code_combo,
    free_name,
    keep_narrow,
    repopulate,
)
from dataset_wrangler.ui.workers import CallableWorker, run_worker

# Text-cleaning operations offered as checkboxes (order preserved on apply).
_TEXT_OPS = [
    "strip", "squeeze_ws", "lower", "upper", "title", "normalize_unicode",
    "remove_accents", "remove_punctuation", "remove_emoji", "remove_html",
    "remove_urls", "remove_emails",
]
_DATE_SOURCES = ["unix_s", "unix_ms", "unix_us", "excel_serial"]


class _ToolScroll(QScrollArea):
    """Scrolls vertically only: always asks for enough width to show every tool completely."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        # Worked out on demand, because the theme and font size change how wide the tools are.
        content = self.widget().minimumSizeHint().width() if self.widget() is not None else 0
        return QSize(content + self.verticalScrollBar().sizeHint().width() + 4, 120)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt override
        if watched is self.widget() and event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()  # a tool was folded, or its texts became wider
        return super().eventFilter(watched, event)


class QualityPanel(QWidget):
    command_approved = Signal(object)  # emits a Command for the main window to apply

    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = session
        self._pool = QThreadPool.globalInstance()
        self._clusters: list[ValueCluster] = []
        # What the listed clusters were found in. Applying them must use this, not whatever the
        # column selector happens to show by then.
        self._clusters_column = ""
        # Identify the latest scan of each kind, so a late result cannot replace a newer one.
        self._cluster_scan = 0
        self._outlier_scan = 0

        # Every module is a collapsible section inside a scroll area: the dock holds a dozen tools,
        # so the user folds away what they are not using and can always scroll to the rest.
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(8, 8, 8, 8)
        for section in (
            self._build_outlier_box(),
            self._build_cluster_box(),
            self._build_text_box(),
            self._build_datetime_box(),
            self._build_encode_box(),
            self._build_impute_box(),
            self._build_textcluster_box(),
        ):
            content_layout.addWidget(section)
        content_layout.addStretch(1)

        scroll = _ToolScroll()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(content)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(scroll)

    # -- outlier UI -----------------------------------------------------------------------

    def _build_outlier_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.outliers"), expanded=True)
        v = box.content_layout

        row = QHBoxLayout()
        self._out_column = keep_narrow(QComboBox())
        self._out_method = keep_narrow(code_combo(["iqr", "zscore", "isolation_forest"]))
        row.addWidget(QLabel(tr("profile.column")))
        row.addWidget(self._out_column, 1)
        row.addWidget(self._out_method)
        v.addLayout(row)

        self._out_result = QLabel("—")
        self._out_result.setWordWrap(True)
        v.addWidget(self._out_result)

        actions = QHBoxLayout()
        detect_btn = QPushButton(tr("quality.detect"))
        detect_btn.clicked.connect(self._detect_outliers)
        self._out_action = code_combo(["flag", "remove", "null", "clip"])
        apply_btn = QPushButton(tr("assistant.apply"))
        apply_btn.clicked.connect(self._apply_outliers)
        actions.addWidget(detect_btn)
        actions.addStretch(1)
        actions.addWidget(self._out_action)
        actions.addWidget(apply_btn)
        v.addLayout(actions)
        return box

    def _detect_outliers(self) -> None:
        column = self._out_column.currentText()
        method = self._out_method.currentData()
        dataset = self._session.dataset
        if not column or dataset is None:
            return
        self._out_result.setText(tr("assistant.thinking"))
        self._outlier_scan += 1
        scan = self._outlier_scan

        def show(result: OutlierResult) -> None:
            if scan == self._outlier_scan:
                self._show_outlier_result(result)

        def fail(error: str) -> None:
            if scan == self._outlier_scan:
                self._out_result.setText(error)

        worker = CallableWorker(lambda: detect_outliers(dataset, column, method=method))
        worker.signals.finished.connect(show)
        worker.signals.failed.connect(fail)
        run_worker(worker, self._pool)

    def _show_outlier_result(self, result: OutlierResult) -> None:
        text = result.summary()
        if result.sample_values:
            examples = ", ".join(str(v) for v in result.sample_values[:8])
            text += f"<br><i>{tr('outliers.examples')}</i> {examples}"
        if result.sampled:
            text += f"<br><small>{tr('outliers.sampled')}</small>"
        self._out_result.setText(text)

    def _apply_outliers(self) -> None:
        column = self._out_column.currentText()
        if not column:
            return
        command = HandleOutliers(
            column, self._out_method.currentData(), self._out_action.currentData()
        )
        self.command_approved.emit(command)

    # -- clustering UI --------------------------------------------------------------------

    def _build_cluster_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.variants"), expanded=True)
        v = box.content_layout

        row = QHBoxLayout()
        self._cluster_column = keep_narrow(QComboBox())
        self._cluster_threshold = QSpinBox()
        self._cluster_threshold.setRange(50, 100)
        self._cluster_threshold.setValue(90)
        self._cluster_threshold.setSuffix(" %")
        row.addWidget(QLabel(tr("profile.column")))
        row.addWidget(self._cluster_column, 1)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("quality.similarity")))
        row.addWidget(self._cluster_threshold)
        row.addStretch(1)
        v.addLayout(row)

        self._cluster_list = QTreeWidget()
        self._cluster_list.setHeaderHidden(True)
        self._cluster_list.setMinimumHeight(150)
        v.addWidget(self._cluster_list)
        hint = QLabel(tr("quality.variants_hint"))
        hint.setWordWrap(True)
        v.addWidget(hint)

        actions = QHBoxLayout()
        detect_btn = QPushButton(tr("quality.detect"))
        detect_btn.clicked.connect(self._detect_clusters)
        apply_btn = QPushButton(tr("quality.merge_selected"))
        apply_btn.clicked.connect(self._apply_clusters)
        actions.addWidget(detect_btn)
        actions.addStretch(1)
        actions.addWidget(apply_btn)
        v.addLayout(actions)
        return box

    def _detect_clusters(self) -> None:
        column = self._cluster_column.currentText()
        dataset = self._session.dataset
        if not column or dataset is None:
            return
        threshold = self._cluster_threshold.value()
        self._set_cluster_message(tr("assistant.thinking"))
        self._cluster_scan += 1
        scan = self._cluster_scan

        def show(clusters: list[ValueCluster]) -> None:
            if scan == self._cluster_scan:
                self._show_clusters(clusters, column)

        def fail(error: str) -> None:
            if scan == self._cluster_scan:
                self._set_cluster_message(error)

        worker = CallableWorker(lambda: cluster_column(dataset, column, threshold=threshold))
        worker.signals.finished.connect(show)
        worker.signals.failed.connect(fail)
        run_worker(worker, self._pool)

    def _show_clusters(self, clusters: list[ValueCluster], column: str) -> None:
        if not clusters:
            self._set_cluster_message(tr("quality.no_variants"))
            return
        self._cluster_list.clear()
        self._clusters = clusters
        self._clusters_column = column
        for cluster in clusters:
            # The parent is the spelling everything is merged into; double-click to change it.
            parent = QTreeWidgetItem([cluster.canonical])
            parent.setFlags(parent.flags() | Qt.ItemFlag.ItemIsEditable)
            parent.setToolTip(0, tr("quality.canonical_hint"))
            self._cluster_list.addTopLevelItem(parent)
            for value, count in cluster.members:
                uncertain = value in cluster.uncertain
                text = f"{value!r} ({grouped(count)})"
                if uncertain:
                    text += f"  — {tr('quality.variant_check')}"
                child = QTreeWidgetItem([text])
                child.setData(0, Qt.ItemDataRole.UserRole, value)
                child.setFlags(child.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                # Spellings that differ by more than case and spacing need a human decision.
                child.setCheckState(
                    0, Qt.CheckState.Unchecked if uncertain else Qt.CheckState.Checked
                )
                parent.addChild(child)
            parent.setExpanded(True)

    def _cluster_mapping(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for i in range(self._cluster_list.topLevelItemCount()):
            parent = self._cluster_list.topLevelItem(i)
            for j in range(parent.childCount()):
                child = parent.child(j)
                value = child.data(0, Qt.ItemDataRole.UserRole)
                if child.checkState(0) == Qt.CheckState.Checked and value != parent.text(0):
                    mapping[value] = parent.text(0)
        return mapping

    def _apply_clusters(self) -> None:
        mapping = self._cluster_mapping()
        if mapping and self._clusters_column:
            self.command_approved.emit(RemapValues(self._clusters_column, mapping))

    def _set_cluster_message(self, text: str) -> None:
        self._cluster_list.clear()
        self._clusters, self._clusters_column = [], ""
        item = QTreeWidgetItem([text])
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        self._cluster_list.addTopLevelItem(item)

    # -- text cleaning UI -----------------------------------------------------------------

    def _build_text_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.text"), expanded=False)
        v = box.content_layout
        self._text_column = keep_narrow(QComboBox())
        v.addWidget(self._text_column)

        # Checkboxes laid out in two columns to stay compact.
        grid = QHBoxLayout()
        col_a, col_b = QVBoxLayout(), QVBoxLayout()
        self._text_ops: dict[str, QCheckBox] = {}
        for i, op in enumerate(_TEXT_OPS):
            cb = QCheckBox(term(op))
            self._text_ops[op] = cb
            (col_a if i % 2 == 0 else col_b).addWidget(cb)
        grid.addLayout(col_a)
        grid.addLayout(col_b)
        v.addLayout(grid)
        self._text_turkish = QCheckBox(tr("quality.turkish_case"))
        self._text_turkish.setToolTip(tr("quality.turkish_case_hint"))
        v.addWidget(self._text_turkish)

        row = QHBoxLayout()
        row.addStretch(1)
        apply_btn = QPushButton(tr("assistant.apply"))
        apply_btn.clicked.connect(self._apply_text)
        row.addWidget(apply_btn)
        v.addLayout(row)
        return box

    def _apply_text(self) -> None:
        column = self._text_column.currentText()
        ops = [op for op in _TEXT_OPS if self._text_ops[op].isChecked()]
        if column and ops:
            # Unticked means "work it out from the letters in the column", not "use English rules".
            turkish = True if self._text_turkish.isChecked() else None
            self.command_approved.emit(CleanText(column, ops, turkish=turkish))

    # -- numeric → datetime UI ------------------------------------------------------------

    def _build_datetime_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.datetime"), expanded=False)
        v = box.content_layout

        row = QHBoxLayout()
        self._dt_column = keep_narrow(QComboBox())
        self._dt_column.currentIndexChanged.connect(self._suggest_datetime_source)
        self._dt_source = code_combo(_DATE_SOURCES)
        self._dt_as_date = QCheckBox(tr("quality.as_date"))
        row.addWidget(QLabel(tr("profile.column")))
        row.addWidget(self._dt_column, 1)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(self._dt_source)
        row.addWidget(self._dt_as_date)
        row.addStretch(1)
        v.addLayout(row)

        self._dt_hint = QLabel("")
        self._dt_hint.setWordWrap(True)
        v.addWidget(self._dt_hint)

        actions = QHBoxLayout()
        actions.addStretch(1)
        apply_btn = QPushButton(tr("assistant.apply"))
        apply_btn.clicked.connect(self._apply_datetime)
        actions.addWidget(apply_btn)
        v.addLayout(actions)
        return box

    def _suggest_datetime_source(self) -> None:
        column = self._dt_column.currentText()
        if not column or self._session.dataset is None:
            self._dt_hint.setText("")
            return
        guess = guess_temporal_encoding(self._session.dataset, column)
        if guess:
            self._dt_source.setCurrentIndex(self._dt_source.findData(guess))
            self._dt_hint.setText(tr("quality.dt_suggest", source=term(guess)))
        else:
            self._dt_hint.setText("")

    def _apply_datetime(self) -> None:
        column = self._dt_column.currentText()
        if column:
            self.command_approved.emit(
                NumericToDatetime(column, self._dt_source.currentData(),
                                  as_date=self._dt_as_date.isChecked())
            )

    # -- encode / reshape UI --------------------------------------------------------------

    def _build_encode_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.encode"), expanded=False)
        v = box.content_layout
        row = QHBoxLayout()
        self._enc_column = keep_narrow(QComboBox())
        self._enc_op = QComboBox()
        # label -> (what the name of the new column ends in, factory: column, new name -> Command)
        self._enc_ops: dict[str, tuple[str, Any]] = {
            tr("quality.enc_label"): (
                tr("quality.name_code"), lambda c, into: LabelEncode(c, into=into)),
            tr("quality.enc_onehot"): ("", lambda c, _: OneHotEncode(c)),  # one column per value
            tr("quality.enc_bin_width"): (
                tr("quality.name_bin"), lambda c, into: Bin(c, "width", 4, into=into)),
            tr("quality.enc_bin_quantile"): (
                tr("quality.name_bin"), lambda c, into: Bin(c, "quantile", 4, into=into)),
            tr("quality.enc_normalize"): ("_norm", lambda c, into: Normalize(c, into=into)),
            tr("quality.enc_standardize"): ("_z", lambda c, into: Standardize(c, into=into)),
            tr("quality.enc_rank"): (
                tr("quality.name_rank"), lambda c, into: Rank(c, into=into)),
        }
        self._enc_op.addItems(list(self._enc_ops))
        self._enc_into = NameField()
        self._enc_column.currentIndexChanged.connect(self._propose_names)
        self._enc_op.currentIndexChanged.connect(self._propose_names)
        row.addWidget(QLabel(tr("profile.column")))
        row.addWidget(self._enc_column, 1)
        v.addLayout(row)
        v.addWidget(keep_narrow(self._enc_op))
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("steps.new_name")))
        row.addWidget(self._enc_into, 1)
        apply_btn = QPushButton(tr("assistant.apply"))
        apply_btn.clicked.connect(self._apply_encode)
        row.addWidget(apply_btn)
        v.addLayout(row)
        self._enc_hint = QLabel(tr("quality.encode_hint"))
        self._enc_hint.setWordWrap(True)
        v.addWidget(self._enc_hint)
        return box

    def _propose_names(self) -> None:
        """Suggest names for new columns that fit the chosen column and are not taken."""
        taken = self._session.dataset.columns if self._session.dataset is not None else []
        ending, _ = self._enc_ops[self._enc_op.currentText()]
        self._enc_into.setEnabled(bool(ending))
        column = self._enc_column.currentText()
        self._enc_into.propose(free_name(column + ending, taken) if column and ending else "")
        column = self._tc_column.currentText()
        self._tc_into.propose(free_name(column + tr("quality.name_theme"), taken) if column else "")

    def _apply_encode(self) -> None:
        column = self._enc_column.currentText()
        if not column or self._session.dataset is None:
            return
        ending, make = self._enc_ops[self._enc_op.currentText()]
        problem = self._enc_into.problem(self._session.dataset.columns) if ending else ""
        self._enc_hint.setText(problem or tr("quality.encode_hint"))
        if not problem:
            self.command_approved.emit(make(column, self._enc_into.name()))

    # -- smart (model-based) imputation UI ------------------------------------------------

    def _build_impute_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.impute"), expanded=False)
        v = box.content_layout
        row = QHBoxLayout()
        self._imp_column = keep_narrow(QComboBox())
        self._imp_backend = QComboBox()
        # name stored as itemData; unavailable backends are shown but disabled.
        for b in available_backends():
            label = b["label"] if b["available"] else f"{b['label']} ({tr('quality.imp_unavailable')})"
            self._imp_backend.addItem(label, b["name"])
            if not b["available"]:
                idx = self._imp_backend.count() - 1
                self._imp_backend.model().item(idx).setEnabled(False)
        row.addWidget(QLabel(tr("quality.imp_target")))
        row.addWidget(self._imp_column, 1)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(keep_narrow(self._imp_backend), 1)
        apply_btn = QPushButton(tr("assistant.apply"))
        apply_btn.clicked.connect(self._apply_impute)
        row.addWidget(apply_btn)
        v.addLayout(row)
        hint = QLabel(tr("quality.impute_hint"))
        hint.setWordWrap(True)
        v.addWidget(hint)
        return box

    def _apply_impute(self) -> None:
        column = self._imp_column.currentText()
        backend = self._imp_backend.currentData()
        if column and backend:
            self.command_approved.emit(AIImpute(column, backend))

    # -- free-text theme clustering UI ----------------------------------------------------

    def _build_textcluster_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.textcluster"), expanded=False)
        v = box.content_layout
        row = QHBoxLayout()
        self._tc_column = keep_narrow(QComboBox())
        self._tc_min = QSpinBox()
        self._tc_min.setRange(2, 200)
        self._tc_min.setValue(10)
        self._tc_label = QCheckBox(tr("quality.tc_label"))
        row.addWidget(QLabel(tr("profile.column")))
        row.addWidget(self._tc_column, 1)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("quality.tc_min")))
        row.addWidget(self._tc_min)
        row.addWidget(self._tc_label)
        row.addStretch(1)
        v.addLayout(row)
        self._tc_into = NameField()
        self._tc_column.currentIndexChanged.connect(self._propose_names)
        row = QHBoxLayout()
        row.addWidget(QLabel(tr("steps.new_name")))
        row.addWidget(self._tc_into, 1)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addStretch(1)
        self._tc_run = QPushButton(tr("quality.tc_run"))
        self._tc_run.clicked.connect(self._run_textcluster)
        row.addWidget(self._tc_run)
        v.addLayout(row)
        self._tc_hint = QLabel(tr("quality.tc_hint"))
        self._tc_hint.setWordWrap(True)
        v.addWidget(self._tc_hint)
        return box

    def _run_textcluster(self) -> None:
        column = self._tc_column.currentText()
        if not column or self._session.dataset is None:
            return
        problem = self._tc_into.problem(self._session.dataset.columns)
        self._tc_hint.setText(problem or tr("quality.tc_hint"))
        if problem:
            return
        mcs, into = self._tc_min.value(), self._tc_into.name()
        if not self._tc_label.isChecked():
            # Ids only — the command clusters on apply.
            self.command_approved.emit(TextClusterCommand(column, mcs, into=into))
            return
        if not allow_download(download_bytes(), self):
            return
        # AI-label path: cluster + label off-thread, then emit the command with the labels.
        self._tc_run.setEnabled(False)
        self._tc_hint.setText(tr("assistant.thinking"))
        session, language = self._session, self._session.settings.ui.language

        def task() -> tuple[dict[int, str], str]:
            problems: list[str] = []
            series = session.dataset.frame.select(column).collect().get_column(column)
            result = cluster_texts(series, min_cluster_size=mcs)
            samples = samples_by_cluster(series, result.cluster_ids)
            labels = label_clusters(
                samples, session.llm, language=language, on_error=problems.append)
            if labels:  # a theme without a label is still a theme, not "no theme"
                labels = {cid: labels.get(cid) or tr("quality.tc_theme", n=cid + 1)
                          for cid in sorted(samples)} | {-1: tr("quality.tc_none")}
            return labels, "".join(problems)

        worker = CallableWorker(task)
        worker.signals.finished.connect(
            lambda found: self._on_labels_ready(column, mcs, into, *found)
        )
        worker.signals.failed.connect(self._on_textcluster_failed)
        run_worker(worker, self._pool)

    def _on_labels_ready(
        self, column: str, mcs: int, into: str, labels: dict[int, str], problem: str
    ) -> None:
        self._tc_run.setEnabled(True)
        self._tc_hint.setText(
            tr("quality.tc_unlabelled", error=problem) if problem else tr("quality.tc_hint"))
        self.command_approved.emit(TextClusterCommand(column, mcs, labels=labels or None, into=into))

    def _on_textcluster_failed(self, error: str) -> None:
        self._tc_run.setEnabled(True)
        self._tc_hint.setText(error)

    # -- external refresh -----------------------------------------------------------------

    def refresh_columns(self) -> None:
        """Repopulate the column selectors from the current dataset, keeping what was chosen."""
        dataset = self._session.dataset
        # Findings describe the data as it was; after a change they would be applied blindly.
        self._cluster_scan += 1
        self._outlier_scan += 1
        self._cluster_list.clear()
        self._clusters, self._clusters_column = [], ""
        self._out_result.setText("—")

        schema = dataset.schema if dataset is not None else {}
        numeric = [name for name, dt in schema.items() if dt.is_numeric()]
        textual = [
            name for name, dt in schema.items()
            if dt in (pl.String, pl.Utf8, pl.Categorical)
        ]
        # Impute target: prefer columns that actually have missing values (from the profile).
        profile = self._session.profile
        incomplete = [c.name for c in profile.columns if c.missing > 0] if profile else []
        for combo, names in (
            (self._out_column, numeric),
            (self._cluster_column, textual),
            (self._text_column, textual),
            (self._dt_column, numeric),
            (self._enc_column, list(schema)),
            (self._imp_column, incomplete or list(schema)),
            (self._tc_column, textual),
        ):
            repopulate(combo, names)
        self._suggest_datetime_source()
        # A name of the user's own that now exists has served its purpose.
        for field in (self._enc_into, self._tc_into):
            if field.name() in schema:
                field.forget()
        self._propose_names()
        # Free-text clustering needs the optional embedding libraries.
        if not text_clustering_available():
            self._tc_run.setEnabled(False)
            self._tc_hint.setText(tr("quality.tc_unavailable"))

