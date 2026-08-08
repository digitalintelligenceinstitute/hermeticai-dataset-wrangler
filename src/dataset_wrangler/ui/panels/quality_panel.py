"""Quality / Tools panel: interactive outlier detection and category-variant clustering.

Both tools follow the same detect → preview → approve pattern as the AI assistant: the panel
*shows* what it found, and only emits a :class:`Command` (via ``command_approved``) when the user
clicks Apply. Detection runs off-thread so large columns don't freeze the UI.
"""

from __future__ import annotations

from typing import Any

import polars as pl
from PySide6.QtCore import QThreadPool, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from dataset_wrangler.core.i18n import tr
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
from dataset_wrangler.ui.session import Session
from dataset_wrangler.ui.widgets import CollapsibleSection
from dataset_wrangler.ui.workers import CallableWorker, run_worker

# Text-cleaning operations offered as checkboxes (order preserved on apply).
_TEXT_OPS = [
    "strip", "squeeze_ws", "lower", "upper", "title", "normalize_unicode",
    "remove_accents", "remove_punctuation", "remove_emoji", "remove_html",
    "remove_urls", "remove_emails",
]
_DATE_SOURCES = ["unix_s", "unix_ms", "unix_us", "excel_serial"]


class QualityPanel(QWidget):
    command_approved = Signal(object)  # emits a Command for the main window to apply

    def __init__(self, session: Session, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._session = session
        self._pool = QThreadPool.globalInstance()
        self._clusters: list[ValueCluster] = []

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

        scroll = QScrollArea()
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
        self._out_column = QComboBox()
        self._out_method = QComboBox()
        self._out_method.addItems(["iqr", "zscore", "isolation_forest"])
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
        self._out_action = QComboBox()
        self._out_action.addItems(["flag", "remove", "null", "clip"])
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
        method = self._out_method.currentText()
        if not column or self._session.dataset is None:
            return
        self._out_result.setText(tr("assistant.thinking"))

        def task() -> OutlierResult:
            return detect_outliers(self._session.dataset, column, method=method)

        worker = CallableWorker(task)
        worker.signals.finished.connect(self._show_outlier_result)
        worker.signals.failed.connect(lambda e: self._out_result.setText(e))
        run_worker(worker, self._pool)

    def _show_outlier_result(self, result: OutlierResult) -> None:
        text = result.summary()
        if result.sample_values:
            text += "<br><i>e.g.</i> " + ", ".join(str(v) for v in result.sample_values[:8])
        if result.sampled:
            text += "<br><small>(fit on a sample of the column)</small>"
        self._out_result.setText(text)

    def _apply_outliers(self) -> None:
        column = self._out_column.currentText()
        if not column:
            return
        command = HandleOutliers(
            column, self._out_method.currentText(), self._out_action.currentText()
        )
        self.command_approved.emit(command)

    # -- clustering UI --------------------------------------------------------------------

    def _build_cluster_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.variants"), expanded=True)
        v = box.content_layout

        row = QHBoxLayout()
        self._cluster_column = QComboBox()
        self._cluster_threshold = QDoubleSpinBox()
        self._cluster_threshold.setRange(50.0, 100.0)
        self._cluster_threshold.setValue(90.0)
        self._cluster_threshold.setSuffix(" %")
        row.addWidget(QLabel(tr("profile.column")))
        row.addWidget(self._cluster_column, 1)
        row.addWidget(QLabel(tr("quality.similarity")))
        row.addWidget(self._cluster_threshold)
        v.addLayout(row)

        self._cluster_list = QListWidget()
        self._cluster_list.setToolTip(tr("quality.variants_hint"))
        v.addWidget(self._cluster_list)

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
        if not column or self._session.dataset is None:
            return
        threshold = self._cluster_threshold.value()
        self._cluster_list.clear()
        self._cluster_list.addItem(tr("assistant.thinking"))

        def task() -> list[ValueCluster]:
            return cluster_column(self._session.dataset, column, threshold=threshold)

        worker = CallableWorker(task)
        worker.signals.finished.connect(self._show_clusters)
        worker.signals.failed.connect(lambda e: self._set_cluster_message(e))
        run_worker(worker, self._pool)

    def _show_clusters(self, clusters: list[ValueCluster]) -> None:
        self._clusters = clusters
        self._cluster_list.clear()
        if not clusters:
            self._set_cluster_message(tr("quality.no_variants"))
            return
        for cluster in clusters:
            item = QListWidgetItem(cluster.summary())
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, cluster)
            self._cluster_list.addItem(item)

    def _apply_clusters(self) -> None:
        column = self._cluster_column.currentText()
        mapping: dict[str, str] = {}
        for i in range(self._cluster_list.count()):
            item = self._cluster_list.item(i)
            cluster = item.data(Qt.ItemDataRole.UserRole)
            if cluster is not None and item.checkState() == Qt.CheckState.Checked:
                mapping.update(cluster.mapping())
        if mapping:
            self.command_approved.emit(RemapValues(column, mapping))

    def _set_cluster_message(self, text: str) -> None:
        self._cluster_list.clear()
        self._cluster_list.addItem(text)

    # -- text cleaning UI -----------------------------------------------------------------

    def _build_text_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.text"), expanded=False)
        v = box.content_layout
        self._text_column = QComboBox()
        v.addWidget(self._text_column)

        # Checkboxes laid out in two columns to stay compact.
        grid = QHBoxLayout()
        col_a, col_b = QVBoxLayout(), QVBoxLayout()
        self._text_ops: dict[str, QCheckBox] = {}
        for i, op in enumerate(_TEXT_OPS):
            cb = QCheckBox(op)
            self._text_ops[op] = cb
            (col_a if i % 2 == 0 else col_b).addWidget(cb)
        grid.addLayout(col_a)
        grid.addLayout(col_b)
        v.addLayout(grid)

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
            self.command_approved.emit(CleanText(column, ops))

    # -- numeric → datetime UI ------------------------------------------------------------

    def _build_datetime_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.datetime"), expanded=False)
        v = box.content_layout

        row = QHBoxLayout()
        self._dt_column = QComboBox()
        self._dt_column.currentIndexChanged.connect(self._suggest_datetime_source)
        self._dt_source = QComboBox()
        self._dt_source.addItems(_DATE_SOURCES)
        self._dt_as_date = QCheckBox(tr("quality.as_date"))
        row.addWidget(QLabel(tr("profile.column")))
        row.addWidget(self._dt_column, 1)
        row.addWidget(self._dt_source)
        row.addWidget(self._dt_as_date)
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
            self._dt_source.setCurrentText(guess)
            self._dt_hint.setText(tr("quality.dt_suggest", source=guess))
        else:
            self._dt_hint.setText("")

    def _apply_datetime(self) -> None:
        column = self._dt_column.currentText()
        if column:
            self.command_approved.emit(
                NumericToDatetime(column, self._dt_source.currentText(),
                                  as_date=self._dt_as_date.isChecked())
            )

    # -- encode / reshape UI --------------------------------------------------------------

    def _build_encode_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.encode"), expanded=False)
        v = box.content_layout
        row = QHBoxLayout()
        self._enc_column = QComboBox()
        self._enc_op = QComboBox()
        # (label, factory taking the column name -> Command)
        self._enc_ops: dict[str, Any] = {
            tr("quality.enc_label"): lambda c: LabelEncode(c, into=f"{c}_code"),
            tr("quality.enc_onehot"): lambda c: OneHotEncode(c),
            tr("quality.enc_bin_width"): lambda c: Bin(c, "width", 4, into=f"{c}_bin"),
            tr("quality.enc_bin_quantile"): lambda c: Bin(c, "quantile", 4, into=f"{c}_bin"),
            tr("quality.enc_normalize"): lambda c: Normalize(c, into=f"{c}_norm"),
            tr("quality.enc_standardize"): lambda c: Standardize(c, into=f"{c}_z"),
            tr("quality.enc_rank"): lambda c: Rank(c, into=f"{c}_rank"),
        }
        self._enc_op.addItems(list(self._enc_ops))
        row.addWidget(QLabel(tr("profile.column")))
        row.addWidget(self._enc_column, 1)
        row.addWidget(self._enc_op)
        apply_btn = QPushButton(tr("assistant.apply"))
        apply_btn.clicked.connect(self._apply_encode)
        row.addWidget(apply_btn)
        v.addLayout(row)
        hint = QLabel(tr("quality.encode_hint"))
        hint.setWordWrap(True)
        v.addWidget(hint)
        return box

    def _apply_encode(self) -> None:
        column = self._enc_column.currentText()
        factory = self._enc_ops.get(self._enc_op.currentText())
        if column and factory is not None:
            self.command_approved.emit(factory(column))

    # -- smart (model-based) imputation UI ------------------------------------------------

    def _build_impute_box(self) -> CollapsibleSection:
        box = CollapsibleSection(tr("quality.impute"), expanded=False)
        v = box.content_layout
        row = QHBoxLayout()
        self._imp_column = QComboBox()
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
        row.addWidget(self._imp_backend)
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
        self._tc_column = QComboBox()
        self._tc_min = QSpinBox()
        self._tc_min.setRange(2, 200)
        self._tc_min.setValue(10)
        self._tc_label = QCheckBox(tr("quality.tc_label"))
        row.addWidget(QLabel(tr("profile.column")))
        row.addWidget(self._tc_column, 1)
        row.addWidget(QLabel(tr("quality.tc_min")))
        row.addWidget(self._tc_min)
        row.addWidget(self._tc_label)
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
        mcs = self._tc_min.value()
        if not self._tc_label.isChecked():
            # Ids only — the command clusters on apply.
            self.command_approved.emit(TextClusterCommand(column, mcs))
            return
        # AI-label path: cluster + label off-thread, then emit the command with the labels.
        self._tc_run.setEnabled(False)
        self._tc_hint.setText(tr("assistant.thinking"))
        session, language = self._session, self._session.settings.ui.language

        def task() -> dict[int, str]:
            series = session.dataset.frame.select(column).collect().get_column(column)
            result = cluster_texts(series, min_cluster_size=mcs)
            samples = samples_by_cluster(series, result.cluster_ids)
            return label_clusters(samples, session.llm, language=language)

        worker = CallableWorker(task)
        worker.signals.finished.connect(
            lambda labels: self._on_labels_ready(column, mcs, labels)
        )
        worker.signals.failed.connect(self._on_textcluster_failed)
        run_worker(worker, self._pool)

    def _on_labels_ready(self, column: str, mcs: int, labels: dict[int, str]) -> None:
        self._tc_run.setEnabled(True)
        self._tc_hint.setText(tr("quality.tc_hint"))
        self.command_approved.emit(TextClusterCommand(column, mcs, labels=labels or None))

    def _on_textcluster_failed(self, error: str) -> None:
        self._tc_run.setEnabled(True)
        self._tc_hint.setText(error)

    # -- external refresh -----------------------------------------------------------------

    def refresh_columns(self) -> None:
        """Repopulate the column selectors from the current dataset's schema."""
        dataset = self._session.dataset
        for combo in (self._out_column, self._cluster_column, self._text_column,
                      self._dt_column, self._enc_column, self._imp_column, self._tc_column):
            combo.clear()
        if dataset is None:
            return
        schema = dataset.schema
        numeric = [name for name, dt in schema.items() if dt.is_numeric()]
        textual = [
            name for name, dt in schema.items()
            if dt in (pl.String, pl.Utf8, pl.Categorical)
        ]
        self._out_column.addItems(numeric)
        self._cluster_column.addItems(textual)
        self._text_column.addItems(textual)
        self._dt_column.addItems(numeric)
        self._enc_column.addItems(list(schema))
        self._tc_column.addItems(textual)
        # Free-text clustering needs the optional embedding libraries.
        if not text_clustering_available():
            self._tc_run.setEnabled(False)
            self._tc_hint.setText(tr("quality.tc_unavailable"))
        # Impute target: prefer columns that actually have missing values (from the profile).
        profile = self._session.profile
        if profile is not None:
            incomplete = [c.name for c in profile.columns if c.missing > 0]
            self._imp_column.addItems(incomplete or list(schema))
        else:
            self._imp_column.addItems(list(schema))
