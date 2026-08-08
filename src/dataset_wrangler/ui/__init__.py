"""PySide6 user interface layer.

This subpackage may import Qt freely. It talks to the GUI-free :mod:`dataset_wrangler.core` via a
single :class:`~dataset_wrangler.ui.session.Session` object, which owns all application state
(current dataset, history, profile, LLM assistant).
"""
