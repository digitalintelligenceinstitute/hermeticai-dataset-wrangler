"""Application entry point.

Run with ``python -m dataset_wrangler.app`` or, once installed, the ``dataset-wrangler`` command.
"""

from __future__ import annotations

import sys


def main() -> int:
    # Import Qt lazily so that ``import dataset_wrangler`` (e.g. for headless/core use) never
    # requires a display or the PySide6 runtime.
    from PySide6.QtWidgets import QApplication

    from dataset_wrangler.core.config import get_settings
    from dataset_wrangler.core.i18n import set_language
    from dataset_wrangler.ui.main_window import MainWindow
    from dataset_wrangler.ui.session import Session
    from dataset_wrangler.ui.theme import apply_theme

    settings = get_settings()
    set_language(settings.ui.language)

    app = QApplication(sys.argv)
    # HermeticAI / Digital Intelligence Institute visual identity (theme + font from settings).
    apply_theme(app, settings.ui.theme, settings.ui.font_size)

    window = MainWindow(Session(settings))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
