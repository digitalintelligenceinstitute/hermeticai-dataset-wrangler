# Packaging Dataset Wrangler for Windows

## 1. Prerequisites

Build **inside a clean virtual environment created from a standalone Python (3.11+)** — *not*
Anaconda. Anaconda's `PATH` carries Qt DLLs that collide with PySide6's bundled ones and cause
`DLL load failed … procedure not found`, both when running and when freezing.

```bat
py -3.13 -m venv .venv
.venv\Scripts\activate
:: CPU torch first — otherwise pip may pull a multi-GB CUDA stack into the build.
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .
pip install pyinstaller
```

> ⚠️ **Build size.** The app bundles the ML stack (torch, sentence-transformers, TabFM), so the
> spec collects those packages wholesale and the resulting executable is **large (multi-GB)** and
> slow to build. This is the price of text clustering and foundation-model imputation working
> offline out of the box. To ship a lean build, remove those packages from the `collect_all` loop
> in the spec *and* from `dependencies` in `pyproject.toml` — the app degrades gracefully without
> them.
>
> Model weights are **not** bundled: the embedding model and TabFM checkpoint download from the
> Hugging Face Hub on first use and are cached per-user.

## 2. Build the one-file executable

```bat
pyinstaller packaging\dataset_wrangler.spec
```

The result is `dist\DatasetWrangler.exe` — a single, self-contained file. First launch is slower
(the bootloader unpacks to a temp dir); subsequent launches are fast.

### Application icon

`packaging/app.ico` (the gold Beyazıt Tower on a dark tile) is already generated and referenced by
the spec's `icon=` line — the frozen `.exe` uses it in the taskbar. To regenerate it after changing
the logo or brand colours:

```bat
python packaging\make_icon.py
```

This renders `src/dataset_wrangler/ui/assets/dii_tower.svg` into a multi-resolution
(256→16 px) `.ico` (needs PySide6 + Pillow).

## 3. Optional: statistical format support

`.sav` / `.dta` (via `pyreadstat`) and `.rds` (via `pyreadr`) rely on native libraries. Install
them into the build environment *before* freezing so the spec bundles them:

```bat
pip install pyreadstat          # SPSS / Stata
pip install pyreadr             # R (.rds)  — optional, has a native dependency
```

The spec auto-detects these and adds them to `hiddenimports` only if importable.

## 4. Optional: a proper installer (Inno Setup)

For a Start-menu entry, file associations, and an uninstaller, compile `installer.iss` with
[Inno Setup](https://jrsoftware.org/isinfo.php):

```bat
iscc packaging\installer.iss
```

This wraps `dist\DatasetWrangler.exe` into `DatasetWrangler-Setup.exe`.

## 5. Smoke-test the frozen build

```bat
dist\DatasetWrangler.exe
```

Open a CSV, confirm the profile populates, apply a filter, and undo it. If the AI panel is used,
choose a downloaded model in **File → Settings** first, or start LM Studio (or another
OpenAI-compatible server) at `http://127.0.0.1:1234`.
```
