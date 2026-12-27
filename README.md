# HermeticAI · Dataset Wrangler

**A local-first, AI-assisted data wrangling workbench for researchers.**
*by Digital Intelligence Institute*

![HermeticAI Dataset Wrangler Ekran Görüntüsü](src/dataset_wrangler/screenshot.png)

The desktop app ships with the Digital Intelligence Institute visual identity (the Beyazıt Tower
mark, a warm gold palette) in **Dark** and **Light** themes with adjustable **font sizes** — switch
them anytime from the **View** menu, which also shows/hides any panel. Branding and theming live in
[`ui/theme.py`](src/dataset_wrangler/ui/theme.py) and [`ui/assets/`](src/dataset_wrangler/ui/assets/)
— add a `Palette` or change `APP_NAME` / the logo SVG there to re-skin the whole app. A built-in
**How to use this app?** guide is under the Documentation menu.

Dataset Wrangler is a desktop application that combines automatic data **profiling**, guided
**cleaning**, reproducible **pipelines**, and an optional **local AI assistant** into a single
tool aimed at social-science researchers — not programmers. It brings together the spirit of
OpenRefine, ydata-profiling, Polars, DuckDB, and a chat-based LLM interface, all running on your
own machine.

> 🇹🇷 **Türkçe:** Dataset Wrangler, araştırmacılar için tasarlanmış, yerel çalışan ve yapay zekâ
> destekli bir veri düzenleme (wrangling) ortamıdır. Arayüz Türkçe ve İngilizce'dir. Tüm işlemler
> makinenizde gerçekleşir; **hiçbir veri bilgisayardan çıkmaz.**

---

## Core principles

- **Everything runs locally.** No cloud services. No telemetry. No data ever leaves the machine.
- **The AI is advisory, never autonomous.** The assistant *proposes* changes; you review the
  rationale, risks, and expected outcome, then approve. Nothing is applied silently.
- **Every step is reproducible.** All transformations are recorded, undoable, and exportable as a
  runnable Polars/pandas script or a YAML pipeline that re-applies to new data versions.
- **Built for large data.** Polars (lazy) + DuckDB (streaming) mean multi-GB files are never
  fully materialised unless you ask.
- **Modular and easy to extend.** New file formats and new transformations are single-file plugins.

---

## Features (current MVP)

| Area | What it does |
|------|--------------|
| **Load / save** | CSV, TSV, Parquet, Feather/Arrow, JSON, JSONL, Excel (.xlsx), SPSS (.sav), Stata (.dta); R (.rds) optional. Separator, encoding and decimal comma of text files are detected and shown in a preview before loading; codes with leading zeros (`06100`) stay text |
| **Preview before applying** | Every step first shows what it would do — *"312 values change, 14 become blank"*, with before/after examples. Under **File → Settings** you can limit this to steps that lose data |
| **Getting started** | Drop a file on the window, pick one of the last five, or try the built-in sample survey |
| **Finding and changing columns** | **Ctrl+F** goes to a column by part of its name; the ▾ in a heading renames, deletes, changes the type, fills blanks, sorts or filters |
| **Going on another day** | **File → Save work** keeps the steps, validation rules and variable descriptions in a small `.hermetic` file that points to the data instead of containing it. Opening it brings back the table, the History and undo, and says so if the data has changed since |
| **Survey tools** | Missing-value codes (`99`, *"no answer"*) → blank, with suspicious codes pointed out; worded answers → numbers in the right order (Turkish and English scales); reverse-coding; **Cronbach's alpha** with item–rest correlations and "alpha without this item"; scale scores with a minimum number of answers |
| **Automatic profiling** | Rows, columns, memory, duplicate rows, candidate primary keys/identifiers; per-column type, missingness, cardinality, min/max/mean/median/std/quantiles, examples, most-common values |
| **Quality flags** | Constant / near-constant / empty columns, malformed numbers, malformed dates, leading/trailing & invisible whitespace, unexpected Unicode, category variants (e.g. `New York` / `new york` / `NEW YORK`) |
| **Outlier detection** | IQR, Z-score, and Isolation Forest; act via remove / null / clip (winsorise) / flag |
| **Variant clustering** | RapidFuzz fuzzy clustering of category spellings → merge to a canonical value |
| **Visualization** | Publication-ready APA-style charts (plotnine / grammar of graphics): histogram, box, bar, scatter, missing-value map, correlation matrix — no code required; export to PNG/PDF/SVG/**PGF** with a ready-to-paste **LaTeX** figure snippet |
| **Cleaning commands** | Drop/rename columns, drop duplicates, drop/fill missing (median/mean/mode/constant/ffill/bfill/interpolate), type casts, date parsing, regex replace |
| **Text cleaning** | Trim, case, Unicode NFC, whitespace squeeze, accent removal, punctuation/emoji/HTML/URL/email removal — combined in one step |
| **Date fixing** | Detects and converts numeric date encodings: Unix timestamps (s/ms/µs) and Excel serial dates → proper date/datetime |
| **Reshape & encode** | Split/merge columns, pivot/unpivot, group-by aggregation, binning (equal-width/quantile/custom), sorting — with a form each in the **Transform** menu; one-hot & label encoding, min–max normalize, z-score standardize, ranking in the Quality panel. All available to the assistant |
| **AI imputation** | Model-based missing-value filling — predicts a column from the others (regression/classification, auto-detected). Built-in gradient-boosting backend needs no setup; the **TabFM** foundation model (Google Research) ships too, for zero-shot in-context imputation. Both run locally; laziness preserved (only the needed columns, a training sample, and the missing rows are collected) |
| **Free-text clustering** | Groups open-ended survey answers into themes (embed → UMAP → HDBSCAN), adds the theme of each answer in columns you can name, and optionally asks the local LLM for a short label per theme. Ships by default; runs locally |
| **Filtering** | Put a condition together from lists (column, comparison in words, value), or type it SQL-style with column names completed; powered by Polars SQL |
| **Long steps** | Show their progress and can be cancelled, which leaves the data as it was; loaded models are named in the status bar and their memory can be freed |
| **Validation & quality score** | A 0–100 data-quality score (completeness · uniqueness · consistency · validity) with a letter grade; a local, Polars-native expectations engine (not-null, unique, in-range, in-set, regex, type, max-missing) with auto-suggested rules and YAML schema export/import |
| **Codebook / data dictionary** | Auto-generated from the profile + SPSS/Stata variable & value labels; optional AI enrichment (plain-language meaning + measurement level); export to Markdown, HTML, JSON, or APA-style codebook |
| **Reproducibility** | Undo/redo history in which any earlier step can be inspected, changed or taken out (the later ones run again, all or none); export to Polars script, pandas script, or YAML pipeline; **File → Apply saved steps…** runs a YAML pipeline on new data, all steps or none |
| **AI assistant** | Natural-language requests → previewed, approvable command proposals, singly or all together; the answer appears while it is written. The app runs a model you have already downloaded by itself, or connects to a local LM Studio / Ollama / vLLM server |

See [the roadmap](#development-roadmap) for what comes next (outlier detection, visualization,
codebook/data-dictionary generation, encoding transforms, and more).

---

## Architecture

The codebase is split into a **GUI-free core** and a thin **PySide6 UI**. The core has *no* Qt
dependency and is fully unit-tested; the UI talks to it through a single `Session` object.

```
┌───────────────────────────── UI (PySide6) ─────────────────────────────┐
│  MainWindow ── Session ──┬── Data table (paginated PolarsTableModel)     │
│   menus / filter bar     ├── Profile panel     ├── History panel         │
│                          └── AI Assistant panel (propose → approve)      │
└───────────────┬──────────────────────────────────────────────────────────┘
                │  (Session is the only bridge; UI never imports core internals for state)
┌───────────────▼───────────────────────── core (no Qt) ───────────────────┐
│  engine/     Dataset (immutable, lazy) · DuckSession (SQL)                │
│  io/         registry + readers/writers (one plugin per format)           │
│  profiling/  profiler → DatasetProfile (overview + per-column)            │
│  transform/  Command classes (apply · describe · codegen · serialise)     │
│  history/    History (undo/redo) + pipeline (de)serialisation             │
│  codegen/    Command list → Polars/pandas script · YAML                   │
│  llm/        LLMClient · LocalEngine · Assistant (propose-only)           │
│  profiling/quality flags · i18n/ · config/                                │
└───────────────────────────────────────────────────────────────────────────┘
```

### The one design decision that ties it together

**Every data change is a `Command` object.** A `Command` knows how to (1) apply itself to an
immutable `Dataset`, (2) describe itself in one sentence, (3) emit equivalent pandas *and* polars
code, and (4) serialise to a dict. From this single abstraction you get undo/redo, the history
panel, YAML pipelines, code export, and AI proposals **for free** — the AI simply constructs
`Command` objects, and the UI applies them only after you approve.

Because `Dataset` is immutable and lazy, **undo/redo needs no inverse operations**: the history
keeps the dataset produced after each step and moves a pointer.

---

## Folder structure

```
dataset-wrangler/
├── pyproject.toml
├── README.md
├── LICENSE
├── src/dataset_wrangler/
│   ├── app.py                     # entry point (python -m dataset_wrangler.app)
│   ├── core/                      # GUI-free, fully testable
│   │   ├── config/                # typed settings (YAML in user config dir)
│   │   ├── i18n/                  # JSON-based translations (tr / en)
│   │   ├── engine/                # Dataset (lazy) + DuckSession
│   │   ├── io/                    # base · registry · tabular · excel · statistical
│   │   ├── profiling/             # models · profiler
│   │   ├── transform/             # base (Command) · commands · quality/reshape/survey/impute_commands · change
│   │   │                          #   · conditions (filters) · fields (settings of a step)
│   │   ├── project.py             # work files (.hermetic)
│   │   ├── progress.py            # progress and cancelling of long steps
│   │   ├── survey.py              # reliability, missing-value codes, order of worded answers
│   │   ├── quality/               # outliers (IQR/Z/IsolationForest) · clustering (RapidFuzz)
│   │   ├── history/               # undo/redo, revising earlier steps, pipeline replay
│   │   ├── codegen/               # script + YAML generators
│   │   ├── codebook/              # models · builder · render · enrich (data dictionary/codebook)
│   │   ├── validation/            # expectations engine · suggest · schema YAML IO
│   │   ├── impute/                # AI imputation: backends (HGB, TabFM) · lazy imputer
│   │   ├── quality/               # outliers · fuzzy clustering · temporal · score · text_clustering
│   │   ├── viz/                   # plotnine builders · APA theme · export (PNG/PDF/SVG/PGF + LaTeX)
│   │   └── llm/                   # client · local_engine · prompts · assistant
│   ├── ui/                        # PySide6
│   │   ├── main_window.py
│   │   ├── theme.py               # HermeticAI / DII palette, QSS, logo helpers
│   │   ├── assets/                # dii_tower.svg (brand mark) · optional fonts/
│   │   ├── session.py             # the core↔UI bridge (state owner)
│   │   ├── models/                # PolarsTableModel (paged)
│   │   ├── workers.py             # QThreadPool helpers
│   │   ├── column_menu.py         # menu of a column header
│   │   ├── widgets/               # start page · filter box · progress strip · column lists · …
│   │   ├── dialogs/               # import · settings · change preview · transform and survey forms · …
│   │   └── panels/                # profile · history · quality · visualization · assistant
│   ├── samples/                   # the sample survey
│   └── locales/                   # en.json · tr.json
├── tests/                         # pytest (core without Qt; UI off-screen)
└── packaging/                     # PyInstaller spec + Windows build notes
```

---

## Technology choices (and why)

| Concern | Choice | Rationale |
|--------|--------|-----------|
| UI | **PySide6 (Qt 6)** | Native, professional desktop feel; strong table/widget toolkit; packages to a single Windows `.exe` with PyInstaller. Chosen over Streamlit (limited for stateful undo/redo & multi-panel), Electron/Tauri (needs a separate JS frontend), Textual (TUI, weaker for tables/plots). |
| Data engine | **Polars (lazy) + DuckDB** | Streaming, multi-GB capable, far faster and lighter than pandas. pandas is used only as a bridge for `pyreadstat` and a few exports. |
| Interchange | **PyArrow** | Zero-copy handoff between Polars and DuckDB. |
| Stats formats | **pyreadstat** (SPSS/Stata), **pyreadr** (R, optional) | Preserve variable & value labels researchers depend on. |
| Fuzzy matching | **RapidFuzz** | Fast detection of category/spelling variants. |
| Charts | **plotnine** (ggplot2 grammar) | Static, publication-ready figures with a consistent APA theme; native matplotlib canvas (no web engine); vector export to PDF/SVG and **PGF** plus LaTeX `figure` snippets. Chosen over Plotly/QWebEngineView, whose interactive HTML suits dashboards, not papers. |
| Validation | **native Polars engine** | A small expectations engine built on Polars rather than pulling in Great Expectations (heavy, cloud-leaning) or Pandera. Keeps the app fully local and dependency-light while covering the same schema checks; schemas serialize to YAML. |
| AI imputation | **scikit-learn HGB** + **TabFM** (both bundled) | Gradient boosting handles missing feature values natively and is instant; [TabFM](https://github.com/google-research/tabfm) adds zero-shot foundation-model imputation. TabFM's PyTorch backend reuses the torch that sentence-transformers already brings, so it costs ~1 MB. We ship a 4-estimator ensemble instead of its default 32, which costs eight times as much for no measured gain in accuracy (see §Performance notes). |
| Free-text clustering | **sentence-transformers + UMAP + HDBSCAN** (bundled) | The standard local embed-→-reduce-→-density-cluster stack; HDBSCAN's noise label (`-1`) fits messy survey text. Bundled so open-ended answers work out of the box, but **lazily imported**, so startup never pays for torch unless you cluster. |
| LLM | **openai client → local server** | llama.cpp's `llama-server` (started by the app) and LM Studio/Ollama/vLLM all speak the OpenAI API; configurable, offline. |
| Config | **pydantic-settings + YAML** | Typed, human-editable settings. |
| Packaging | **PyInstaller** (+ optional Inno Setup) | One-file Windows executable. |

---

## UI wireframe

```
┌ Dataset Wrangler ─────────────────────────────────────────────────────────────┐
│ File  Edit  Transform  Survey  View  Documentation  Help                       │
├────────────────────────────────────────────────────┬───────────────────────────┤
│ [ age > 35 AND gender = 'F'   ] [Filter] [Choose…]  │  ▸ Profile                │
│ ┌───────┬──────┬────────┬────────┬─────────┐        │  rows 12,540 · cols 24    │
│ │ id    │ age  │ income │ city   │ signup  │  ...   │  dup 3 · mem 8.1 MB       │
│ ├───────┼──────┼────────┼────────┼─────────┤        │  ┌ column │ type │ miss ┐ │
│ │ 1     │ 35   │ 4200   │ NewYork│ 2021-…  │        │  │ age     │ i64  │ 4.1% │ │
│ │ 2     │ 41   │ 3100   │ Boston │ 2021-…  │        │  │ income  │ str  │ 0.0% │ │
│ │ ...   │      │        │        │         │        │  └─────────┴──────┴──────┘ │
│ └───────┴──────┴────────┴────────┴─────────┘        ├───────────────────────────┤
│                                                     │  ▸ History                │
│                                                     │  1. Drop column 'empty'   │
│                                                     │  2. Clean text 'city'     │
│                                                     │  [Go here] [Change…] […]  │
│                                                     ├───────────────────────────┤
│                                                     │  ▸ AI Assistant           │
│                                                     │  user: normalise cities   │
│                                                     │  ┌ Proposed change ──────┐│
│                                                     │  │ Clean text 'city': …  ││
│                                                     │  │ Why: variants split…  ││
│                                                     │  │ [Reject]     [Apply]  ││
│                                                     │  └───────────────────────┘│
├─────────────────────────────────────────────────────┴───────────────────────────┤
│ Loaded 12,540 rows × 24 columns                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## Development setup

> ⚠️ **Windows + Anaconda note:** PySide6 can fail to load (`DLL load failed … procedure not
> found`) inside an Anaconda base environment because of Qt DLL conflicts on `PATH`. Use a clean
> virtual environment created from a **standalone** Python (3.11+), as below.

```bash
# From the project root, using a standalone Python (not Anaconda):
py -3.13 -m venv .venv
.venv\Scripts\activate

# 1) Install the CPU build of torch FIRST — it keeps the install ~530 MB instead of pulling a
#    multi-GB CUDA stack. Sentence embeddings and TabFM run fine on CPU.
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 2) Everything else (needs git: TabFM installs from its GitHub repo).
pip install -e ".[dev]"           # add ",rdata" for R .rds support (needs a native lib)

# Run the app:
python -m dataset_wrangler.app

# Run the tests:
pytest
```

### What the install weighs, and why

Text clustering and TabFM ship **by default** so the app works out of the box. That honesty costs
disk:

| | Size | Note |
|---|---|---|
| Base app (Polars, DuckDB, PySide6, sklearn, plotnine…) | ~1.6 GB | PySide6 alone is ~640 MB |
| `+ torch` (CPU build) | +530 MB | required by sentence-transformers **and** reused by TabFM |
| `+ transformers`/`tokenizers`, `umap-learn`+`numba`/`llvmlite`, `hdbscan` | +270 MB | |
| `+ tabfm` | **+1 MB** | it only adds glue — the model weights and torch are shared |
| **Total** | **~2.5 GB** | |

Models are **not** bundled: the embedding model (~470 MB) and the TabFM checkpoint download once
from the Hugging Face Hub on first use, then live in the local HF cache. The app asks before it
downloads anything (TabFM: 6.6 GB for numeric columns and another 6.6 GB for categories). That first
download is the only time the app touches the network besides your own LLM server — **your data still
never leaves the machine**.

If you want a lean install, dropping `sentence-transformers`/`umap-learn`/`hdbscan`/`tabfm` from
`dependencies` removes ~900 MB; the code degrades gracefully (the Quality panel greys those
sections out and tells the user what to install).

### Choosing a local model

**File → Settings** offers two ways:

- **This program** runs a downloaded GGUF model itself; no other program has to be open. It uses the
  `llama-server` that comes with LM Studio (0.4 or newer, only installed, not running) or one on the
  `PATH`, and lists the chat models in LM Studio's folder and in the Hugging Face cache. The model is
  loaded with the first question, listens on this computer only, behind a random key, gives its
  memory back after ten minutes without a question, and ends with the app, even if the app crashes
  (on Windows).
- **LM Studio, Ollama or another server** connects to a server that is already running. Load the
  model there with a **context length of 8,192** or more: the instructions take about 2,000 tokens, a
  table with 60 columns 3,000 more.

Tried both ways with eleven Turkish requests (merge city spellings, code answers, build a scale
score, filter, group, split, dates …): in the last full runs **Gemma 4 E4B** and **Qwen 3.5 9B** (Q4,
5–6 GB) each got all ten requested changes right and answered the question correctly. Run by the app
on an RTX 4070 Ti SUPER, an answer took 2–11 s with Gemma and 4–21 s with Qwen; loading took 3–4 s.
That is one small dataset and answers vary, so do look at the preview.

### Performance notes

- **Thinking is skipped for small tasks.** Naming a theme took Qwen 3.5 9B 59 s and 1,300 tokens with
  its reasoning and 3 s without. Theme names and codebook texts are therefore requested with
  `reasoning_effort: "none"` (ignored gracefully by servers that do not know it).
- **Clustering model.** On 100 Turkish answers about five topics, the multilingual default put about
  nine in ten clustered answers into the right theme; the English-only `all-MiniLM-L6-v2` did no
  better than chance.
- **TabFM number format.** TabFM converts its weights to bfloat16, which most desktop processors have
  to emulate. On an i9-13900K, filling 61 values from 381 rows took 86–101 s in the app; with the
  weights left as float32 the same predictions take 9 s, plus about 10 s to load the model once. The
  filled values differ by 0.2 on average (their standard deviation is 49). The model needs about
  7 GB of memory; the app gives it back after ten minutes without use, or at once with **Free
  memory** in the status bar.
- **TabFM accuracy.** With known values hidden, the mean absolute error on scikit-learn's diabetes
  study was 45.1 with TabFM, 51.9 with gradient boosting and 70.7 with the mean. On its wine data,
  88 % and 90 % of 50 hidden categories were right: TabFM is not always the better choice.
- **TabFM ensemble size.** TabFM defaults to `n_estimators=32`, and the runtime grows with the number.
  The error was 45.2 with one and 45.1 with four, so we ship `n_estimators=4` plus a 1000-row context
  cap. From 1,000 rows, each estimator took 5 s for 100 gaps and 20 s for 3,000. Raise
  `TabFMBackend.DEFAULT_ESTIMATORS` if your data rewards more averaging.
- **Heavy commands run off-thread.** `AIImpute` and `TextClusterCommand` are marked
  `heavy = True`, so the window stays responsive while the model runs. A strip under the table shows
  the progress, and **Cancel** gives the window back at once.
- **Lazy imports.** torch is only imported when you actually cluster or use TabFM, so startup is
  unaffected by these dependencies.

---

## Testing strategy

- **Core is tested headlessly** — the entire `core` package has no Qt dependency, so IO,
  profiling, commands, history, codegen, and assistant parsing are covered by fast `pytest` runs
  with no display. See `tests/`.
- **Golden "messy" fixture** — a small frame in `conftest.py` deliberately contains every problem
  the profiler must catch (malformed numbers/dates, whitespace, invisible characters, constant &
  empty columns, category variants), so regressions surface immediately.
- **Round-trip tests** verify every native format survives write→read.
- **Generated code is executed**: the Polars and the pandas version of each command run on the same
  data in `tests/test_codegen_equivalence.py`, and the results are compared with the app's own.
- **UI smoke tests** run under Qt's `offscreen` platform (`QT_QPA_PLATFORM=offscreen`) so the
  window, table model, and command flow can be exercised in CI without a screen.
- **The assistant is tested without a model** — `tests/test_local_model.py` replays replies and errors
  recorded from LM Studio with Gemma 4 E4B and Qwen 3.5 9B through a small local server: unescaped
  quotes, broken-off answers, misquoted values, no model loaded, context too small.
  `tests/test_local_engine.py` starts, crashes and stops a small stand-in for `llama-server`.

---

## Packaging for Windows

A one-file executable is produced with PyInstaller. See [`packaging/`](packaging/) for the spec
and detailed notes.

```bash
.venv\Scripts\activate
pip install pyinstaller
pyinstaller packaging/dataset_wrangler.spec
# → dist/DatasetWrangler.exe
```

The spec bundles the `locales/` JSON files and the Qt platform plugins. For a polished installer,
an optional Inno Setup script is included.

---

## Development roadmap

- **① Core (done)** — multi-format IO, full profiling, Command/undo/redo, codegen, AI propose→approve, PySide6 shell.
- **② Cleaning depth (done)** — ✅ outlier detection (IQR / Z-score / Isolation Forest),
  ✅ category-variant clustering (RapidFuzz), ✅ advanced text cleaning (accent/punctuation/emoji/
  HTML/URL/email removal), and ✅ numeric date detection & conversion (Unix timestamps, Excel
  serial dates) — all in the **Quality Tools** panel and available to the assistant.
- **③ Visualization (done)** — ✅ APA-style plotnine charts (histogram, box, bar, scatter,
  missing-value map, correlation matrix) in the **Visualization** panel, on a native matplotlib
  canvas, with PNG/PDF/SVG/PGF export and ready-to-paste LaTeX. Remaining: distribution & pair
  plots, faceting.
- **④ Documentation generators (done)** — ✅ data dictionary and APA-style codebook (profile +
  variable/value labels + optional LLM enrichment), export to Markdown/HTML/JSON, via the
  **Documentation → Generate codebook…** menu.
- **⑤ Reshaping & encoding (done)** — ✅ split/merge columns, pivot/unpivot, group-by/aggregate,
  binning, one-hot & label encoding, min–max normalize, z-score standardize, and ranking
  (Quality panel + assistant).
- **⑥ Validation (done)** — ✅ a native, local expectations engine (Great-Expectations/Pandera
  spirit, no heavy dependency) with auto-suggested rules, YAML schema export/import, and a
  data-quality score (completeness · consistency · uniqueness · validity), via
  **Documentation → Validation & quality score…**.
- **AI imputation (done)** — ✅ model-based missing-value filling with a built-in gradient-boosting
  backend and an optional [TabFM](https://github.com/google-research/tabfm) foundation-model
  backend, via the Quality panel's *Smart imputation* section and the assistant (`ai_impute`).
- **Free-text theme clustering (done)** — ✅ embed → UMAP → HDBSCAN clustering of open-ended
  responses with optional LLM theme-labelling (`text_cluster`), via the Quality panel; optional
  `[text]` extra (`sentence-transformers`, `umap-learn`, `hdbscan`).
- **⑦ Distribution** — signed Windows installer, macOS/Linux builds, notebook export.

---

## License

MIT — see [LICENSE](LICENSE). Contributions welcome; this tool is dedicated to the research and
scientific community.

---

# For everyone: what HermeticAI actually does

### Researchers spend most of their time cleaning data. HermeticAI gives that time back — without sending a single row to the cloud.

**İstanbul · Vienna · London** — Digital Intelligence Institute today introduces **HermeticAI**, a
free and open-source desktop workbench that turns the messiest part of research — preparing the
data — into something you can do by looking, clicking, and asking, rather than by writing throwaway
code.

**The problem.** Ask any researcher where their week went and the answer is rarely "analysis." It
went to a spreadsheet where the same city is written four different ways, to dates that arrived as
mysterious numbers, to a column that is 30% empty, to a script written at 2 a.m. that nobody —
including its author — can run again six months later. Practitioner surveys are honest about it:
data preparation is routinely reported as the single largest block of time in a data project.

**What HermeticAI does.** Open a file — Excel, CSV, SPSS, Stata, and more — and the app immediately
tells you what you actually have: how many rows, what type each variable is, what's missing, what's
duplicated, which values are suspicious. Then it helps you fix it:

- **It finds the problems for you.** Stray spaces, invisible characters, "New York" vs. "new york"
  vs. "NEW YORK", impossible outliers, dates stored as numbers, columns that are secretly empty.
- **It fills the gaps intelligently.** Instead of crude averages, it can *predict* missing values
  from the rest of your data — including with a modern foundation model, on your own machine.
- **It reads your open-ended answers.** Hundreds of free-text survey responses get grouped into
  themes automatically, each with a short, human-readable label.
- **It draws publication-ready figures.** APA-styled charts, exported straight to PDF, SVG or LaTeX
  — no plotting code, no reformatting for the journal.
- **It writes your documentation.** A complete data dictionary and an APA-style codebook, generated
  from your data and exportable to Word-friendly formats in one click.
- **It scores your data quality.** A single 0–100 grade across completeness, uniqueness,
  consistency and validity — so you know when the dataset is ready.

**The three things that make it different.**

> **1 · Nothing leaves your computer.** No cloud, no accounts, no telemetry. This is not a policy
> promise bolted onto a web service — it is the architecture. For anyone working with personal,
> medical, or otherwise sensitive data, it is the difference between "probably fine" and "provably
> local."

> **2 · The AI advises; you decide.** The built-in assistant understands plain requests — *"normalise
> the country names," "fill in the missing income."* But it never touches your data on its own.
> Every suggestion arrives as a card explaining **what** it will do, **why**, and **what could go
> wrong** — and waits for you to click *Apply*. In a field where a silent, unexplained edit is a
> retraction waiting to happen, that restraint is the feature.

> **3 · Everything you do becomes reproducible.** Every click is recorded, undoable, and exportable
> as a runnable Python script or a portable pipeline file. When next year's data arrives, you re-run
> the recipe instead of re-doing the work. When a reviewer asks how you cleaned a variable, you send
> the file.

**Who it's for.** Social scientists, survey researchers, analysts, and students — people who know
their data and their statistics, but shouldn't have to be programmers to get a clean dataset.
Everything runs on an ordinary laptop, in Turkish or English, in a dark or light interface, on
files ranging from a few hundred rows to several gigabytes.

**Availability.** HermeticAI is open source under the MIT licence and free to use, study, modify,
and share. The AI features run against a local model of your choosing; no subscription, no API bill.

> 🇹🇷 **Kısaca:** HermeticAI, araştırmacıların en çok vakit kaybettiği işi — veri temizliğini —
> kod yazmadan, tıklayarak ve sorarak yapılabilir hâle getiren, ücretsiz ve açık kaynaklı bir
> masaüstü uygulamasıdır. Veri setinizi açar açmaz sorunları (eksikler, yinelenenler, aykırı
> değerler, "New York/new york" gibi yazım varyantları, sayı olarak saklanmış tarihler) size
> gösterir; eksikleri yapay zekâ ile tahmin ederek doldurur; açık uçlu anket yanıtlarını temalara
> ayırır; yayına hazır grafikler ve APA uyumlu codebook üretir. **Üç fark:** (1) hiçbir veri
> bilgisayarınızdan çıkmaz — bulut yok; (2) yapay zekâ asla kendi başına değişiklik yapmaz, önerir
> ve gerekçesiyle onayınızı bekler; (3) yaptığınız her adım kaydedilir ve çalıştırılabilir bir
> betiğe dönüşür — gelecek yılın verisi geldiğinde işi yeniden yapmaz, tarifi yeniden çalıştırırsınız.

---

# For engineers: how it works

A technical tour of the architecture, the patterns, and the libraries. The diagrams below are UML
rendered with Mermaid (GitHub displays them inline).

## 1 · Runtime topology

A single-process desktop application. The only network socket it may open is a **loopback** call to
a local inference server; disabling the assistant makes the process fully offline.

```mermaid
flowchart LR
    subgraph host["🖥️ Researcher's machine — single process, no cloud"]
        direction LR
        UI["PySide6 GUI<br/>(Qt event loop, main thread)"]
        POOL["QThreadPool<br/>(IO · profiling · models)"]
        CORE["core/ — pure Python<br/>(no Qt, no network)"]
        ENGINE[("Polars lazy engine<br/>+ DuckDB<br/>+ Arrow")]
        FS[("Local files<br/>CSV · Parquet · SPSS · …")]
        UI --> POOL --> CORE --> ENGINE --> FS
    end
    LLM["Local LLM server<br/>llama-server started by the app,<br/>or LM Studio / Ollama / vLLM"]
    CORE -. "OpenAI-compatible HTTP<br/>(loopback only, optional)" .-> LLM
```

## 2 · Package view (UML package/component diagram)

The hard rule: **`core` never imports Qt; `ui` never imports core internals for state.** The single
seam between them is `Session`. That is what keeps ~90% of the codebase testable headlessly.

```mermaid
flowchart TB
    subgraph ui["📦 ui — PySide6 (presentation)"]
        MW["main_window"]
        SESS["session<br/>«facade»"]
        PANELS["panels/<br/>profile · history · quality<br/>visualization · assistant"]
        DLGS["dialogs/<br/>codebook · validation · guide"]
        WRK["workers<br/>«QRunnable»"]
        THEME["theme + widgets<br/>Palette · QSS · CollapsibleSection"]
        MODELS["models/<br/>PolarsTableModel"]
    end
    subgraph core["📦 core — GUI-free domain"]
        ENG["engine/<br/>Dataset · DuckSession"]
        IO["io/<br/>«registry» readers/writers"]
        PROF["profiling/<br/>profiler → DatasetProfile"]
        TRANS["transform/<br/>«Command» hierarchy"]
        HIST["history/<br/>undo/redo · pipeline"]
        CODEGEN["codegen/<br/>→ polars · pandas · YAML"]
        QUAL["quality/<br/>outliers · fuzzy · temporal<br/>score · text_clustering"]
        IMP["impute/<br/>«strategy» backends"]
        VAL["validation/<br/>expectations engine"]
        BOOK["codebook/<br/>dictionary · APA · enrich"]
        VIZ["viz/<br/>plotnine builders · export"]
        LLMP["llm/<br/>client · local_engine · prompts · assistant"]
        CFG["config · i18n"]
    end
    MW --> SESS
    PANELS --> SESS
    DLGS --> SESS
    MW -.-> WRK
    PANELS -.-> WRK
    SESS --> ENG
    SESS --> IO
    SESS --> PROF
    SESS --> HIST
    SESS --> LLMP
    HIST --> TRANS
    TRANS --> ENG
    TRANS --> QUAL
    TRANS --> IMP
    CODEGEN --> TRANS
    LLMP --> TRANS
    LLMP --> PROF
    BOOK --> PROF
    VAL --> ENG
    VIZ --> ENG
    QUAL --> ENG
    IMP --> ENG
```

## 3 · Core domain model (UML class diagram)

```mermaid
classDiagram
    direction LR

    class Dataset {
        <<dataclass>>
        +frame : pl.LazyFrame
        +name : str
        +source_path : Path
        +variable_labels : dict
        +value_labels : dict
        +columns : list~str~
        +schema : dict
        +head(n) DataFrame
        +collect() DataFrame
        +row_count() int
        +with_frame(frame) Dataset
    }

    class Command {
        <<abstract>>
        +type_name : ClassVar~str~
        +heavy : ClassVar~bool~
        +rebuilds : ClassVar~bool~
        +reorders : ClassVar~bool~
        +apply(Dataset) Dataset
        +describe() str
        +to_polars(var) str
        +to_pandas(var) str
        +params() dict
        +from_params(dict) Command
        +to_dict() dict
    }

    class HistoryEntry {
        <<dataclass>>
        +command : Command
        +result : Dataset
        +profile : DatasetProfile
        +change : ChangeSummary
    }

    class History {
        -_initial : Dataset
        -_entries : list~HistoryEntry~
        -_cursor : int
        +current : Dataset
        +apply(Command) Dataset
        +undo() Dataset
        +redo() Dataset
        +go_to(cursor) Dataset
        +rewrite(start, entries) Dataset
        +to_pipeline() list~dict~
        +replay(pipeline) Dataset
    }

    class Session {
        <<facade>>
        +settings : AppSettings
        +history : History
        +profile : DatasetProfile
        +assistant : Assistant
        +open_path(path) Dataset
        +save_project(path)
        +load_project(path) Loaded
        +apply_command(Command) Dataset
        +recompute_profile() DatasetProfile
        +undo() Dataset
        +redo() Dataset
    }

    class DatasetProfile {
        +overview : OverviewProfile
        +columns : list~ColumnProfile~
    }

    class Assistant {
        +ask(text, profile, history) AssistantReply
        +parse_reply(raw) AssistantReply
    }
    class ProposedCommand {
        +command : Command
        +rationale : str
        +risks : str
        +expected : str
    }

    Session *-- History
    Session --> DatasetProfile
    Session --> Assistant
    History o-- HistoryEntry
    HistoryEntry --> Command
    HistoryEntry --> Dataset
    Command ..> Dataset : produces new
    Assistant ..> ProposedCommand : parses into
    ProposedCommand --> Command

    Command <|-- CleanText
    Command <|-- HandleOutliers
    Command <|-- AIImpute
    Command <|-- TextClusterCommand
    Command <|-- GroupByAggregate
    Command <|-- FilterRows
    note for Command "31 concrete commands: commands · quality_commands · reshape_commands · survey_commands · impute_commands"
```

### The `Command` contract — one abstraction, five features

Every mutation implements the same four-method contract, and each method buys a whole feature:

| Method | What it powers |
|---|---|
| `apply(Dataset) → Dataset` | the actual transformation (immutable — returns a *new* dataset) |
| `describe() → str` | the History panel's human-readable audit trail |
| `to_polars()` / `to_pandas()` | one-click export of a runnable, reviewable cleaning script |
| `params()` / `from_params()` | YAML pipelines, replay on next year's data, and **AI proposals** |

Because `Dataset` is immutable, **undo needs no inverse operation** (no `unapply`, no memento of
diffs): `History` simply retains the dataset each step produced and moves a cursor. The AI is not a
special path either — `Assistant` deserialises the model's JSON into ordinary `Command` objects via
the same `command_from_dict()` registry the YAML loader uses, so an AI-proposed step is
indistinguishable from a clicked one once approved.

## 4 · The propose → approve → apply flow (UML sequence diagram)

The safety property — *the model can never mutate data* — is structural: `Assistant` returns
objects, and only a user gesture routes them into `History`.

```mermaid
sequenceDiagram
    autonumber
    actor U as Researcher
    participant P as AssistantPanel
    participant W as QThreadPool worker
    participant A as Assistant
    participant C as LLMClient
    participant L as Local LLM
    participant S as Session
    participant H as History
    participant D as Dataset

    U->>P: "normalise the city names"
    P->>W: run_worker(task)
    Note over P,W: GUI thread stays responsive
    W->>A: ask(text, profile, history)
    A->>A: build_system_prompt(profile)<br/>protocol + command catalogue
    A->>C: chat(messages)
    C->>L: POST /v1/chat/completions
    L-->>C: raw text (prose, or a fenced JSON block)
    C-->>A: content
    A->>A: parse_reply() → regex fence → json.loads
    A->>A: command_from_dict() per entry
    A-->>W: AssistantReply(message, [ProposedCommand])
    W-->>P: finished(reply)
    P->>U: ProposalCard — what · why · risks · expected
    Note over P,U: ⛔ nothing has touched the data yet
    U->>P: click Apply
    P->>W: command_approved(Command)
    W->>S: prepare(command)
    S->>D: command.apply(current) → new Dataset
    S-->>W: Prepared(result, profile, ChangeSummary)
    Note over W,H: a failure ends here — the history is untouched
    W-->>U: "312 values change, 14 become blank"
    U->>S: Apply → commit(prepared)
    S->>H: record(command, result, profile), drop redo, cursor++
    S-->>P: refresh panels
```

## 5 · Staying lazy on multi-GB data

Polars `LazyFrame`s mean most commands only extend a query plan; nothing materialises until a
preview or an export. The interesting case is the two features that *need* eager data — model-based
imputation and text clustering. Both use the same trick: **collect the minimum, merge back lazily.**

```mermaid
flowchart LR
    A["dataset.frame<br/>(LazyFrame, N rows)"] --> B["with_row_index('__dw_row_id')"]
    B --> C["select(target + features)<br/><b>only needed columns</b>"]
    C --> D["filter(target NOT NULL)<br/>.head(max_train_rows)<br/><b>capped context</b>"]
    C --> E["filter(target IS NULL)<br/><b>only rows to predict</b>"]
    D --> F["model.fit()"]
    E --> G["model.predict()"]
    F --> G
    G --> H["small pl.DataFrame<br/>(row_id, prediction)"]
    B --> I["left join on row_id<br/>+ coalesce(target, pred)"]
    H --> I
    I --> J["new LazyFrame<br/><b>other columns never materialised</b>"]
```

Related techniques worth noting:

- **Bounds as broadcast expressions.** IQR/Z-score outlier rules are pure Polars expressions
  (`col.quantile(0.25)`, `col.mean()`) rather than baked-in numbers, so a saved pipeline recomputes
  the thresholds against next year's data instead of applying last year's cut-offs.
- **Sampled profiling.** Exact aggregates (nulls, uniques, min/max/mean/median/quantiles) for *all*
  columns are gathered in a **single** `select` + `collect`; only examples, most-common values and
  the string-quality heuristics run on a bounded head sample.
- **Paged table view.** `PolarsTableModel` shows every row but loads them in pages of 500 on a worker
  thread and keeps only the most recently viewed ones; memory is flat regardless of file size.
- **DuckDB for SQL.** The filter bar and NL→SQL run against Arrow, read-only, with a statement
  guard rejecting anything but a single `SELECT`.

## 6 · Concurrency model

Qt's rule — *touch widgets only on the GUI thread* — is enforced by construction: workers are
`QRunnable`s that communicate exclusively via signals.

- `CallableWorker(fn)` runs any callable on the global `QThreadPool`; `run_worker()` keeps a strong
  reference until completion (otherwise the signals object can be collected mid-flight and Qt raises
  *"Signal source has been deleted"*).
- **Two phases.** `Session.prepare()` computes a step — result, profile and `ChangeSummary` — on the
  pool behind a `_busy` guard; `Session.commit()` records it on the GUI thread once the user agrees.
  Opening a file works the same way (`load()` → `adopt()`). A step that fails or is declined
  therefore leaves no trace, and `prepare_all()` gives saved pipelines all-or-nothing behaviour.
- **Revising a step** is the same thing for the History: `prepare_revision()` carries out the changed
  step and all later ones, and `commit_revision()` swaps them in. The old steps are kept, so the
  correction can be undone.
- **Cancelling.** Each step runs as a `progress.Task`. Code that takes long calls
  `progress.checkpoint()`, which reports how far it is and raises `Cancelled` once the user has given
  up. The window does not wait for that: a late result is dropped.
- `Command.heavy` marks steps that fit models or compute embeddings.
- `closeEvent` drains the pool so in-flight profiling can't emit into deleted widgets.

## 7 · Patterns & techniques

| Pattern | Where | Why it earns its place |
|---|---|---|
| **Command** (GoF) | `transform/` | one contract → undo/redo, audit trail, codegen, YAML pipelines, AI proposals |
| **Immutable value object** | `Dataset` (frozen dataclass) | makes undo trivial and eliminates aliasing bugs |
| **Registry / plugin** | `io/registry`, `@register_command` | a new format or operation is one decorated class; nothing else changes |
| **Strategy** | `ImputeBackend` (HGB · TabFM), outlier methods, chart kinds | swap algorithms without touching callers |
| **Facade** | `Session` | the single, testable seam between GUI and domain |
| **Abstract factory** | `command_from_dict()` | rebuilds pipelines and AI proposals through one path |
| **Lazy import** | plotnine, TabFM, sentence-transformers, pyreadstat | heavy/optional deps never slow startup or break a minimal install |
| **Propose–confirm** | `Assistant` → `ProposedCommand` → UI | model output is data, not action — auditability by construction |

## 8 · Dependency inventory

| Layer | Packages | Role |
|---|---|---|
| Data engine | `polars` · `duckdb` · `pyarrow` | lazy/streaming frames, SQL over Arrow, zero-copy interchange |
| Bridge | `pandas` | only where third-party libs demand it (sklearn input, pyreadstat IO) |
| IO | `fastexcel` (calamine) · `openpyxl` · `pyreadstat` · `pyreadr` *(opt)* | Excel read/write; SPSS/Stata **with variable & value labels**; R data |
| Quality / ML | `scikit-learn` (IsolationForest, HistGradientBoosting) · `rapidfuzz` | outliers, model-based imputation, fuzzy variant clustering |
| Text | `sentence-transformers` · `umap-learn` · `hdbscan` (+ `torch`) | embed → reduce → density-cluster open-ended answers |
| Foundation model | [`tabfm`](https://github.com/google-research/tabfm) (direct git ref, `[pytorch]`) | zero-shot in-context tabular imputation; reuses the bundled torch |
| Charts | `plotnine` · `matplotlib` · `mizani` | grammar-of-graphics, APA theme, PNG/PDF/SVG/**PGF** export |
| LLM | `openai` (pointed at loopback) · `httpx` | OpenAI-compatible client for `llama-server`, LM Studio, Ollama, vLLM |
| Config / contracts | `pydantic` · `pydantic-settings` · `PyYAML` | typed settings, YAML pipelines & validation schemas |
| GUI | `PySide6` (+ `QtSvg`) | widgets, QSS theming, SVG brand mark, offscreen testing |
| Build / test | `pytest` · `pyinstaller` · `Pillow` | headless suite, one-file `.exe`, icon generation |

## 9 · Extension points

- **New file format** — subclass `DatasetReader`/`DatasetWriter`, decorate with
  `@register_reader`/`@register_writer`. The file dialog, Session, and Save-As pick it up
  automatically.
- **New transformation** — subclass `Command`, implement the four methods, decorate with
  `@register_command`, and add one line to the assistant's catalogue in `llm/prompts.py` to make it
  AI-addressable.
- **New imputation backend** — subclass `ImputeBackend` with `fit`/`predict`/`is_available` and add
  it to `_BACKENDS`; the UI's backend combo and availability greying-out are automatic.
- **New theme** — add a `Palette` to `ui/theme.py`; the entire QSS is generated from it and appears
  in **View → Theme**.
- **New language** — drop a `locales/<lang>.json`; missing keys fall back to English, so partial
  translations are safe.
