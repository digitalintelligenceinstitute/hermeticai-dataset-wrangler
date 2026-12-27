# Usability roadmap

Proposals for making HermeticAI · Dataset Wrangler easier to use, written on 27 December 2026 so that
a later work session can pick them up without any other background. None of them has been started.

They come from using the app in Turkish in a 1366 × 690 window with `sample_data/customer_survey.csv`
and a 60-row survey, and from reading the code. No real user was watched, so the order is a judgement;
one hour with a researcher who has never seen the app may well change it. The **Visualization**
tab was not reviewed.

## Suggested order

| # | Proposal | Benefit | Size |
|---|---|---|---|
| 1 | [A start screen instead of empty panels](#1-a-start-screen-instead-of-empty-panels) | high | M |
| 2 | [Cancel long steps and show progress](#2-cancel-long-steps-and-show-progress) | high | M |
| 3 | [Apply all proposals of an answer at once](#3-apply-all-proposals-of-an-answer-at-once) | high | S |
| 4 | [Show that the assistant is working](#4-show-that-the-assistant-is-working) | high | S |
| 5 | [Filter without knowing SQL](#5-filter-without-knowing-sql) | high | M |
| 6 | [Find a column in a wide table](#6-find-a-column-in-a-wide-table) | high | M |
| 7 | [Everyday words for types and headings](#7-everyday-words-for-types-and-headings) | medium | S |
| 8 | [Say "open a file first" where that is the problem](#8-say-open-a-file-first-where-that-is-the-problem) | medium | S |
| 9 | [Continue yesterday's work](#9-continue-yesterdays-work) | high | L |
| 10 | [Look at, change and remove earlier steps](#10-look-at-change-and-remove-earlier-steps) | medium | L |
| 11 | [Translate the codebook](#11-translate-the-codebook) | medium | S |
| 12 | [A visible tick in checkboxes](#12-a-visible-tick-in-checkboxes) | medium | S |
| 13 | [Name new columns before they are made](#13-name-new-columns-before-they-are-made) | low | S |
| 14 | [Keep numbers numeric when values are replaced](#14-keep-numbers-numeric-when-values-are-replaced) | medium | S |
| 15 | [Show and free the memory of loaded models](#15-show-and-free-the-memory-of-loaded-models) | low | S |

Size: S = one place in the code, M = several files, L = needs a design first. Items 3, 4, 7, 8, 11, 12
and 14 are independent of each other and make a good first round.

## The proposals

### 1. A start screen instead of empty panels

- **Now:** The app opens with an empty table, empty column lists and buttons that do nothing yet. The
  only way in is **File → Open**. Files cannot be dropped on the window, and there is no list of
  recent files.
- **Proposal:** While nothing is open, show one page in the middle: *Open a file*, the last five files,
  *Try the sample survey*, and "or drop a file here". Accept dropped files at any time. Disable the
  quality tools until there is data.
- **Where:** `ui/main_window.py` (central widget, `_load_file`), `core/config/settings.py` (recent files
  next to `last_directory`). `sample_data/` is not part of the package yet, so it must be shipped with
  it and added to `packaging/dataset_wrangler.spec`.
- **Done when:** a new user gets from starting the app to seeing data with one click or one drop; a
  recent file that no longer exists is named and removed from the list.

### 2. Cancel long steps and show progress

- **Now:** A step such as TabFM or theme clustering runs with a wait cursor and one line in the status
  bar. It cannot be stopped, and nothing says how long it takes. Filling 61 values with TabFM took 33 s
  including loading; 3,000 values from 1,000 rows take well over a minute. A first download of 6.6 GB
  shows no progress either.
- **Proposal:** A strip under the table with the name of the step, the elapsed time and **Cancel**. Add a
  percentage where one is known (downloads; TabFM if rows are predicted in portions). Cancelling leaves
  the data as it was; `Session.prepare_all` already changes nothing until `commit`.
- **Where:** `MainWindow._run` and `_set_busy`; a `cancelled` callback as in `LLMClient.chat`, passed to
  `prepare_all` and checked between steps and between portions; `core/impute/backends.py`,
  `core/quality/text_clustering.py`, `core/downloads.py`.
- **Done when:** Cancel returns control within a second and the History is unchanged; code that cannot be
  interrupted finishes unseen in the background and its result is dropped.

### 3. Apply all proposals of an answer at once

- **Now:** "Compute the scale score" is answered with three cards (99 = missing, reverse m3, score).
  Each has to be applied and confirmed by itself, in the right order; nothing says that they belong
  together.
- **Proposal:** Number the cards of one answer and add **Apply all (3)** above them, with a single
  preview of all steps.
- **Where:** `ui/panels/assistant_panel.py` (`_on_reply`, `report`); `MainWindow._try_steps` already takes
  a list and `ChangeDialog` already shows several steps.
- **Done when:** the scale request needs two clicks, and one step that fails leaves the data unchanged.

### 4. Show that the assistant is working

- **Now:** The panel says "Thinking…" once and then stays still for 2 to 30 seconds. An empty panel gives
  no idea of what can be asked.
- **Proposal:** Count the seconds, and show the text of an answer as it arrives (a proposal in JSON
  stays hidden behind "Preparing a proposal…"). In an empty conversation offer three or four clickable
  examples that fit the open data, e.g. "Which column has the most missing values?".
- **Where:** `LLMClient.chat` already reads the answer in pieces and needs an `on_text` callback;
  `core/llm/replies.py` has `looks_like_json`; `ui/panels/assistant_panel.py`.
- **Done when:** something on the panel moves at least once a second until the answer is there.

### 5. Filter without knowing SQL

- **Now:** The filter box expects an SQL condition. A column name with a space fails with
  `sql parser error: Expected: end of statement` unless it is put in double quotes, which nothing
  mentions.
- **Proposal:** A small builder beside the box: column, comparison in words ("is", "is at least", "is
  blank"), and a value, chosen from a list for categories. It writes the condition into the box, so the
  SQL way stays available and can be learned from it. Complete column names while typing, with quotes
  where needed. If the condition cannot be read, say which word is the problem and give an example.
- **Where:** `ui/main_window.py` (`_filter_input`), `quoted` in `ui/column_menu.py`, the messages in
  `core/errors.py`.
- **Done when:** "women over 30" can be filtered without typing SQL, also when the columns are called
  `Cinsiyet (K/E)` and `Yaş`.

### 6. Find a column in a wide table

- **Now:** Five of fifteen columns fit on a laptop. Headings are cut off on both sides (`espondent_ic`),
  the full name is not shown on hover, there is no search, and a click on a row of the Profile does
  nothing. Surveys often have hundreds of columns. Rename, change type, sort and fill are only on the
  right-click menu of a heading, which nothing on the screen points to.
- **Proposal:** `Ctrl+F` jumps to a column by part of its name. A click in the Profile scrolls the table
  to that column. Show the whole name and type as a tooltip, cut long names at the end only, and put a
  small ▾ into each heading that opens the menu.
- **Where:** `ui/models/dataframe_model.py` (`headerData`, tooltip role), `ui/panels/profile_panel.py`,
  `MainWindow._show_column_menu`.
- **Done when:** in a table with 300 columns, `q214` is on the screen within three seconds.

### 7. Everyday words for types and headings

- **Now:** The table and the Profile show `Int64`, `Float64` and `String`; the Profile adds a second
  column with the meaning ("whole number"). In Turkish, "Codebook", "Pivot" and "Unpivot" are English,
  the Profile heading "anlam" and the notes "tek değerli" and "boş" start in lower case, and numbers mix
  a decimal point (`54.8 KB`) with a decimal comma (`90,00 %`).
- **Proposal:** Use `type_term()` from `core/i18n` everywhere and keep the technical name in the tooltip.
  Merge the two Profile columns. Use "Kod kitabı", "Satırları sütunlara çevir" and "Sütunları satırlara
  çevir". Decide on one decimal sign for Turkish: `grouped()` explains why the statistics have a point
  today.
- **Where:** `ui/models/dataframe_model.py`, `ui/panels/profile_panel.py`, `locales/tr.json`,
  `core/i18n/translator.py`.
- **Done when:** no Polars type name is visible in the main window without hovering.

### 8. Say "open a file first" where that is the problem

- **Now:** Without data, the Profile, the codebook and the validation window say "No operations
  yet" (`history.empty`), the text of the empty History.
- **Proposal:** Use `assistant.no_dataset` ("Open a dataset first."), or disable the menu entries.
- **Where:** `ui/panels/profile_panel.py`, `ui/dialogs/codebook_dialog.py`,
  `ui/dialogs/validation_dialog.py`, and three message boxes in `ui/main_window.py`.
- **Done when:** `history.empty` is only used by `ui/panels/history_panel.py`.

### 9. Continue yesterday's work

- **Now:** Data and steps are saved separately (**Save as**, **Export steps**). To go on the next day with
  undo still working, one has to open the original file and apply the exported YAML. The conversation
  with the assistant, chart settings and validation rules are lost or saved elsewhere.
- **Proposal:** A project file that points to the source file and contains the steps, the validation
  rules and the variable labels, with **Save** (`Ctrl+S`) and a place in the list of recent files. Warn
  if the source file has changed since. Decide first whether the data itself is stored; pointing to it
  keeps the file small and personal data in one place.
- **Where:** `core/history/`, `ui/session.py` (`_saved_steps`, `has_unsaved_steps`).
- **Done when:** closing and reopening brings back the same table, History and undo.

### 10. Look at, change and remove earlier steps

- **Now:** The History is a list with Undo and Redo. To correct step 2 of 8, one undoes seven steps and
  does six of them again.
- **Proposal:** For each step: what it changed (the `ChangeSummary` shown before applying), *go to this
  point*, *change…*, *remove*. After a change the later steps run again; if one no longer fits, the user
  sees which one, and nothing is changed.
- **Where:** `ui/panels/history_panel.py`, `core/history/history.py`; `Session.prepare_all` already runs a
  list of steps, all or nothing.
- **Done when:** the threshold of an old filter can be changed without doing the later steps again.

### 11. Translate the codebook

- **Now:** The headings of the generated codebook ("Rows", "Missing", "Level", "Unique") are English even
  if the app and the descriptions are Turkish.
- **Proposal:** Take them from the locale files, and offer the language of the document separately from the
  language of the app: a Turkish team may publish in English.
- **Where:** `core/codebook/render.py` (Markdown, HTML and the APA text), `ui/dialogs/codebook_dialog.py`.
- **Done when:** a Turkish codebook contains no English word except names from the data.

### 12. A visible tick in checkboxes

- **Now:** A ticked box is only a filled amber square, which can be read as "partly selected".
- **Proposal:** Draw a tick. Check the contrast of small coloured text at the same time, such as the red
  missing percentages on black; WCAG asks for at least 4.5 : 1.
- **Where:** the two `::indicator:checked` rules in `ui/theme.py` (an SVG in `ui/assets/`).
- **Done when:** the state is clear in a black-and-white screenshot of both themes.

### 13. Name new columns before they are made

- **Now:** New columns get fixed names such as `yorum_cluster_id`, `yorum_cluster_label` or `m3_r`.
- **Proposal:** Show the name in the form, already filled in and editable, with a default in the user's
  language (`yorum_tema`). Saved steps must keep producing the old names.
- **Where:** `TextClusterCommand` in `core/transform/commands.py` (a new optional parameter; the exported
  Polars and pandas code has to use it too), `suffix` in `core/transform/survey_commands.py`.
- **Done when:** a YAML file saved today still gives the same columns.

### 14. Keep numbers numeric when values are replaced

- **Now:** Replacing values in a number column turns the whole column into text without a word:
  `RemapValues("yaş", {"1": "9"})` returns `String`. Averages and scales then no longer work.
- **Proposal:** Go back to the original type if every new value fits it; otherwise say in the preview that
  the column becomes text.
- **Where:** `RemapValues.apply`, `to_polars` and `to_pandas` in `core/transform/quality_commands.py`.
- **Done when:** the example above stays a whole number, in the app and in both exported scripts.

### 15. Show and free the memory of loaded models

- **Now:** A chat model run by the app frees its memory after ten minutes without a question
  (`_IDLE_SECONDS` in `core/llm/local_engine.py`). TabFM keeps about 7 GB until the app is closed
  (`_load_tabfm_weights` in `core/impute/backends.py`).
- **Proposal:** Name the loaded models in the status bar, with *Free memory*. Release TabFM after a while
  without use; loading it again takes about 10 s.
- **Done when:** an hour after the last use, the app is back to its normal memory use.

## Still untested

- The `.exe` build described in `packaging/`: PyInstaller was not installed. Check that `llama-server` is
  found and stopped from the frozen app as well.
- Running a model from inside the app on macOS and Linux, on a computer without an NVIDIA card, and with
  a `llama-server` that did not come with LM Studio.
- Screen readers and use without a mouse.

## Working on this code

- `core/` never imports Qt; the window talks to it through `ui/session.py`. Every change to the data is a
  `Command` with `apply`, `to_polars`, `to_pandas` and `params`; `tests/test_codegen_equivalence.py`
  checks that the exported scripts give the same data as the app.
- Every text on the screen comes from `tr("key")` with the key in **both** `locales/en.json` and
  `locales/tr.json`. `tests/test_i18n.py` finds missing keys, and menu paths in the guide that do not
  exist.
- Code and comments are in English. The app is used in Turkish: try new screens in both languages and in
  a window of 1366 × 690.
- `QT_QPA_PLATFORM=offscreen` runs the real window without a screen; `widget.grab().save("x.png")` takes a
  picture to look at.
- `pytest` runs everything in about a minute, without needing a model or a network connection.
- Update the README and `ui/dialogs/guide_dialog.py` together with what they describe.
