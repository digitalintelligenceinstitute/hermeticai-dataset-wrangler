# Usability roadmap

Fifteen proposals for making HermeticAI · Dataset Wrangler easier to use were written down on
27 December 2026. All of them have been carried out since. This page says what came of them, what was
left out, and what would be worth doing next, so that a later work session can go on from here.

The proposals came from using the app in Turkish in a 1366 × 690 window and from reading the code. No
real user was watched, neither before nor after. **One hour with a researcher who has never seen the
app is therefore the most useful next step**, before anything below is built.

## What was done

| # | Proposal | Result |
|---|---|---|
| 1 | A start screen instead of empty panels | Open a file, one of the last five, or the sample survey; files can be dropped on the window at any time |
| 2 | Cancel long steps and show progress | A strip under the table with the step, how far it is, the time and **Cancel** |
| 3 | Apply all proposals of an answer at once | Numbered cards and **Apply all**, with one preview, all or none |
| 4 | Show that the assistant is working | The answer appears while it is written; an empty conversation offers questions that fit the data |
| 5 | Filter without knowing SQL | **Choose…** puts a condition together from lists; the filter box completes column names and says which word is the problem |
| 6 | Find a column in a wide table | **Ctrl+F**, a click in the Profile, and ▾ in each heading |
| 7 | Everyday words for types and headings | Type names in words, Turkish names for the codebook and pivot entries |
| 8 | Say "open a file first" where that is the problem | Done, and what needs data is disabled until there is some |
| 9 | Continue yesterday's work | **File → Save work** writes a `.hermetic` file; see the decisions below |
| 10 | Look at, change and remove earlier steps | Three buttons in the History panel; the later steps run again, all or none, and the correction can be undone |
| 11 | Translate the codebook | Its language is chosen in the codebook window |
| 12 | A visible tick in checkboxes | Done; text colours reach 4.5 : 1 in both themes (`tests/test_theme.py`) |
| 13 | Name new columns before they are made | Done for coding, reversing, encoding and theme clustering; old YAML files still give the old names |
| 14 | Keep numbers numeric when values are replaced | The type stays if every new value fits it |
| 15 | Show and free the memory of loaded models | Named in the status bar with **Free memory**; TabFM leaves the memory by itself after ten minutes |

## Decisions worth knowing

- **A work file does not contain the data.** It points to it by a relative path, so personal data stays
  in one place and no user name travels with the file. It does contain what was typed or chosen for the
  steps and rules, such as the spellings that were merged.
- **A changed source is used, not refused.** The steps run on the data as it is now, and the user is
  told. If a step no longer fits, the steps before it are carried out; the others stay in the work file
  until it is saved again.
- **Saving the data does not save the work** while a work file is open: the window still counts as
  unsaved, because the file does not have the latest steps.
- **Cancel does not wait.** Code that cannot be interrupted finishes unseen, and its result is dropped.

## Left out

- The conversation with the assistant and the settings of a chart are not kept in the work file.
- The columns and functions of a grouping, and the range of a normalisation, cannot be changed in the
  History (`core/transform/fields.py` describes the settings that can). Take the step out and add it
  again.
- The **Visualization** tab was not reviewed.

## Still untested

- With real users.
- The `.exe` build described in `packaging/`: PyInstaller was not installed. Check that the sample
  survey opens, and that `llama-server` is found and stopped from the frozen app as well.
- Running a model from inside the app on macOS and Linux, on a computer without an NVIDIA card, and with
  a `llama-server` that did not come with LM Studio.
- Screen readers and use without a mouse.

## Working on this code

- `core/` never imports Qt; the window talks to it through `ui/session.py`. Every change to the data is a
  `Command` with `apply`, `to_polars`, `to_pandas` and `params`; `tests/test_codegen_equivalence.py`
  checks that the exported scripts give the same data as the app.
- A new command, or a new setting of one, needs an entry in `core/transform/fields.py` and a `param.*`
  text; `tests/test_ui_revise.py` says what is missing.
- Every text on the screen comes from `tr("key")` with the key in **both** `locales/en.json` and
  `locales/tr.json`. `tests/test_i18n.py` finds missing keys, menu paths in the guide that do not
  exist, and semicolons or long dashes in Turkish texts.
- Code and comments are in English. The app is used in Turkish: try new screens in both languages and in
  a window of 1366 × 690.
- `QT_QPA_PLATFORM=offscreen` runs the real window without a screen; `widget.grab().save("x.png")` takes a
  picture to look at.
- `pytest` runs everything without needing a model or a network connection.
- Update the README and `ui/dialogs/guide_dialog.py` together with what they describe.
