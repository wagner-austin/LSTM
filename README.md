# Language Model Loss Captures Mutual Intelligibility in Turkic Languages

**The claim: how surprised a language model is by another language predicts how
well humans understand it.** Mutual intelligibility is normally measured with
human listener studies, which are expensive and hard to scale. This measures it
with cross-entropy loss instead.

The headline experiment is **zero-shot**: train one character-level LSTM per
language on only its own language, then measure how surprised each model is by
every other language's IPA-transcribed perception text. Less surprise = more
mutually predictable. A transfer-learning track (pretrain, then fine-tune) is
also supported.

Finnish is the control — Uralic, not Turkic — and appears as both listener and
target, so a genuine Turkic intelligibility gradient has to separate itself from
an unrelated language scoring the same way.

## Which corpus

**[`CORPORA.md`](CORPORA.md) — read before training, evaluating, or citing a
number.** Seven generations of cleaned corpora are documented there and the
directory names alone do not say which is current. The current clean,
end-to-end provenance-verified generation is
**`rebuild_2026-12/corpora_clean_v7/`** (built 2026-12-12 with
`turkic_transliteration` rules at `v0.5.13` commit `d38b21bc` and cleaner
inventory fix at `3c0d07c9` / tested HEAD `9fda6bcc`, 8 languages: 6 Turkic +
Finnish + Russian). No LSTM checkpoints or evaluation
matrices have been retrained on `v7` yet; always cite numbers from the arm that
produced them (`v5`, `v6`, `v3`, or `2026-02`), never from a newer corpus whose
models have not been trained.

## Paper

**Language Model Loss Captures Mutual Intelligibility Gradients in Turkic Languages**

Moldir Baidildinova, Shiva Upadhye, Austin Wagner (UC Irvine)

Accepted at two conferences, both held at MIT:

- **[HSP 2026](https://hsp2026.org/)** — 39th Annual Conference on Human Sentence
  Processing
- **[Tu+11](https://turkicworkshop.github.io/tu11/)** — 11th Workshop on Turkic
  and Languages in Contact with Turkic

Being extended with a transformer comparison and a human-subjects validation
study.

## Setup

```bash
poetry install --with dev          # dev extras add pytest, mypy, ruff
```

Run all checks (guards, lint, type-check, tests at 100% statement+branch coverage):

```bash
make check
make lint    # guard.py + Ruff + Mypy over src, tests, scripts
make test    # pytest -n auto with branch coverage over src + scripts
```

## Languages

Eight languages have cleaned training corpora (`rebuild_2026-12/corpora_clean_v7/`);
seven of them (the six Turkic languages plus Finnish) have parallel perception
evaluation passages (`data/perception_clean/`). Russian is a non-Turkic contact
training control with no human perception passages and therefore no row/column in
the 7×7 perception evaluation matrix.

| Code | Language    | Role / Branch                                           | Training | Perception eval |
|------|-------------|---------------------------------------------------------|----------|-----------------|
| `tr` | Turkish     | Oghuz                                                   | Yes      | Yes (20 passages) |
| `az` | Azerbaijani | Oghuz                                                   | Yes      | Yes (20 passages) |
| `kk` | Kazakh      | Kipchak                                                 | Yes      | Yes (20 passages) |
| `ky` | Kyrgyz      | Kipchak                                                 | Yes      | Yes (20 passages) |
| `uz` | Uzbek       | Karluk                                                  | Yes      | Yes (19 passages) |
| `ug` | Uyghur      | Karluk                                                  | Yes      | Yes (20 passages) |
| `fi` | Finnish     | Uralic control (listener and target as of 2026-06-30)   | Yes      | Yes (20 passages) |
| `ru` | Russian     | Slavic contact control (added 2026-09-03)               | Yes      | No              |

## Data Layout

| Path | Contents |
|------|----------|
| `rebuild_2026-12/orthographic_v7/{lang}.txt` + `.manifest.json` | OSCAR-2301 `lid218e` ($\ge 0.95$) filtered downloads (`.txt` gitignored; manifests tracked) |
| `rebuild_2026-12/corpora_raw_v7/oscar_{lang}_ipa.txt` + `.manifest.json` | Raw IPA outputs + `TransliterationRecord` sidecars from `turkic-translit 0.5.13` (`.txt` gitignored; manifests tracked) |
| `rebuild_2026-12/corpora_clean_v7/oscar_{lang}_ipa.txt` + `cleaning_manifest.json` | Current cleaned training corpora (`11,553,129`–`11,658,775` chars under the `11,658,775` Uzbek ceiling; `.txt` gitignored; manifest + `SHA256SUMS.txt` tracked) |
| `data/perception_sources/source_{az,kk,ky,tr,ug,uz}.txt` + `*.docx` | Canonical orthographic sources for the six Turkic perception passage sets |
| `data/perception/perception_fi_source.txt` | Canonical orthographic source for Finnish (native-speaker reviewed 2026-08-12) |
| `data/perception/perception_{lang}.txt` | Raw IPA perception snippets regenerated structure-verbatim with `turkic-translit 0.5.13` (see `data/perception/manifest.json`) |
| `data/perception_clean/perception_{lang}.txt` | Symbol-harmonized perception snippets (`turkic-clean-corpus --harmonize-dir`) — what eval reads |
| `data/training_letter_rates.json` | Committed letter-rate profile over the seven perception languages' `corpora_clean_v7` corpora (checked by `scripts.letter_rates --check` and `tests/test_train_eval_consistency.py`) |
| — (symbol map & folds) | Ship inside `turkic-translit` as package data; each row cited. One copy, no fork here |
| `data/assimilation.csv` | Generated OOV substitution table (nearest-sound per listener) |
| `results/` | Historical arm eval CSVs (`zero_shot_excess_ce_*.csv`, `v3_full_skip.csv`, `v5_full_skip.csv`, `v6_full_skip.csv`) + `human_mean_ratings.csv` + `validity_report.json` |

For `v7` (`rebuild_2026-12/corpora_clean_v7/`), OSCAR-2301 text is `lid218e`-filtered
at $p \ge 0.95$ (10,000 lines per language; Uzbek exhausts the stream at 7,708),
deterministically transliterated to broad IPA with `turkic-translit 0.5.13`, cleaned
to each language's harmonized emitted inventory (stripping foreign tokens, digits,
and punctuation to spaces), and truncated on whole-line boundaries to a shared
ceiling of **11,658,775 characters** (set by Uzbek; per-language `chars_written`
range from `11,553,129` for `tr` to `11,658,775` for `uz`). Cleaning yields
**29–40 distinct characters per language** (30–41 vocabulary symbols including
`<unk>`). `char_lstm/train.py` reads the first **10,000,000 codepoints** of each
cleaned corpus (all 8 files exceed 10M) and splits by character offset into
70/15/15 (7M train / 1.5M val / 1.5M test).

**Perception snippet punctuation policy:** `turkic-clean-corpus --harmonize-dir`
applies only `symbol_map.csv` to `data/perception/` → `data/perception_clean/` and
intentionally retains standard prose punctuation (`.`, `,`, `?`, `!`, `-`, `:`, `;`,
`–`), whereas training cleaning strips punctuation to spaces. Zero stray orthographic
quote/apostrophe/format artifacts (`U+02BB`, `U+2018`, `U+2019`, `U+00AD`) remain.
Under `--oov-mode skip`, characters outside the shared attested listener vocabularies
(including prose punctuation) are excluded as scored next-character targets, though
they still enter model context as `<unk>`.

Note: `perception_uz.txt` has 19 sections, not 20 — TEXT 2 passage 5 was
excluded at source (audio removed for speaker disfluency). See
`data/perception/manifest.json`. Do not reconstruct it.

## Pipeline

Pass explicit, generation-matched `--corpus-dir` and `--checkpoint-dir` paths so
training, assimilation, and evaluation read the same corpus generation (CLI and
`Makefile` defaults point at `rebuild_2026-12/corpora_clean_v7` and
`checkpoints_v7`):

```bash
# 1. Build v7 corpora with turkic_transliteration@9fda6bcc (requires HF_TOKEN for OSCAR-2301)
#    Install pinned engine+cleaner commit (plain PyPI 0.5.13 predates the 3c0d07c9 fi escape fix):
#    pip install "git+https://github.com/wagner-austin/turkic_transliteration.git@9fda6bcccd5720483772e05c7c6f6cdd7b13c2fc"
#    Download (example for kk; repeat for az:azj fi:fin kk:kaz ky:kir ru:rus tr:tur ug:uig uz:uzn):
turkic-download-corpus download --source oscar-2301 --lang kk \
    --out rebuild_2026-12/orthographic_v7/kk.txt --max-lines 10000 \
    --filter-langid kaz --lid-model lid218e --lid-threshold 0.95
#    Transliterate (writes mandatory TransliterationRecord .manifest.json sidecar):
turkic-translit translit --lang kk \
    --in rebuild_2026-12/orthographic_v7/kk.txt \
    --out-ipa rebuild_2026-12/corpora_raw_v7/oscar_kk_ipa.txt
#    Clean & equalize all 8 together, and harmonize perception snippets:
turkic-clean-corpus --input-dir rebuild_2026-12/corpora_raw_v7 \
    --output-dir rebuild_2026-12/corpora_clean_v7
turkic-clean-corpus --harmonize-dir data/perception \
    --harmonize-output-dir data/perception_clean --pattern "perception_??.txt"

# 2. Verify committed letter-rate profile matches the cleaned corpora
poetry run python -m scripts.letter_rates \
    --corpus-dir rebuild_2026-12/corpora_clean_v7 --check

# 3. Train the 7 perception-matrix base models into checkpoints_v7/
#    (Keep ru_best.pt in a separate directory such as checkpoints_v7_ru/ when
#    running the standard 7x7 matrix: scripts/zero_shot_eval.py loads every
#    available checkpoint in --checkpoint-dir and intersects all loaded listeners
#    in skip mode; placing ru_best.pt alongside the 7 produces an optional 8x7
#    listener-by-target matrix with Russian included in the shared skip mask.)
for lang in tr az kk ky uz ug fi; do
    poetry run python -m char_lstm.train --lang "$lang" \
        --corpus-dir rebuild_2026-12/corpora_clean_v7 \
        --checkpoint-dir checkpoints_v7
done
# Optional Russian contact-control base (kept separate for 7x7 eval):
poetry run python -m char_lstm.train --lang ru \
    --corpus-dir rebuild_2026-12/corpora_clean_v7 \
    --checkpoint-dir checkpoints_v7_ru

# 4. Generate the OOV assimilation table from the trained vocabs + snippets
poetry run python -m scripts.build_assimilation \
    --checkpoint-dir checkpoints_v7 --snippet-dir data/perception_clean

# 5. Zero-shot eval, one CSV per OOV mode (skip is the headline metric)
poetry run python -m scripts.zero_shot_eval --oov-mode skip \
    --corpus-dir rebuild_2026-12/corpora_clean_v7 \
    --checkpoint-dir checkpoints_v7 --snippet-dir data/perception_clean \
    --output-csv results/v7_full_skip.csv
poetry run python -m scripts.zero_shot_eval --oov-mode unk \
    --corpus-dir rebuild_2026-12/corpora_clean_v7 \
    --checkpoint-dir checkpoints_v7 --snippet-dir data/perception_clean \
    --output-csv results/v7_full_unk.csv
poetry run python -m scripts.zero_shot_eval --oov-mode assimilate \
    --corpus-dir rebuild_2026-12/corpora_clean_v7 \
    --checkpoint-dir checkpoints_v7 --snippet-dir data/perception_clean \
    --output-csv results/v7_full_assimilate.csv

# 6. Character-trigram baseline & validity battery
poetry run python -m scripts.ngram_baseline \
    --corpus-dir rebuild_2026-12/corpora_clean_v7 \
    --checkpoint-dir checkpoints_v7
poetry run python -m scripts.validate_method \
    --corpus-dir rebuild_2026-12/corpora_clean_v7 \
    --checkpoint-dir checkpoints_v7 --snippet-dir data/perception_clean
```

### OOV modes (`--oov-mode`)

When a listener model meets a sound absent from its own vocabulary:

- `skip` — score only positions whose next character is both in **every**
  loaded listener model's vocabulary and attested at least `MIN_ATTESTED = 100`
  times in every listener's training corpus (`scripts/zero_shot_eval.py`), so
  all listeners are scored on identical target positions for a given text.
  (Because attestation depends on the `MIN_ATTESTED` threshold and couples
  across the loaded listener set, changing the listener roster or threshold
  changes the shared mask; unattested tokens such as prose punctuation still
  enter input context as `<unk>`.) This is the headline metric.
- `unk` — score every position, mapping unseen characters to `<unk>`.
- `assimilate` — replace each unseen character with its nearest in-vocabulary
  segment (`data/assimilation.csv`) before scoring.

### Transfer-learning track

The base+fine-tune experiments (`make train`, or `train-1` … `train-7`)
pretrain on one language and fine-tune on each other with `--freeze-embed`.
Not required for the zero-shot result.

One target per donor language — the number selects which language is pretrained
on first, then fine-tuned into the other six:

| Target | Donor | Target | Donor | Target | Donor |
|--------|-------|--------|-------|--------|-------|
| `train-1` | `tr` | `train-4` | `ky` | `train-7` | `fi` |
| `train-2` | `az` | `train-5` | `uz` | | |
| `train-3` | `kk` | `train-6` | `ug` | | |

Each fine-tune reads `checkpoints/<donor>_best.pt`, so the donor's own base run
has to have finished first — `make train-bases` covers that for all seven.

## Reading the results

`results/zero_shot_excess_ce_skip.csv`, one row per (listener, text) pair:

| column | meaning |
|--------|---------|
| `listener_language` | model doing the scoring |
| `text_language` | language of the scored text |
| `scoring_mode` | OOV mode used |
| `cross_entropy` | listener model's surprise on the text (lower = more predictable) |
| `native_cross_entropy` | the text's own model's surprise on the same positions (baseline) |
| `excess_cross_entropy` | `cross_entropy − native_cross_entropy` — **the distance** (passage difficulty removed) |
| `excess_confidence_interval_low` / `_high` | 95% paired-bootstrap CI for the distance |
| `fraction_of_positions_scored` | share of positions scored (identical for all listeners of a given text) |
| `number_of_positions_scored` | that share as a count |

Symmetrizing each unordered pair (averaging both directions) recovers the three
within-branch sibling pairs (`az–tr`, `kk–ky`, `ug–uz`) as the three smallest
off-diagonal distances across the published matrices. Directional rows can
differ in rank (for example, in the historical July `zero_shot_excess_ce_skip.csv`,
directional `tr→kk` at `1.42` sits ahead of `uz→ug` at `1.50`), so always
distinguish directional rankings from symmetrized pair distances and name the
corpus arm (`results/v5_full_skip.csv`, `results/v6_full_skip.csv`, etc.).

Whether two distances differ is a question about their **difference**, and it
is read from a file that puts an interval on the difference, never from
whether the two rows' own intervals overlap:

- **Two listeners on one text** — `<stem>_listeners.csv`, one row per text and
  pair of foreign listeners. Both listeners were scored on the same sections
  and positions of that text against the same native baseline, so the test is
  a shared-index paired bootstrap (`bootstrap_listener_difference` in
  `scripts/zero_shot_bootstrap.py`): every resample draws one list of section
  indices and applies it to both listeners, passage difficulty cancels, and
  `paired_interval_excludes_zero` is the verdict.
- **One pair read in each direction** — `<stem>_asymmetry.csv`. The two
  directions read different texts, so their sections are resampled
  independently (`bootstrap_asymmetry`); `interval_excludes_zero` is the
  verdict.

`<stem>_section_scores.json` holds the per-section scores every interval was
pooled from, so a later question can be asked of the same numbers without
re-scoring.

**Correction, 2026-10-06.** Until this date this section said "two distances
differ reliably only when their confidence intervals don't overlap", which is
the test the code's own `bootstrap_asymmetry` docstring calls wrong. Its error
runs one way: intervals that do not overlap do imply a difference, but
overlapping ones imply nothing, and for two listeners on one text the rule
also discards the pairing that cancels passage difficulty. So it can only fail
to detect a difference, never invent one. Re-decided with the paired test on
the published matrix's own section scores
(`results/zero_shot_excess_ce_skip_section_scores.json`, which
`python -m scripts.compare_listeners` re-pools into
`results/zero_shot_excess_ce_skip.csv` byte for byte before it tests
anything), **20 of the 105 listener comparisons change verdict**: the overlap
rule separated 69, the paired test separates 89, all 20 changes go from
"unresolved" to "differ", and none of the 69 is reversed. By text: az 1, fi 4,
kk 3, ky 3, tr 5, ug 3, uz 1. On the Kazakh text, of the six comparisons the
rule left unresolved, az–fi, az–tr and az–uz now differ and fi–ug, fi–uz and
ug–uz still do not. The headline ordering ky→kk < tr→kk was separated under
both tests. Each interval is a 95% interval for one comparison; across 105 of
them, roughly one in twenty comparisons with no true difference would exclude
zero by chance, so read any single new separation with that in mind. The rows
are in `results/zero_shot_excess_ce_skip_listeners.csv`; the July pipeline
that produced the scores is rebuilt by
`analysis/listener-comparisons-2026-10/dump_published_section_scores.py`.

`validate_method` writes `results/validity_report.json`: it must recover the
three sibling pairs on the perception text, replicate them on held-out corpus
slices, and find the branch signal collapse when character order is shuffled.

## CLI Reference: `char_lstm.train`

| Flag | Description | Default |
|------|-------------|---------|
| `--lang` | Language code (`tr`, `az`, `kk`, `ky`, `uz`, `ug`, `fi`, `ru`) | Required |
| `--corpus-dir` | Directory holding cleaned `oscar_{lang}_ipa.txt` corpora | `rebuild_2026-12/corpora_clean_v7` |
| `--checkpoint-dir` | Directory for `{lang}_best.pt`, `{lang}_vocab.json`, and `.runrecord.json` | `checkpoints_v7` |
| `--from-checkpoint` | Source checkpoint for fine-tuning | None (from scratch) |
| `--freeze-embed` | Freeze the embedding layer during fine-tuning | False |
| `--epochs` | Maximum training epochs (early stopping `patience=1`) | 3 |
| `--lr` | Learning rate | 1e-4 |
| `--seed` | Random seed | 1234 |
| `--device` | `auto` / `cpu` / `cuda` (`auto` picks cuda when available; `build_train_config` uses `batch_size=256` on CUDA and `64` on CPU) | `auto` |

## Model Architecture

Single source of truth: the `EMBED_DIM` / `HIDDEN_DIM` / `NUM_LAYERS` /
`DROPOUT` constants in `char_lstm/train.py`.

- **Type:** 2-layer character-level LSTM (~947K parameters)
- **Embedding dim:** 128
- **Hidden dim:** 256
- **Dropout:** 0.1
- **Vocab:** cleaned IPA characters + `<unk>`

## Outputs

- `checkpoints_v7/{lang}_best.pt` + `{lang}_vocab.json` + `.runrecord.json` — base models (up to 8 training languages; 7 perception languages enter the 7×7 evaluation matrix)
- `checkpoints/{src}_to_{tgt}*.pt` — transfer fine-tunes (transfer track only)
- `results/zero_shot_excess_ce_{skip,unk,assimilate}.csv` — eval matrices, each
  written with `_section_scores.json`, `_asymmetry.csv` and `_listeners.csv`
  beside it (see *Reading the results*)
- `results/ngram_excess_ce.csv` — trigram baseline
- `results/validity_report.json` — validity battery outcome
- `archive/runs/` — historical one-off 2026-02 / 2026-08 / 2026-09 training shell scripts, logs, and scratch outputs (see `archive/README.md`)

## Monitoring

Training logs to Weights & Biases (project `char-level-lstm`); set
`WANDB_MODE=disabled` to run offline (as the tests do).
