# Historical Run Archive

`archive/runs/` holds historical one-off training shell launchers (`train_*.sh`),
stdout/stderr run logs (`train_*.log`, `download_ru.log`, `rebuild_2026-08.log`),
and early scratch outputs (`run_all*.txt`, `test_sentences.txt`) from the
2026-02, 2026-08, and 2026-09 runs. They were moved out of the repository root
after the 2026-12 `v7` validation and handoff so the top level stays focused on
active code, documentation, and manifests.

All scientific provenance artifacts remain untouched at their canonical paths:

- Training `RunRecord` sidecars: `checkpoints_*/`
- Evaluation matrices and validity outputs: `results/`
- Corpus cleaning, download, and transliteration manifests:
  `corpora_clean_2026-02/`, `rebuild_2026-08/`, `rebuild_2026-09/`, and
  `rebuild_2026-12/`
