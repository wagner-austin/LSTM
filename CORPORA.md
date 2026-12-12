# Which corpus is which

**Read this before training, evaluating, or citing a number.**

There are seven documented generations of cleaned corpora across this
repository's history (`corpora_clean_2026-02` through `corpora_clean_v7`). They
differ in size, in which language binds the equalisation ceiling, and in what
they record about how they were built. Nothing in the directory names alone says
which is current, and on 2026-08-28 that cost real time: an HPC3 sweep was built
against the wrong one, because `slurm/train_base.sub` named it and no other
signal existed.

| directory | equalised ceiling | binding language | status |
|---|---|---|---|
| `corpora_clean_2026-02/` | 10,215,670 | Uyghur | **superseded** |
| `corpora_clean/` | 12,642,807 | Uzbek | **superseded** (weakest provenance: no `rules_fingerprint`) |
| `rebuild_2026-08/corpora_clean_v3/` | 11,658,775 | Uzbek | **superseded, and wrong** (`‹щ› → ɕː` bug; used in 2026-08-16 Tu+11 proceedings manuscript) |
| `rebuild_2026-09/corpora_clean_v4/` | 11,658,775 | Uzbek | **superseded** (seven languages; `‹щ› → ʃː` fixed; staged on HPC3) |
| `rebuild_2026-09/corpora_clean_v5/` | 11,658,775 | Uzbek | **superseded** (eight languages, mixed raw provenance) |
| `rebuild_2026-09/corpora_clean_v6/` | 11,658,775 | Uzbek | **superseded** (eight languages, 2026-09-03 Windows CRLF build under pre-`0.5.10` rules) |
| `rebuild_2026-12/corpora_clean_v7/` | **11,658,775** | **Uzbek** | **CURRENT** (eight languages, 2026-12-12 Unix LF build; rules `0.5.13` / `d38b21bc`, cleaner `9fda6bcc`) |

## v7 rebuilds all eight end-to-end under `turkic-translit 0.5.13` + cleaner `9fda6bcc`

Built 2026-12-12 on Linux with `turkic_transliteration` (rules & transliteration
at `v0.5.13` commit `d38b21bc46109dee266305b2a77cf84d2585d5da`, cleaner inventory
escape fix at `3c0d07c9ae95f49c7b08f2ec7e51a07bcc79c4ad` / tested HEAD
`9fda6bcccd5720483772e05c7c6f6cdd7b13c2fc`, `folds_sha256`
`15cbedbab3d6cb96e6f92f3faf2e9eaf097b008450b0948f7a7a8a4d42084ef4`,
`symbol_map` `9a3b98c8e1fd3e31ca4e653ec7557073324ddc2e189f184f949d0fbeeca8324d`).
Note: plain PyPI `turkic-translit==0.5.13` predates `3c0d07c9`'s Finnish
`inventory.py` backslash-escape fix; install the pinned commit
`git+https://github.com/wagner-austin/turkic_transliteration.git@9fda6bcccd5720483772e05c7c6f6cdd7b13c2fc`
to reproduce `v7` cleaning exactly. Every language was freshly streamed from
OSCAR-2301 (`--max-lines 10000`, `--lid-model lid218e --lid-threshold 0.95`),
transliterated with `turkic-translit translit --out-ipa` (writing a verified
`TransliterationRecord` beside every raw IPA file), and cleaned together via
`turkic-clean-corpus`. All download, transliteration, and cleaning manifests
plus `SHA256SUMS.txt` are tracked under `rebuild_2026-12/`.

**Important: no LSTM models have been retrained on `v7` yet.** Every evaluation
CSV currently in `results/` (`v6_full_skip.csv`, `v5_full_skip.csv`,
`v3_full_skip.csv`, `zero_shot_excess_ce_skip.csv`) belongs to its named earlier
arm. Always cite results from the exact arm that produced them (for example, on
the 20 human-rated pairs, `v5` gives human `r = -0.6159, p = 0.0038` and
genealogy `r = +0.5959, p = 0.0056`, whereas `v6` gives human
`r = -0.6121, p = 0.0041` and genealogy `r = +0.5414, p = 0.0137`).

**The equalisation ceiling did not move (11,658,775, Uzbek-bound).** Whole-line
truncation yields a shared upper ceiling rather than identical file lengths
(`chars_written` span `11,553,129` for `tr` to `11,658,775` for `uz`). All eight
files exceed `10,000,000` codepoints, so `char_lstm/train.py`'s `10,000,000`-codepoint
slice gives equal training input length across all eight languages.

| lang | lines_kept | chars_kept | chars_written | lines_written | distinct (+unk) | v7 SHA-256 (LF, first 12) | vs v6 / HPC3 v4 (Windows CRLF) |
|---|---:|---:|---:|---:|---:|---|---|
| `az` | 8,474 | 39,304,668 | 11,654,146 | 2,648 | 33 (34) | `d54805af13c5` | **matches HPC3 v4 full 64-hex** (`e3dbdaa758d2…`) & v6 12-hex prefix + counts under CRLF |
| `fi` | 9,098 | 49,098,803 | 11,653,424 | 2,282 | 29 (30) | `016976f163c7` | **improved** (raw CRLF matches v6 full 64-hex; `3c0d07c9` strips 13 stray `\` from `fi_ipa.rules` `\'`) |
| `kk` | 8,510 | 43,408,009 | 11,637,399 | 2,389 | 40 (41) | `45cc30f42ca2` | **improved** (`v0.5.12` legacy-font folds `ќ/ѓ/њ/ӊ` + `v0.5.10` `ѳ → f`) |
| `ky` | 8,663 | 35,581,501 | 11,654,991 | 3,032 | 39 (40) | `7919afc0aec1` | **improved** (raw CRLF matches v6 full 64-hex; cleaned adds `v0.5.10` `ѳ → f`) |
| `ru` | 9,602 | 67,483,708 | 11,643,440 | 1,679 | 30 (31) | `a23ecc9a085b` | **improved** (raw CRLF matches v6 full 64-hex; cleaned adds `v0.5.10` pre-1918 rules, +1,279 tokens) |
| `tr` | 9,586 | 47,975,541 | 11,553,129 | 2,266 | 30 (31) | `a8e1730faed1` | **matches v6 12-hex prefix (`a73ad5009674`) + manifest counts** under CRLF (no surviving v6 `tr` bytes for full-64 check) |
| `ug` | 8,278 | 41,386,767 | 11,654,491 | 2,282 | 35 (36) | `aaed90fe6ad0` | **matches HPC3 v4 full 64-hex** (`63cd9a8dda95…`) & v6 12-hex prefix + counts under CRLF |
| `uz` | 3,154 | 11,658,775 | 11,658,775 | 3,154 | 32 (33) | `58d95a967698` | **matches HPC3 v4 full 64-hex** (`35d3d502ffde…`) & v6 12-hex prefix + counts under CRLF |

- **End-to-end verification:** 7 of 8 orthographic OSCAR-2301 downloads (`az`,
  `fi`, `ky`, `ru`, `tr`, `ug`, `uz`) match `v6`'s recorded full 64-hex
  `output_sha256` once converted from Unix LF (`\n`) to Windows CRLF (`\r\n`).
  On the cleaned side under LF→CRLF, `az`, `ug`, and `uz` match surviving HPC3
  `v4` files on full 64-hex SHA-256 (and `v6`'s 12-hex RunRecord labels), while
  `tr` matches `v6`'s 12-hex label and manifest counts (supporting evidence, as
  the original Windows `v6` cleaned files were lost before full 64-hex hashes
  were archived). `kk`'s orthographic pull reflects `v0.5.12` Kazakh legacy-font
  folding (`10,000 / 10,019` seen vs `10,000 / 10,020` in `v6`), and `fi` now
  drops the 13 stray backslashes that `v6` admitted before `3c0d07c9`.
- **Purity (all 8 corpora):** Zero residue outside `harmonized_emitted`, zero
  punctuation (including zero literal backslashes), zero soft hyphens, zero
  stranded okina, zero Arabic presentation forms, zero digits, and **zero `ɕ`
  across all eight languages** (`ru_ipa.rules` line 159 emits `ʃʲː`, not `ɕː`).
- **Perception snippets & letter rates:** All seven `data/perception/` and
  `data/perception_clean/` files were regenerated structure-verbatim with
  `turkic-translit 0.5.13` (`d38b21bc`, rules identical to `9fda6bcc`; fixing
  the remaining 0.5.1 Uzbek `yoʻ`/`ba’zi` seam bugs and Kazakh `я` ASCII-`a`
  bugs), and `data/training_letter_rates.json` profiles
  `rebuild_2026-12/corpora_clean_v7/`.

## Historical record: v6 rebuilt all eight from recorded downloads (2026-09-03)

Built 2026-09-03. Every language re-downloaded from OSCAR-2301 with the
parameters its own manifest records, then transliterated and cleaned with
the current tool. Every v6 raw corpus carries a manifest that pins its own
`output_sha256` and names the normaliser that shaped it, which is what no
earlier generation did.

**The budget did not move.** 11,658,775, set by Uzbek, for the third
generation running.

**Five of the eight cleaned corpora are byte-identical to v5:**

| lang | raw lines equal to the archive | cleaned corpus |
|---|---|---|
| az | 6,987 / 10,000 (69.9%) | identical |
| ky | 7,317 / 10,000 (73.2%) | identical |
| uz | 7,270 / 7,708 (94.3%) | identical |
| ug | 4,821 / 10,000 (48.2%) | identical |
| ru | built the same day | identical |
| **fi** | **0 / 10,000** | **CHANGED** |
| **tr** | **1 / 10,000** | **CHANGED** |
| **kk** | **10 / 10,000** | **CHANGED** |

Two things in that table correct what this file said earlier on 2026-09-03
(and the Uzbek percentage was corrected on 2026-12-12 from an erroneous `72.7%`
that had divided 7,270 by 10,000 instead of 7,708).

**Kazakh was not the only unreproducible archive.** Finnish and Turkish are
too, and by the same margin: near-zero line overlap with a fresh download
of the same source under the same recorded parameters. The earlier entry
concluded kk was the exception, from a line-count check. A line count
cannot see this, because all three archives have exactly the 10,000 lines
their manifests claim.

**Normalisation does not reach the cleaned corpora at all.** The four
languages whose raw text differs by 5.7 to 51.8 percent of lines produce
cleaned corpora that are byte-identical. That difference is the format
characters `3bfd89e` began stripping on 2026-08-14, and the cleaner's
filtering absorbs it completely. So the earlier expectation here, that
every language would shift slightly under the new normaliser, was wrong:
it shifts no cleaned corpus at all.

What follows is that the v5 to v6 delta has ONE cause rather than two.
Five languages reproduce bit for bit through a fresh download, which is
strong evidence the pipeline is sound end to end; three archives were never
reproducible samples, which is a property of those three files.

**Only fi, tr and kk were retrained on v6.** The other five cleaned corpora
were byte-identical to v5, so their existing checkpoints were reused rather
than retrained (one Turkish repeat on one RTX 3090 Ti reproduced bitwise from
seed 1234 — see `seeded-lstm-training-reproduces-bitwise-on-one-card` in the
personal wiki — though reusing an existing checkpoint on identical input does
not by itself prove cross-language or cross-hardware determinism).

## v5 is v4 plus Russian, and the seven are byte-identical

Russian was added on 2026-09-03 as a second non-Turkic control. Finnish is
the agglutinative control; Russian is the CONTACT language the Cyrillic
corpora borrow from, which is what makes it worth having. If cross-entropy
transfer tracks genealogy, Russian sits far from all seven. If it tracks
shared loan vocabulary, it sits closer to the Cyrillic-script Turkic
languages than to the Latin-script ones. The current seven-language design
cannot separate those.

**The seven did not move, and that is checked rather than asserted.** All
seven cleaned files in v5 are byte-identical to their v4 counterparts:

| lang | digest (first 12) |
|---|---|
| az | `e3dbdaa758d2` |
| fi | `dff6e3e4aed8` |
| kk | `d1fe98d2fc7e` |
| ky | `ea4b907bb95f` |
| tr | `19049664c3dd` |
| ug | `63cd9a8dda95` |
| uz | `35d3d502ffde` |
| **ru** | **`3455997e9295`** (new) |

That is a property of the design, not luck, and it was the reason to clean
all eight together rather than Russian alone. `truncate_to_budget` keeps
whole lines from the start up to the smallest pre-truncation `chars_kept` in
the set. Russian kept **67,470,196** characters after cleaning — well above
Uzbek's pre-truncation minimum of **11,658,775** — so Uzbek still binds the
ceiling and Russian's whole-line truncated output lands at `chars_written =
11,642,181` (corrected 2026-12-12; an earlier draft misstated `11,642,181` as
being above `11,658,775` by confusing `chars_written` with `chars_kept`). Had
Russian's `chars_kept` come in below Uzbek's, it would have rebound the ceiling
and re-truncated all eight, invalidating the seven checkpoints trained on v4.
Running the eight together is what turns that risk into a digest comparison.

The seven v4 checkpoints therefore remain valid against v5's files. Only
`ru_best.pt` had to be trained.

**How the Russian raw corpus was built**, matching the seven exactly:
OSCAR-2301 via `turkic-download-corpus`, `lid218e` script-aware at threshold
0.95, 10,000 lines (10,000 of 11,645 seen), then `turkic-translit translit
--lang ru`, then the same cleaner at `min-line-chars 30` and
`min-ipa-ratio 0.95`. OSCAR-2301 is gated: the downloader reads the
credential from the `HF_TOKEN` environment variable and not from
`~/.cache/huggingface/token`, so an unset variable fails as HTTP 401 rather
than as a missing-credential message.

## kk's download manifest describes a corpus that is not there

Found 2026-09-03, recorded because it is a provenance defect rather than a
data one. `rebuild_2026-08/orthographic/kk.txt.manifest.json` states
`lines_written: 150000`. The file beside it has 10,000 lines.

| lang | manifest | actual |
|---|---|---|
| az | 10,000 | 10,000 |
| fi | 10,000 | 10,000 |
| **kk** | **150,000** | **10,000** |
| ky | 10,000 | 10,000 |
| tr | 10,000 | 10,000 |
| ug | 10,000 | 10,000 |
| uz | 7,708 | 7,708 |

Six of seven agree, and Uzbek's 7,708 is the source running out, which is
exactly why it binds the budget. So the real cap was 10,000.

**This first read as an abandoned run's leftover manifest. It is not, and
the difference matters.** Re-running the download with every parameter the
manifest records, on classifier weights whose byte count still matches it
exactly, produced text that differs from `kk.txt` at line 0. Only 10 of
10,000 lines coincide. The archived file is not the first 10,000 lines of
that stream, so it was not produced by truncating a longer run of it either.

**The pipeline is not the problem, and that was measured rather than
assumed.** Two fresh Kazakh downloads run back to back are byte-identical
to each other, 97,598,509 bytes, SHA-256 `9effd770764aad4d7157...`. The
downloader is deterministic: same parameters, same bytes. `hub.shard_paths`
orders shards by part number rather than as text, so the stream order is
fixed.

What follows is narrower and worse than "the count is stale": `kk.txt` was
produced by some step nobody recorded, and no parameters exist that
reproduce it. Its selection is unknown, not merely undocumented.

Consequences, stated exactly:

- The cleaned corpora are unaffected. Cleaning reads the `.txt`, every
  `.txt` is internally consistent, and every cleaned file is digest-pinned.
- Every model stays reproducible **from the cleaned corpus**, which is what
  training actually consumes.
- What is lost is the ability to regenerate Kazakh's raw text from scratch.
- **Do not "fix" this by re-downloading kk.** A fresh download is different
  text, which would change the cleaned Kazakh corpus, which would invalidate
  every Kazakh checkpoint and the paper's Kazakh numbers. The gap is worth
  less than that.
- No manifest was rewritten to look correct. There is no set of fields that
  would be true, and inventing one is the failure the manifest module's own
  docstring exists to prevent.

Future runs cannot repeat this. `CorpusRunManifest` now carries a required
`output_sha256` taken from the bytes on disk after the writer closes, so a
manifest that stops describing its file fails to verify instead of going
unnoticed. Russian's manifest matches its file, and carries that digest.

## v4 corrects a segment that was outside the Kazakh inventory

v3 is not merely superseded. Kazakh, Kyrgyz and Uzbek-Cyrillic wrote ‹щ› as
the alveolo-palatal ɕː. McCollum & Chen's Kazakh chart (p. 277) has no
alveolo-palatal column at all, and the prose under it enumerates what Kazakh
borrows -- [f] and [v] from Russian, [h] from Arabic -- with ɕ absent. The
rules now emit ʃː, the post-alveolar the chart prints.

It is not cosmetic. ɕ occurred in Kazakh and Kyrgyz and nowhere else in the
seven, so it was a character each model saw in two languages and never in
the other five -- the same shape as the Uyghur ʔ artifact that
`symbol_map.csv` records as having "systematically inflated Uyghur
distances". 987 occurrences in Kazakh, 891 in Kyrgyz.

**The budget did not move.** ɕː and ʃː are both two characters, so no file's
length changes, no `chars_written` changes, and Uzbek still binds at
11,658,775. Five of the seven cleaned corpora are byte-identical to v3 and
their digests are literally the same strings. What does change: Kazakh and
Kyrgyz each drop from 39 distinct characters to 38, because ɕ merges into a
ʃ the corpus already had. **The paper's corpora table reports Vocabulary;
those two cells are now wrong.**

v4 was built by substituting on v3's raw transliterated text, not by
re-downloading OSCAR -- a fresh download samples different lines and would
give a different corpus rather than a corrected one. The substitution is
exact rather than approximate: the only difference between the old and new
rule files is the ‹щ› line, and new-rules was checked against
old-rules-then-substitute over 2,944 exhaustive probes per language with
zero mismatches.

## Use `rebuild_2026-12/corpora_clean_v7/` (historical v6 notes below)

Use `rebuild_2026-12/corpora_clean_v7/` for new training and journal-paper
experiments (see the v7 section at the top of this file). Historical `v6`
evaluation notes from 2026-09-03 are retained below for arm attribution:

- The equalised ceiling (`11,658,775` characters, Uzbek binding) has not moved
  since `v3`; whole-line truncation yields slightly varying `chars_written`
  (`11,553,129`–`11,658,775`), while `char_lstm/train.py` reads the first
  `10,000,000` codepoints of every file.
- Historical `v6` checkpoints (note: model `.pt` binaries are gitignored and
  not tracked in this repository; RunRecord sidecars stay tracked):
  `checkpoints_v6/` held the three bases retrained on `v6` (`fi`, `kk`, `tr`),
  and `checkpoints_v6_matrix/` assembled the seven perception languages for
  `results/v6_full_skip.csv` and `results/v6_full_skip_asymmetry.csv`. Russian
  is a base training control, not a perception-matrix member.

**The earlier generations are not interchangeable with `v4`–`v7`, and the
difference is not cosmetic.** `v3` and everything before it transcribe ‹щ› as
`ɕː` in Kazakh, Kyrgyz and Uzbek-Cyrillic, a segment no evaluation snippet
contains; correcting it to `ʃː` moved Kyrgyz-as-reader by `−0.2197` on the
`v3 → v5` comparison and moved the `ky↔az` directional asymmetry from
**resolved to unresolved** (point difference `−0.0918`, 95% bootstrap interval
`[−0.2508, +0.0714]`, which contains zero; corrected 2026-12-12 from an earlier
retracted "removed roughly two thirds" phrasing). Numbers computed on `v3` and
numbers computed on `v4` or later are not subtractable. The personal wiki
records the measurement at
`transcription-error-inflated-a-directional-asymmetry`.

**HPC3 staging status (checked 2026-12-12):**
- `v3` is staged at `/pub/wagnera3/LSTM/rebuild_2026-08/corpora_clean_v3`
  (7 files, verified against `API/tools/hpc3/runs/turkic-v3-corpus-digests.txt`;
  uncorrected `‹щ› → ɕː` generation).
- `v4` is staged at `/pub/wagnera3/LSTM/rebuild_2026-09/corpora_clean_v4`
  (7 files, verified against `API/tools/hpc3/runs/turkic-v4-corpus-digests.txt`;
  `‹щ› → ʃː` fixed).
- `v7` is staged at `/pub/wagnera3/LSTM/rebuild_2026-12/corpora_clean_v7`
  (8 cleaned files + `cleaning_manifest.json` + `SHA256SUMS.txt`, mirrored via
  `wagnera3@access-hpc3.rcic.uci.edu` and verified 9/9 `OK` remotely via
  `sha256sum -c SHA256SUMS.txt`, alongside all 16 download and transliteration
  manifests in `orthographic_v7/` and `corpora_raw_v7/`).

## Why the other two are still here

`corpora_clean_2026-02/` produced the models behind the earlier draft. It is
what `turkic-transliteration/docs/tu-proceedings-datasets-section.tex` still
describes — that draft section is **stale relative to the live paper**, which
moved to v3.

`corpora_clean/` is an intermediate rebuild. Nothing current cites it. It has
the weakest provenance of the three: its `cleaning_manifest.json` records only
the cleaning parameters and per-language counts, and **no `rules_fingerprint`
at all**, so nothing says which transliteration rules produced it.

Neither is deleted, because both trained checkpoints that exist
(`checkpoints_2026-02/`, `checkpoints/`) and deleting the inputs to results
that were reported would be worse than the confusion of keeping them. This
file is the fix for the confusion.

## What each one records about how it was built

**Historical note on `v3`'s transliteration inputs (recorded 2026-08-28).**
`v3`'s `cleaning_manifest.json` records eight digests that matched
`turkic-transliteration` on 2026-08-28 (prior to `v0.5.10`'s `‹щ› → ʃː`,
archaic `ѳ → f`, and LF-normalized `rule_digest` changes): the seven
`*_ipa.rules` files by raw file digest, and `symbol_map` by parsed-table JSON
digest. Current `turkic-translit 0.5.13` computes LF-normalized rule digests
recorded in `rebuild_2026-12/corpora_clean_v7/cleaning_manifest.json`.

`symbol_map` is worth a note, because it is easy to check wrongly. It is
**not** the SHA-256 of `symbol_map.csv`. `corpus/clean.py` hashes the parsed
rows re-encoded as JSON:

```python
encoded = json.dumps([encode_symbol_rule(rule) for rule in rules], ensure_ascii=False)
fingerprint["symbol_map"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
```

Its siblings *are* rule-file digests, so comparing the CSV's raw hash and
concluding the map has drifted is a mistake someone will make — it was made
on 2026-08-28. Reproduce it with `read_symbol_map()` and the snippet above;
18 rows hash to `9a3b98c8…` in both `v3` and `v7`.

**`corpora_clean/` records no rule digests at all**, so there is nothing to
check and no way to ask what produced it. That is the real provenance gap
among the earlier generations.

**`corpora_clean_2026-02/` provenance note.** The archived
`tu-proceedings-datasets-section.tex` originally noted that the February 2026
download script was not in either repository and that `lid218e` had not yet
been wired into the released package. That gap was closed in subsequent
`turkic-translit` releases (`--lid-model lid218e` is now built into
`turkic-download-corpus` with SHA-256-verified mirror downloads in `0.5.13`),
though the February 2026 raw pull itself remains unreproducible from source.

One thing checked and cleared: the 2026-08-12 fix merging the `U+02A6`
ligature into `t͡s` for Kyrgyz landed before `v3`–`v7`. Zero `U+02A6` in any
Kyrgyz file; 19,421 merged forms in `v3`.

## Where corpora come from

`github.com/wagner-austin/turkic_transliteration` (checked out locally at
`~/PROJECTS/turkic_transliteration`; historically `turkic-transliteration` on
Windows) is the **engine**, not a corpus store — `src/turkic_translit/rules/*.rules`
plus the downloader and cleaner. Its `data/` is empty. The corpora are that
engine's output over OSCAR-2301 text and live **here**.
