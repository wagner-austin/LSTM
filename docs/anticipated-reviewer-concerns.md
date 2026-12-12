# Anticipated reviewer concerns + responses

> **Status note (2026-12-12):** Drafted against the earlier NeurIPS/SCiL/Tu+
> framing. Two archived-paper limitations below have since been superseded in
> this repository: **R2** (both directions are now scored in the 7×7 zero-shot
> matrix) and **R9** (Finnish target passages were added 2026-06-30 and
> native-reviewed 2026-08-12; see `docs/finnish-translation-review-2026-08-12.md`).
> Keep the archived-paper answers separate from the current directional
> zero-shot pipeline (`README.md`, `CORPORA.md`).

Drafted without the actual reviewer text in hand. These are the methodology vulnerabilities a careful Tu+ / SCiL / NeurIPS reviewer is most likely to surface, each paired with a defensible response grounded in the wiki at `~/PROJECTS/wiki/personal/pages/`. When you have the actual reviewer text, cross-check against this list and use the relevant subset.

---

## R1. "Lindsay 2010 is a blog post, not peer-reviewed. Validating CE loss against blog-stated MI percentages is methodologically weak."

**Response:** Acknowledged in the paper's own footnote 3: "no human comprehension data have been collected on MI patterns in Turkic languages, except for the Swadesh-list cognate comparison by Lindsay [2010] and anecdotal impressions" [@baidildinova-wagner-2024-neurips, p. 5].

**Strengthening:** the wiki's [[swadesh-1952-lexicostatistic-dating]] page documents that Lindsay's percentages derive from Swadesh-list cognate counting, an established (though contested) lexicostatistical methodology going back to Swadesh 1952. The wiki's [[grimes-1992-vocab-similarity-intelligibility]] page documents that even careful Swadesh-list-based MI estimates correlate with measured intelligibility at only r = 0.34 (55 Philippine dialect pairs). So we're validating against a noisy proxy of a noisy proxy — but this is acknowledged, and the paper names collection of native-speaker MI judgments as future work.

**Stronger framing for the camera-ready:** rather than "our CE loss matches Lindsay's MI percentages," reframe as "our CE loss reproduces the genealogical-branch ordering that Lindsay's percentages also reflect." The genealogical ordering (Kipchak-Kipchak < Karluk-Karluk < Karluk-Kipchak < Oghuz-Kipchak — per [[turkic-language-family-classification]]) is uncontested; matching this ordering is a lower-bar but more defensible claim.

---

## R2. "MI is known to be asymmetric. Why test only one direction per pair?"

**Response:** Acknowledged limitation (the paper says: "only one training direction per pair; MI is known to be asymmetric") [@baidildinova-wagner-2024-neurips, p. 5]. The wiki's [[gooskens-heuven-2021-mutual-intelligibility]] page documents Gooskens & van Heuven's foundational asymmetry critique in detail. The paper does not claim to measure MI asymmetry; it measures symmetric distance.

**For the camera-ready:** explicitly state "symmetric distance" rather than "MI" in the headline result. The relevant column header is `excess_cross_entropy` averaged over the two directions — the paper's chat (msg #194) shows this is the convention used. The asymmetric per-cell values are reported in the supplementary tables but the headline distance is symmetric.

**Future work:** training both directions (Kk→Ky AND Ky→Kk) for the same pair would surface asymmetry. The pipeline supports this with no architectural changes — just additional training runs.

---

## R3. "B2 difficulty is human-calibrated. Why should it transfer to a character-level model?"

**Response:** Shiva's chat (msg #202): "model performance is known to be affected by things like token frequency, dependency distance etc. And so differences in IPA character frequencies, harmony patterns, word lengths etc. in different languages may make sequences easier or harder to predict for a character-level model, in a way that may not be captured by human comprehension metrics."

**Two defenses:** (a) the **excess CE** measure explicitly subtracts native-CE, which controls for the source-language-specific character-level statistical regularities; this is exactly what Shiva flagged as the point in favor of excess CE over raw CE. The native baseline absorbs whatever character-level easy/hard patterns exist in each language. (b) The cross-language pattern (Kk-Ky < Kk-Tr) is preserved across BOTH raw CE and excess CE per the paper's findings. Any difficulty-driven distortion would have to affect ALL Turkic→Turkic comparisons uniformly to leave the ordering intact, which is implausible.

**For the camera-ready:** include a short paragraph explicitly stating "excess CE controls for source-text character-level statistical regularities; the relative ordering of distances is robust to this source of difficulty" with a citation back to Shiva's framing.

---

## R4. "Why character-level LSTM and not Transformer?"

**Response:** Per [[character-level-language-modeling]] and [[hochreiter-schmidhuber-1997-lstm]]:

- **Compute and data scale.** The trainer caps each language at 10,000,000 characters (7M train / 1.5M val / 1.5M test). A ~0.94M-parameter 2-layer LSTM trains cleanly to convergence at this scale without heavy regularization or pretraining; a matched-scale or larger Transformer comparison is named as future work.
- **Tokenization confound.** Subword tokenizers reintroduce a vocab-size + segmentation choice that varies by language (per [[toraman-yilmaz-2022-turkish-mi]], [[kaya-tantug-2024-turkish-tokenization-granularity]], [[bayram-fincan-2025-turkish-tokenization-standards]]). Character-level modeling over harmonized broad IPA avoids subword segmentation; each model has its own language-specific IPA character vocabulary (31–42 symbols on post-v3 cleaned corpora), and `skip` mode scores all listeners on the shared attested support mask.
- **Mirea & Bicknell 2019** explicitly find that feature-naive LSTMs outperform feature-aware LSTMs on phonotactic learning. Char-level LSTM on IPA is the feature-naive design they validate.

**Future work:** Transformer-based replication is named as future work [@baidildinova-wagner-2024-neurips, p. 5].

---

## R5. "Equalizing corpus sizes ≠ controlling for byte-premium per Arnett & Bergen 2024."

**Response:** Per [[arnett-bergen-2024-morphologically-complex-lms]], Arnett & Bergen 2024 find that for fair cross-language LM comparison, dataset size should be normalized by **byte-premium** (different scripts encode the same linguistic content with different byte counts). Cyrillic Kazakh uses more bytes per character than Latin Turkish.

**Defense:** the paper equalizes corpora by **Unicode codepoint count on broad IPA** rather than by raw source-script UTF-8 bytes, and caps training input at 10,000,000 codepoints per language (`train.py`). Because all languages are first mapped from three orthographies (Latin, Cyrillic, Arabic) into broad IPA, source-script UTF-8 byte inflation is removed before the model sees the text. Note the exact unit: this controls IPA codepoints (not raw bytes, and not strict 1-to-1 phonemes, since affricates such as `t͡s` and long segments such as `ʃː` span multiple codepoints), and `skip`-mode masking ensures all listeners are evaluated on identical character positions.

**For the camera-ready:** state accurately that corpora are equalized by IPA codepoint count (capped at 10M codepoints in training) rather than raw source-script bytes, removing cross-script UTF-8 byte-premium confounds while noting that multi-codepoint IPA segments (affricates, length marks) remain multi-codepoint tokens.

---

## R6. "6 of 41 Turkic languages is a small sample. The generalization claim is shaky."

**Response:** Acknowledged as a limitation [@baidildinova-wagner-2024-neurips, p. 5]. The 6 chosen languages cover three of the four major branches (Oghuz: Tr, Az; Kipchak: Kk, Ky; Karluk: Uz, Ug; Siberian: not represented). Per [[turkic-language-family-classification]], this is the standard reduced subset for cross-Turkic-NLP work (e.g., [[maxutov-2024-do-llms-speak-kazakh]] tests a similar subset).

**For the camera-ready:** scope the headline claim to "the 6 tested languages" rather than "Turkic languages broadly." Add adding more languages (Tatar, Bashkir, Karakalpak for Kipchak; Turkmen for Oghuz; Yakut/Tuvan for Siberian) to the future-work section.

---

## R7. "OSCAR data has noise + register variation. How do you control for it?"

**Response:** Language-ID filtering at a 0.95 confidence threshold is the explicit noise filter: lines the classifier does not assign to the target language at $p \geq 0.95$ are dropped. Per [[banon-bernabeu-2024-fastspell]], a more refined filter (FastSpell) exists for closely-related-language disambiguation and could be substituted.

**Which classifier — corrected 2026-08-10.** Earlier drafts of this document said the corpora use fastText's `lid.176` ([[joulin-2017-fasttext-bag-of-tricks]]). They do not. `corpora_raw/manifest.json` records `"lid_model": "lid218e"` — NLLB's 218-language classifier — for the run that produced these corpora on 2026-02-17. `lid.176` is used only for runtime Russian-token masking in the transliteration library, not for corpus construction. See [[turkic-deterministic-transliteration-pipeline]].

**Strengthening:** the choice is defensible on measurement, not convenience. On a 25,676-line OSCAR Uzbek slice, filtering at $p \geq 0.95$ retains 55.3% of lines under `lid218e` against 12.5% under `lid.176` — a 4.4x difference in surviving corpus, driven by a Latin-script confidence effect (58.0% vs 13.1%). If a reviewer asks why not the more familiar `lid.176`, that is the answer.

**Known limitation to disclose rather than defend:** `lid218e` has no `uzb_Cyrl` label, so Cyrillic-script Uzbek cannot be identified at all and is silently dropped (0.4% retention). Uzbek web text sourced this way is effectively Latin-script only. This is a property of the corpus, not of the transliteration rules, which do ship a Cyrillic Uzbek rule file.

**Acknowledged limitation:** "OSCAR web data, despite language identification filtering, can contain noise and register variation" [@baidildinova-wagner-2024-neurips, p. 5].

**For the camera-ready:** explicit threshold + filter described in §2 of the paper. Adding a single sentence about register heterogeneity being out of scope (we measure character-level distributional similarity; cross-register would require parallel-register corpora that don't exist for low-resource Turkic) heads off the obvious follow-up.

---

## R8. "Single random seed per model. CIs capture passage variability not model variability."

**Response:** Shiva flagged this directly in chat (msg #194): "we should just clarify during presentation that they're capturing passage variability, not model variability." This is a known limitation.

**For the camera-ready:** explicit single sentence in the CI methodology paragraph: "CIs reflect passage resampling variability, not model-initialization variability. Multi-seed replication is named as future work." This is a 1-sentence fix; no methodological change required.

**Withdrawn 2026-10-06.** This paragraph used to argue that the Kk-Ky < Kk-Tr ordering holds across three metrics (CE spike, AUC, test CE) [@baidildinova-wagner-2024-neurips, p. 3], and that "the probability that single-seed noise produces consistent direction across three metrics is low". That probability was never computed, and nothing here could compute it: the three metrics are three readings of the same seven models, each trained once at one seed, scored on one passage set. Their agreement is close to one piece of evidence, not three, and it says nothing about model variability, which is exactly what the reviewer is asking about. Do not use it.

**The answer is replication across independently trained models.** What exists today is the ordering re-measured on five separately trained model sets, Kazakh text, skip mode, 95% intervals:

| matrix | models | ky→kk | tr→kk | verdict |
|---|---|---|---|---|
| `results/zero_shot_excess_ce_skip.csv` (published) | `checkpoints_2026-02` | 1.191 [1.115, 1.255] | 1.418 [1.343, 1.491] | ky < tr; paired difference −0.227 [−0.304, −0.156] (`results/zero_shot_excess_ce_skip_listeners.csv`) |
| `results/zero_shot_excess_ce_skip_2026-08-13.csv` | `checkpoints/`, retrained 2026-08-13 | 1.631 [1.531, 1.724] | 1.970 [1.893, 2.051] | ky < tr; intervals disjoint |
| `results/v3_full_skip.csv` | `checkpoints_v3`, retrained 2026-08-15 | 1.637 [1.524, 1.742] | 1.760 [1.669, 1.837] | ky < tr in the estimate; **unresolved** (intervals overlap, and no section scores were kept for the paired test) |
| `results/v5_full_skip.csv` | v4 models, retrained 2026-09-02/03 | 1.328 [1.206, 1.439] | 1.785 [1.694, 1.864] | ky < tr; intervals disjoint |
| `results/v6_full_skip.csv` | kk and tr retrained 2026-09-03 on v6, ky the v4 model | 1.392 [1.280, 1.496] | 1.824 [1.707, 1.928] | ky < tr; intervals disjoint |

So the direction held in five of five retrained sets and is separated in four; disjoint intervals do imply a difference, so those four need no paired test. State the limits with it, because a reviewer will: every one of these retrainings also rebuilt the corpus, every one whose training log records a seed ran at `char_lstm/train.py`'s default 1234 (the log behind `checkpoints_2026-02` records none), and the v5 and v6 matrices share their Kyrgyz model. This is replication under retraining, not a seed sweep, and it does not isolate initialization variance. The seed sweep that does (one corpus, several seeds per model, the paired test per seed) is board task b45734a7; until it reports, the honest camera-ready line is the one above, that the CIs reflect passage variability and multi-seed replication is future work, with this table as the evidence that the ordering survives retraining.

---

## R9. "Finnish was promised in §5 but not delivered. Why?"

**Response:** Time constraints (paper acknowledges this) [@baidildinova-wagner-2024-neurips, p. 5]. The Finnish corpus is already transliterated to IPA (`oscar_fi_ipa.txt` per the lstm repo). The remaining work is: (1) Moldir writes a Finnish perception passage in the same B2 format; (2) the 6 Turkic listener models are run on the Finnish passages; (3) Finnish column added to the eval matrix.

**For the camera-ready:** if Moldir can produce a Finnish perception passage before the camera-ready deadline, the asymmetry (Finnish-as-listener exists; Finnish-as-target missing) can be filled. Per the wiki's [[suomi-toivanen-ylitalo-2008-finnish-sound-structure]] page, Finnish is the appropriate non-Turkic Uralic control with shared agglutination + vowel harmony but completely different participants. The expected result (Turkic listeners highly surprised by Finnish) gives a clean "no genetic relatedness" baseline that anchors the Turkic-to-Turkic distance interpretation.

---

## R10. "Bilingualism confound — Lindsay's Kk-Ky 91% likely reflects bilingual learning, not inherent intelligibility."

**Response:** Per [[grimes-1992-vocab-similarity-intelligibility]], Grimes (1992) flags this exact methodological concern: SIL field-survey MI scores often confuse inherent intelligibility (what a naive monolingual listener can understand) with bilingual proficiency (learned-after-the-fact comprehension). For post-Soviet Central Asia, Kazakh and Kyrgyz speakers have substantial mutual exposure due to geographic + political-cultural integration; Lindsay's 91% almost certainly includes bilingual contribution.

**Defense for our methodology:** the character-level LSTM measures what the model perceives from training data alone, with no contact-driven exposure. This is closer to Grimes's "inherent intelligibility" than to bilingual proficiency. So our CE-loss measure may actually be a CLEANER proxy for inherent intelligibility than Lindsay's blog estimates — even though the headline framing positions Lindsay as the ground truth.

**For the camera-ready:** add 1-2 sentences in the Discussion section explicitly distinguishing inherent intelligibility (what we measure) from bilingual proficiency (what survey-style MI percentages may conflate). Citing Grimes 1992 directly here would strengthen the position.

---

## Cross-cutting note on framing

Many of the above concerns can be defused by **tightening the headline claim from "CE loss is a MI proxy" to "CE loss reproduces the genealogical-branch ordering reflected in Lindsay 2010"**. The first is a strong epistemic claim (MI ≅ CE) that has all the proxy-of-proxy + asymmetry + bilingualism vulnerabilities. The second is a much narrower claim (ordering match) that's robust to most reviewer objections.

The supplementary tables can still report the full per-cell distances; the headline finding becomes the ordering reproduction.

---

## Sources

All claims above ground in the wiki at `~/PROJECTS/wiki/pages/`. Each `[[slug]]` link resolves to a paper-page with `local_pdf:` + verified sha256. For a reviewer asking "what's your source for claim X", the wiki's claim → primary-source chain is intact.
