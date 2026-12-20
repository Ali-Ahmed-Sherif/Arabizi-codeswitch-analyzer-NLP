# Cross-Lingual Code-Switching Analyzer for Egyptian Arabic, Franco and English

*NLP course final project, Option 1. All numbers come from the executed notebooks in `collab_notebooks/` (Colab, Tesla T4) and `notebooks/`. Seed 42 throughout; model selection always on dev; test sets used only once, for the selected models.*

---

## 1. Introduction

Egyptian social-media text mixes three things inside one post, often inside one sentence: Egyptian Arabic in Arabic script, the same dialect written in Latin letters and digits (**Franco/Arabizi**, e.g. `3ayez` = عايز, `7aga` = حاجة), and English:

> `el movie كانت gamda gedan` → *the movie was really great*

Standard NLP tools assume one language and one script per text. We built a system that, for every sentence, outputs:

1. a **language tag for every word** (`arabic`, `arabizi`, `english`, `ne` named entity, `other`): a *sequence-labelling* task, one label per token, unlike sentence classification;
2. the **normalized text**: Franco converted to Arabic script, Arabic spelling variants unified, English and names left unchanged, English written in Arabic letters detected (`لايك` → *like*);
3. the **sentiment** of the sentence (positive / neutral / negative), robust to the mixing.

We compare three approaches, as the brief requires: **Model 1**, a Transformer we implemented from scratch; **Model 2**, the pretrained multilingual encoder XLM-R fine-tuned separately per task; and **Model 3**, one shared XLM-R encoder with two heads trained jointly. Two ablations: **with/without character features** and **with/without Franco normalization**.

**Main findings.** XLM-R-based models are best on every task. The multitask Model 3 matches two separately fine-tuned models with half the parameters, and is the best language identifier (macro-F1 0.927 on the Haifa test set, 0.930 on our challenge set). Character features are essential for the from-scratch model (+7 macro-F1), because a third of test words are unknown to its vocabulary. Normalization has little effect on the public sentiment test set, which contains almost no Franco, but on our challenge set it raises Model 3 from 0.59 to 0.77 macro-F1, mostly on posts containing Franco (0.49 → 0.77; posts without Franco 0.72 → 0.77).

---

## 2. Dataset description

| Code | Dataset | Size | Task | Notes |
|---|---|---|---|---|
| A | Haifa Arabizi code-switching corpus (Shehadi & Wintner, 2022) | 2,642 sentences, 29,810 tokens | Language ID | Reddit + Twitter; English 55.6%, Arabizi 16.3%, other 14.0%, Arabic 9.0%, shared 4.7%, French 0.5% |
| B | UBC-NLP NileChat Arabizi-Egy (572K docs, LLM-transliterated Egyptian) **joined on `id` with its Arabic-script source** NileChat LHV-Egy | 20,000 docs → 163K aligned lines → **469K word pairs** | Normalizer | B alone has only Franco; the pairing is our contribution (§3) |
| B2 | arbml Arabizi_Transliteration | 21.5K word pairs | Normalizer test | Real Franco, mostly **Levantine/Gulf** conventions (8=ق, 9=ص, 6=ط) |
| C | EESA: Egyptian Arabic–English code-switched YouTube comments | 2,464 / 818 / 818 | Sentiment | positive 44%, neutral 32%, negative 24%; **Franco in only ≈0.2% of comments** |
| C2 | ArSarcasm-v2, Egyptian rows | 2,931 tweets | Extra sentiment data | negative 52%; 36% sarcastic; political Twitter; almost no English |
| D_synth | **Synthetic challenge set written with an AI assistant** | 108 posts, 1,070 tokens | Final test, all tasks | Targets what A and C lack (§6.4); not collected from social media |

**Exploration findings (notebook 01).** Figures: `reports/figures/A_*`, `C_*`, `C2_*`, `B_*`.
- *Label meanings were verified three ways* before use: the label list in the authors' code, the most frequent tokens per code, and the per-sentence language flags of the second file (99.8% agreement).
- *Bad metadata:* the `source` column of Haifa's sentence file is **swapped** (all "reddit" rows have tweet IDs). We used the word file only.
- *Code-switching:* 24% of Haifa sentences switch language, almost all Arabizi↔English. **Arabic script↔English switching is rare in A (~55 switch points), and only 17 comments switch between sentences.**
- *Dialect:* among Haifa sentences with a dialect marker word, ~73% Egyptian and ~27% Levantine (rough estimate).
- *EESA:* no header row; 921 comments span several lines inside quotes (must be read with a CSV parser); 7 near-duplicate pairs, 3 of them across splits; 10.8% of neutral comments contain a URL vs ~0.5% of the others (a shortcut risk); ~3.7% of comments contain their own English translation.
- *NileChat B:* Franco only. The dataset card names the Arabic-script sources, so we joined B with LHV on `id`. 98% of documents have the same number of lines on both sides, but **word counts per line differ** (the LLM sometimes splits or merges words), so word pairs need alignment, not position matching.

**Limitations and biases.** A mixes Egyptian and Levantine and its `ne` label comes from a noisy "shared" category. B's Franco is LLM-generated: its digit usage matches human Franco closely (e.g. `3` 29 vs 33 per 1,000 letters), but its spelling variety is probably narrower. C is mostly entertainment YouTube comments, C2 mostly political tweets, with opposite label balance. D_synth is synthetic and has a single set of labels.

---

## 3. Data preprocessing

Decisions taken in notebook 01 §6.3 and applied in notebook 02. Every step printed before → after counts (`reports/preprocessing_log.csv`).

| Decision | Rationale |
|---|---|
| Haifa `shared` → `ne`, **except** the article `el/al/il/l` → `arabizi` (31 tokens); `french` → `other` (149) | `shared` is mostly names (Israel, Lebanon, Sisi), but the article is one of the most frequent Franco words. Treating it as a name would teach the model that "the" is a name. |
| Drop 5 duplicate sentences **before** splitting; split A **by comment** (80/10/10) | A comment never spans train and test (no leakage) |
| EESA: drop the earlier-split copy of 3 cross-split duplicates; keep and flag self-translations | Duplicates leak; the self-translation heuristic is too imprecise to delete on |
| URLs → `<url>`, @mentions → `<user>`, hashtag words kept, line breaks → spaces; **emoji, punctuation and negation (مش، لا، مفيش) kept** | Emoji are strong sentiment cues (49% of positive comments vs 23% of negative); the brief warns against blind normalization |
| C2: keep Egyptian rows, drop 24 conflicting-label duplicates and 26 copies; added to training only because it improved C **dev** (0.853 vs 0.834) | Measured, not assumed |
| Arabic spelling cleanup (used by normalization): أ/إ/آ→ا, ى→ي, ة→ه, no diacritics/tatweel, 3+ repeated letters → 1 | Unifies spelling variants without changing meaning |
| **Normalizer word pairs (notebook 02b):** each Franco and Arabic word is mapped to a consonant "skeleton" (`t7weel` → THWL, تحويل → THWL); a dynamic-programming aligner allows 1→1, 1→2 and **2→1** matches (`w t7weel` → وتحويل) and keeps a match only if the skeleton similarity is ≥ 0.75 | Kept 4.63M of 5.22M matches (88.7%); 655K 2→1 pairs. Position matching would have used only 15% of lines. Split **by Franco spelling** so test spellings are unseen. See `B_normalizer_alignment.png`. |

---

## 4. Model architectures

### 4.1 Model 1: Transformer implemented from scratch (`src/m1_transformer.py`)

Built only from `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`, `nn.Conv1d` (char-CNN) and autograd. **No `nn.Transformer*` or `nn.MultiheadAttention`** (checked programmatically in every notebook).

| Component | Implementation |
|---|---|
| Scaled dot-product attention | `softmax(QKᵀ/√d_k) V`. Dividing by √d_k keeps the softmax from saturating: without it the largest weight rises from 0.64 to 0.95 as d_k grows from 8 to 512; with it, it stays ≈0.32 (notebook 04). |
| Padding mask | keys that are `<pad>` get −∞ → weight 0 |
| Causal (look-ahead) mask | lower-triangular; decoder position *i* sees only positions ≤ *i* (figure `M1_step1_attention_masks.png`) |
| Multi-head attention | h heads of size d_model/h, each with its own slice of W_q, W_k, W_v; concatenated and mixed by W_o (`M1_step2_heads.png`) |
| Positional encoding | fixed sinusoids added to the embeddings |
| Encoder layer | pre-LayerNorm: `x + Dropout(SelfAttn(LN(x)))`, then `x + Dropout(FFN(LN(x)))`; GELU feed-forward |
| Decoder layer | masked self-attention → cross-attention to the encoder → feed-forward |
| Char-CNN (ablation) | character embeddings → 1-D convolution (width 3) → max over the word, concatenated with the word embedding and projected back to d_model |

```mermaid
flowchart LR
  W[words] --> E[word embedding ×√d]
  W --> C[char-CNN<br/>run 2 only]
  E --> CAT[concat + Linear]
  C --> CAT
  CAT --> PE[+ positional encoding]
  PE --> ENC[2 × encoder layer<br/>4 heads, d=128]
  ENC --> T[Linear → tag per word<br/>language ID]
  ENC --> P[mean over real tokens → Linear<br/>sentiment]
```

```mermaid
flowchart LR
  F[Franco characters] --> SE[char embedding + PE] --> EN[3 × encoder layer<br/>d=256] --> M[memory]
  A[Arabic characters so far<br/>&lt;s&gt; ...] --> TE[char embedding + PE] --> DE[3 × decoder layer<br/>masked self-attn + cross-attn] --> O[Linear → next Arabic character]
  M --> DE
  O --> B[beam search k=5 → first candidate in the Egyptian word list]
```

Own tokenizer: words (and each punctuation mark or emoji) via a regex, lower-cased; vocabulary built **from the training split only**, words seen once excluded (min_freq 2, so the model meets `<unk>` in training); specials `<pad>`, `<unk>` (+ `<s>`, `</s>` for the decoder).

### 4.2 Model 2: XLM-R fine-tuned separately per task

`xlm-roberta-base` (278M parameters, SentencePiece vocabulary of 250K subwords from 100 languages). Language ID: token classification, **only the first subword of each word is labelled; the other pieces get −100** and are ignored by the loss. Sentiment: sequence classification on `<s>`.

**How XLM-R splits our words** (notebook 03, `M2_xlmr_pieces_per_tag.png`): English words are mostly one piece (`▁movie`); Arabic-script words 1–3 (`▁جام|دة`); **Franco words are cut into fragments** (`▁el|7|am|do|le|lah`, `▁3|aye|z`). On A train: 2.07 pieces per Franco word vs 1.21 per English word. Franco spellings were rare in pretraining, so the model must assemble them from pieces, which is one reason Franco is the hardest script.

| | Our tokenizer (Model 1) | XLM-R (Models 2, 3) |
|---|---|---|
| Unit | whole words (+ characters) | subwords |
| Learned from | our training split | 100 languages of web text |
| Unseen word | `<unk>` (char-CNN still sees the spelling) | always split into known pieces |

### 4.3 Model 3: multitask, one shared encoder and two heads

```mermaid
flowchart LR
  X[text] --> ENC[shared XLM-R encoder]
  ENC --> H1[token head: Linear → tag per word]
  ENC --> H2[sentence head on &lt;s&gt;: Linear-Tanh-Linear → sentiment]
```
Training alternates batches: one language-ID batch from A, then one sentiment batch from C+C2, each followed by an optimizer step. The smaller A set cycles so both tasks get the same number of updates.

### 4.4 Normalization pipeline ("normalization on")

```mermaid
flowchart LR
  T[text] --> L[XLM-R run 5 tags every word]
  L -->|arabizi| N[frozen Model 1 normalizer<br/>beam 5 + word list] --> CL[spelling cleanup]
  L -->|arabic| CL2[spelling cleanup<br/>+ English-in-Arabic-letters check]
  L -->|english / ne / other| U[unchanged]
  CL --> R[words written back in place]
  CL2 --> R
  U --> R
  R --> S[sentiment model]
```
One fixed language-ID model (XLM-R run 5) and one **frozen** normalizer checkpoint are used for every "normalization on" run (4, 7, 9). Their paths are recorded in each run's config. Language ID itself only receives Arabic spelling cleanup, since Franco normalization must come after it.

---

## 5. Model training

| | Model 1 LID / sentiment | Model 1 normalizer | Model 2 | Model 3 |
|---|---|---|---|---|
| Optimizer | AdamW, weight decay 0.01 | AdamW | AdamW | AdamW |
| Learning rates tried (chosen on dev) | 5e-4, **1e-3** (sentiment on: 5e-4) | 5e-4, **1e-3** | LID 3e-5, **5e-5**; sentiment 1e-5, 2e-5 | 2e-5, **3e-5** |
| Schedule | linear warm-up 5% + linear decay | same | warm-up 10% + decay | same |
| Batch / max epochs / patience | 32 / 60 (LID), 40 (sent.) / 8, 6 | 256 / 12 / 3 | 16 / 10 (LID), 8 (sent.) / 2 | 16 / 8 / 2 |
| Size | d=128, 2 layers, 4 heads (0.5–1.3M params) | d=256, 3+3 layers (4.0M) | 278M per task | 278.6M |
| Regularization | dropout 0.3, **word dropout 0.1**, grad clip 1.0, early stopping | dropout 0.1 | dropout 0.1, early stopping | same |
| Selection metric | dev macro-F1 | dev word accuracy | dev macro-F1 | mean of A dev and C dev macro-F1 |
| Training time (T4) | ≈1 min per run | 16.6 min | 3–8 min per run | 14–16 min per run |

Mixed precision (fp16) on the GPU; best checkpoint kept by early stopping; train and dev loss logged every epoch.

**Loss curves** (`M1_loss_curves.png`, `M3_loss_curves.png`, `M1_normalizer_continued.png`, per-run `runs/*/curves.png`):
- *Language ID (all models):* train and dev loss fall together and flatten. Dev loss is lowest after ~3–4 epochs for XLM-R; later epochs raise dev loss slightly while dev F1 still creeps up, and early stopping on F1 handles it.
- *Sentiment:* **clear overfitting**. For Model 1, dev loss is lowest at epochs 3–5 and then climbs from 0.70 to 1.20 while train loss falls to 0.2; the same pattern, milder, appears for XLM-R and Model 3. The small sentiment data (5.4K texts) is memorized quickly.
- *Normalizer:* train and dev loss fall together without a gap; dev accuracy was still rising at epoch 12 (0.574 → 0.601). Continuing training from the checkpoint **without the optimizer state** set it back (0.601 → 0.581 at epoch 13) and early stopping ended it at 0.59, so the epoch-12 model was frozen.

**Training difficulties.**
1. Dataset B had no Arabic side; we found the sources, joined them on `id`, and wrote an aligner (§3).
2. Google Drive silently lost large files written at the end of Colab sessions: two XLM-R weight files and a results CSV. We added weight-file size checks, per-run result writes, a final Drive flush, and **retrained run 5** with its winning settings (test macro-F1 0.913 vs 0.924 originally; GPU training is not bit-reproducible).
3. Colab quotas forced switching Google accounts mid-project; all notebooks are resumable and skip finished runs.

---

## 6. Model evaluation

**Metrics.** Language ID: token-level **macro-F1** over the 5 tags (every tag counts equally despite English being 56% of tokens), plus accuracy, per-tag F1, and a *merged* macro-F1 with arabic+arabizi → Arabic (the brief's language-level view). Sentiment: **macro-F1** (labels are imbalanced). Normalization: **word accuracy** (exact match) and **character error rate** (CER: edits / gold characters).

### 6.1 Language identification (A test, 262 sentences)

| Model | macro-F1 | accuracy | F1 arabic | F1 arabizi | F1 english | F1 ne |
|---|---|---|---|---|---|---|
| Model 1, no char (run 1) | 0.807 | 0.897 | 0.917 | 0.821 | 0.935 | 0.437 |
| Model 1, + char-CNN (run 2) | 0.879 | 0.941 | 0.995 | 0.908 | 0.964 | 0.576 |
| Model 2 XLM-R (run 5, original / retrained) | 0.924 / 0.913 | 0.960 / 0.956 | 0.995 | 0.932 | 0.977 | 0.754 |
| **Model 3 multitask (run 8)** | **0.927** | **0.961** | 0.995 | 0.930 | 0.979 | **0.769** |
| Model 3 + Arabic cleanup (run 9) | 0.923 | 0.960 | 0.995 | 0.928 | 0.979 | 0.753 |

### 6.2 Sentiment (C test, 818 comments; training data C + C2)

| Model | normalization off | normalization on |
|---|---|---|
| Model 1 | 0.736 (run 3) | 0.759 (run 4) |
| Model 2 XLM-R | 0.840 (run 6; 0.832 trained on C only) | **0.851** (run 7) |
| Model 3 multitask | 0.837 (run 8) | 0.840 (run 9) |

Neutral is the hardest class for every model (XLM-R per-class F1: negative 0.83, neutral 0.81, positive 0.91).

### 6.3 Normalizer (Franco → Arabic, spellings never seen in training)

| Test set | greedy word acc. | CER | beam 5 + word list | correct form in top 5 |
|---|---|---|---|---|
| B test (Egyptian, 23,456 words) | 0.646 | 0.090 | **0.709** | 0.881 |
| B2 test (real Franco, Levantine, 3,026) | 0.530 | 0.143 | 0.558 | 0.814 |
| D_synth Franco words (327) | 0.590 (beam top-1) | 0.152 | 0.636 (CER 0.129) | 0.758 |

The Egyptian word list adds 7 points on B (`elkawafel`: beam `الكوافل` → list `القوافل`) but little on Levantine B2. Remaining errors are mostly vowels and similar-sounding letters (ذ/ز, ق/ك). **On D_synth, 64 of the 327 Franco words are the standalone article `el`, which the normalizer always writes `الي`**: in training, `el` almost always appears attached to the next word (`el shabab` → الشباب). This single pattern causes more than half of the D_synth normalization errors.

### 6.4 Final evaluation on D_synth (notebook 09)

D_synth was written to stress exactly what A and C lack: Franco in 63% of posts, Arabic script and English in one sentence in 31%, a language switch **between** sentences in 16 posts, named entities in 42%, English written in Arabic letters, and sarcasm.

*Note: the language-ID numbers below were computed before fixing 6 of the 1,070 gold labels (the Arabic question mark `؟` had been tagged `arabic` instead of `other`); the corrected file is in `data/annotation/`. Re-running notebook 09 updates them by at most ≈0.6 points.*

**Language ID** (macro-F1 / accuracy): Model 1 no char 0.696 / 0.766; Model 1 + char 0.834 / 0.904; Model 2 0.905 / 0.946; **Model 3 0.930 / 0.957**; Model 3 + cleanup 0.926 / 0.954.

**By switch point** (accuracy; `D_synth_lid_by_switch.png`):

| Token position | Model 1 no char | Model 1 + char | Model 2 | Model 3 |
|---|---|---|---|---|
| no switch (593 tokens) | 0.831 | 0.958 | 0.983 | 0.981 |
| switch **within** a sentence (218) | 0.628 | 0.835 | 0.862 | **0.894** |
| switch **between** sentences (16) | 0.688 | 0.938 | 1.000 | 1.000 |

The first word after an intra-sentential switch is the hardest position for every model: context points to the previous language, so the model must rely on the word itself. Switches at a sentence boundary are easy for the XLM-R models (only 16 tokens, so treat this with caution).

**By script** (accuracy): Franco words 0.960 / 0.939 / 0.991 / 0.979 (Model 1 no char / + char / Model 2 / Model 3); Arabic-script words 0.689 / 0.975 / 0.975 / 0.975; English 0.622 / 0.861 / 0.880 / 0.919; **named entities 0.246 / 0.410 / 0.705 / 0.820**. Without char features, Model 1 labels unknown Arabic-script words almost at random. Names remain the weakest category for every model.

**Normalization through the full pipeline** (accuracy of the normalized form over all 1,070 words): 0.788 / 0.839 / 0.873 / 0.874 with the tags of Model 1 no char / + char / Model 2 / Model 3. **English in Arabic letters:** the rule list found 4 of the 9 loanwords (0.44 recall) with no false alarms on 232 other Arabic words; unlisted words such as `الكوتش` (coach) are missed.

**Sentiment** (macro-F1):

| Model | off | on | posts with Franco (68): off → on |
|---|---|---|---|
| Model 1 | 0.574 | 0.589 | 0.536 → 0.580 |
| Model 2 XLM-R | (checkpoint lost) | **0.873** | 0.862 (on) |
| Model 3 | 0.593 | **0.766** | **0.485 → 0.770** |

### 6.5 Examples

Correct, Model 3 language ID:
`Mo/ne Salah/ne is/english the/english king/english 👑/other ,/other rabena/arabizi ykhalih/arabizi`
`المذيع/arabic ده/arabic annoying/english جدا/arabic ,/other بيقاطع/arabic الضيف/arabic`

Incorrect: `el hotel kan dirty` → `hotel` tagged **ne** (an English common noun read as a business name).

Pipeline (notebook 06): `bgd 7elwa` → `بجد حلوه`; `mesh fahem leh el video da` → `مش فاهم له الي فيديو دا` (`leh` → له instead of ليه; the article error `الي`). Names wrongly tagged Franco get transliterated: `yousra` → يسري, `bts` → بتس.

Sentiment, XLM-R: correct `الماتش النهارده كان boring جدا و Ahly ماعملش حاجة` → negative; correct `kont mestaneyo yekon a7san men keda, honestly disappointed` → negative. Wrong: `howa leh kol 7aga fel balad di ghalya keda?` (gold negative, predicted neutral: a complaint phrased as a question); `3amla eh ya Nour? long time!` (gold neutral, predicted positive: a friendly greeting).

---

## 7. Model comparison

**Which model is best?** For language ID, **Model 3** (multitask): best on both test sets (0.927 A test, 0.930 D_synth) and clearly best on names. For sentiment, **Model 2 with normalization** (0.851 on C test, 0.873 on D_synth). For normalization, Model 1's encoder–decoder is the only normalizer and it is shared by all systems.

**Traditional (from-scratch) vs Transformer-based pretrained models.** Model 1 is 4.5 points behind XLM-R on Haifa language ID with char features (0.879 vs 0.924) using ~500× fewer parameters, but 9–10 points behind on sentiment (0.736–0.759 vs 0.840–0.851). Language ID depends mostly on **spelling**, which a char-CNN learns from 2K sentences; sentiment depends on **meaning**, which needs pretraining on far more text. On the out-of-domain D_synth the gap widens (sentiment 0.59 vs 0.87): the from-scratch model's vocabulary does not cover the new posts.

**Pretrained vs the others.** XLM-R never produces unknown words (subwords), was pretrained on Arabic and English, and converges in 2–4 epochs. Its weaknesses are Franco, which it splits into fragments, and names. Fine-tuning a separate model per task (Model 2) and sharing one encoder (Model 3) give practically the same results: −0.3 to −1.0 on sentiment and +1.3 on language ID for multitask, with **half the total parameters**. The sentiment task appears to help the encoder recognize names (F1 ne 0.77 vs 0.75).

**Effect of architecture.**
- *Char features:* +7.2 macro-F1 for Model 1 on A test, entirely on words unknown to the vocabulary (accuracy 0.731 → 0.859 on those 31% of words; 0.972 → 0.979 on known words).
- *Normalization:* small effect on EESA (+2.3 Model 1, +1.1 XLM-R; within run-to-run variation), because only ~5% of comments contain Franco and much of what the tagger marks as Franco there is actually Latin-script names. On D_synth's Franco-heavy posts it is large for Model 3 (0.485 → 0.770). A model that never saw Franco during sentiment training benefits most from seeing it converted to Arabic script.
- *Decoding:* beam search + word list +6–7 points over greedy for the normalizer.

**Training time and compute.**

| | Parameters | Training (T4) | Test inference |
|---|---|---|---|
| Model 1 tagger / classifier | 0.5–1.3M | ≈1 min | < 1 s |
| Model 1 normalizer | 4.0M | 16.6 min | 4.5 s greedy for 23K words |
| Model 2 (per task) | 278M | 3–8 min | 0.4–1.3 s |
| Model 3 (both tasks) | 278.6M | 14–16 min | 1.4–2.2 s |

**Challenges.** No parallel Franco–Arabic data (solved by joining NileChat sources plus an aligner); noisy and swapped labels in A; EESA without Franco, so the normalization ablation needed a Franco-heavy test set; Colab/Drive file loss and quota limits.

**Limitations per model.**
- *Model 1:* closed vocabulary; overfits sentiment quickly; weak on names (F1 0.58).
- *Normalizer:* trained on LLM Franco; standalone `el` → `الي`; Egyptian-biased (Levantine `g` = ق confuses it); vowel choices.
- *Model 2:* Franco fragmentation; names; neutral vs mild complaint.
- *Model 3:* sentiment slightly below Model 2.
- *All:* single seed; D_synth is synthetic, with one set of labels.

---

## 8. Conclusion

We built a complete pipeline for Egyptian code-switched text that tags every word's language, converts Franco to Arabic script, and classifies sentiment, and we compared a Transformer written from scratch with fine-tuned and multitask XLM-R models. Pretrained multilingual encoders win on every task, and a single multitask encoder is as good as two task-specific ones. A small from-scratch Transformer is competitive for language identification **only with character features**. Franco normalization matters little on public sentiment data, which contains little Franco, but strongly on Franco-heavy text. The main open problems are named entities, the first word after an intra-sentential switch, and the normalizer's handling of the detached article. Natural next steps: a rule or training examples for standalone `el`, keeping the optimizer state when continuing training, more seeds, and a human-annotated real-world test set.

---

## Bonus sections

**Live demonstration.** An 83-second screen recording of the app running the trained models (all three models and the comparison view): https://drive.google.com/file/d/1aJVy1-ZyJfD7GQ0uuLlBVEiJVsTaCXaV/view (also `reports/demo/live_demo.mp4`).

**Interactive application (5.1).** `app/app.py` (Gradio), launched by `collab_notebooks/08_demo_app_colab.ipynb` with a public link. The user types or pastes text, chooses Model 1, 2 or 3 (or compares all three side by side), and sees color-coded language tags per word (hover to see how a word was normalized), the normalized text, the sentiment and its probabilities. It is connected to the real checkpoints through `src/pipeline.py`, and gives feedback on empty or overlong input.

**Synthetic challenge set (related to 5.3).** D_synth (108 posts, 1,070 tokens) was written with an AI assistant to cover targeted phenomena, with gold labels following our annotation guidelines (`docs/annotation_guidelines.md`). It is released in `data/annotation/` and **is not a sample of real social-media text**; a human-collected, double-annotated set (guidelines, pre-annotation tool and agreement computation are ready) would be needed for the dataset-release bonus.

---

## Reproducibility

Notebook order: 01 → 02 (local) → 02b → 03 → 05 → 06 → 07 → 09 (Colab), 08 for the demo. Code in `src/`, results in `reports/*.csv`, figures in `reports/figures/`. Seed 42; every run's configuration, per-epoch log and selection decision are saved next to its checkpoint in `runs/`.
