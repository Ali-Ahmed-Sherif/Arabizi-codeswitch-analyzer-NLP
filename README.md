# Cross-Lingual Code-Switching Analyzer

An NLP system for Egyptian social-media text that mixes **Arabic script**, **Franco (Arabizi)** and **English**. For every post it gives a **language tag per word**, **normalizes Franco into Arabic script**, and predicts the **sentiment**. It compares a **Transformer built from scratch**, **fine-tuned XLM-R** and a **multitask XLM-R**, and includes an **interactive app** connected to the trained models.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white&labelColor=555)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-EE4C2C?logo=pytorch&logoColor=white&labelColor=555)
![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-XLM--R-FFB000?labelColor=555)
![Multitask](https://img.shields.io/badge/Multitask-shared%20encoder-8E24AA?labelColor=555)
![Gradio](https://img.shields.io/badge/Gradio-live%20app-F97316?logo=gradio&logoColor=white&labelColor=555)
![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white&labelColor=555)
![Tasks](https://img.shields.io/badge/Tasks-LID%20%C2%B7%20Normalization%20%C2%B7%20Sentiment-2E7D32?labelColor=555)

> **Input:** `el movie كانت gamda gedan 😍`
> **Tags:** arabizi · english · arabic · arabizi · arabizi · other
> **Normalized:** `ال movie كانت جامده جدا 😍`
> **Sentiment:** positive

🎬 **Live demo video** (the app running the trained models): [Google Drive](https://drive.google.com/file/d/1aJVy1-ZyJfD7GQ0uuLlBVEiJVsTaCXaV/view) · [`reports/demo/live_demo.mp4`](reports/demo/live_demo.mp4)

📄 **Full report (PDF):** [`reports/report.pdf`](reports/report.pdf) · 🧪 **Notebooks:** [`collab_notebooks/`](collab_notebooks) · 🗂️ **Guidelines for the test set:** [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md)

---

## Demo: the app running on the trained models

**Analyze** (Model 3 shown): color-coded tag per word, the normalized form under each Franco word, sentiment with probabilities, and a per-word table with the beam-search candidates.

![App: analyze](reports/figures/app_analyze_model3.png)

**Compare all models** on the same sentence: the three models disagree on `gamed` (Model 2 says Franco, Models 1 and 3 say English).

![App: compare](reports/figures/app_compare.png)

<details><summary>Same sentence with Model 1 (Transformer from scratch)</summary>

![App: Model 1](reports/figures/app_analyze_model1.png)
</details>

---

## How it works

![System overview](reports/figures/arch_system.png)

1. **Language ID** tags every word (`arabic`, `arabizi`, `english`, `ne`, `other`): sequence labelling, one label per token.
2. **Normalization:** words tagged `arabizi` go through a character-level encoder–decoder (beam search + an Egyptian word list); `arabic` words get spelling cleanup (أ/إ/آ→ا, ى→ي, ة→ه, `جداااا`→`جدا`); English written in Arabic letters is detected (`لايك` → *like*); English and names stay unchanged.
3. **Sentiment** is predicted from the normalized text.

---

## The three models

| | Model 1: Transformer from scratch | Model 2: XLM-R, separate fine-tunes | Model 3: XLM-R multitask |
|---|---|---|---|
| Idea | attention, multi-head attention, positional encoding, encoder, decoder and masks **written by hand** | pretrained multilingual encoder, one fine-tune per task | **one** shared encoder, two heads, trained on both tasks by alternating batches |
| Tokenizer | own word + character vocabularies (`<pad>`, `<unk>`, `<s>`, `</s>`) | SentencePiece subwords (first subword labelled) | same as Model 2 |
| Size | 0.5–1.3M (+4M normalizer) | 278M per task | 278.6M for both |

### Model 1: attention and encoder, written by hand ([`src/m1_transformer.py`](src/m1_transformer.py))
No `nn.Transformer*` or `nn.MultiheadAttention`; every notebook checks this.

![Attention](reports/figures/arch_attention.png)
![Model 1 encoder](reports/figures/arch_model1.png)

### The normalizer: a character-level encoder–decoder (same building blocks)
![Normalizer](reports/figures/arch_normalizer.png)

### Models 2 and 3
![Models 2 and 3](reports/figures/arch_models23.png)

XLM-R cuts Franco into fragments (2.07 pieces per Franco word vs 1.21 per English word), one reason Franco is the hardest script:

![Tokenizer](reports/figures/shot_tokenizer.png)

---

## Results

| Task (test set) | Model 1 | Model 2 | Model 3 |
|---|---|---|---|
| Language ID macro-F1, Haifa test | 0.807 → **0.879** with char features | 0.924 | **0.927** |
| Language ID macro-F1, challenge set D_synth | 0.696 → 0.834 | 0.905 | **0.930** |
| Sentiment macro-F1, EESA test (normalization off / on) | 0.736 / 0.759 | 0.840 / **0.851** | 0.837 / 0.840 |
| Sentiment macro-F1, D_synth (off / on) | 0.574 / 0.589 | – / **0.873** | 0.593 / **0.766** |
| Training time on a T4 | ~1 min | 3–8 min per task | 14 min for both |

Normalizer (Franco → Arabic, spellings never seen in training): **70.9%** word accuracy on Egyptian test words (beam 5 + word list); the correct spelling is in the top 5 for **88%**.

<table>
<tr><td><img src="reports/figures/res_lid.png" alt="Language ID"></td><td><img src="reports/figures/res_sentiment.png" alt="Sentiment"></td></tr>
<tr><td><img src="reports/figures/res_char_ablation.png" alt="Char ablation"></td><td><img src="reports/figures/res_normalizer.png" alt="Normalizer"></td></tr>
<tr><td><img src="reports/figures/D_synth_lid_by_switch.png" alt="By switch point"></td><td><img src="reports/figures/res_compute.png" alt="Size vs accuracy"></td></tr>
</table>

![Per-tag F1](reports/figures/res_per_tag.png)

**Takeaways**
- **Character features are essential for the from-scratch model:** +7.2 macro-F1, all of it on the 31% of words its vocabulary doesn't know (accuracy on them 0.73 → 0.86).
- **One multitask encoder is as good as two separate ones**, with half the parameters. It's the best language identifier and the best on names.
- **Normalization barely changes EESA** (only ~5% of its comments contain Franco) **but helps a lot on Franco-heavy text:** Model 3 sentiment 0.59 → 0.77.
- **The first word after a switch inside a sentence is the hardest position** for every model.
- Pretraining matters far more for sentiment (meaning) than for language ID (spelling).

### Training curves
![Model 1 loss curves](reports/figures/M1_loss_curves.png)
![Model 3 loss curves](reports/figures/M3_loss_curves.png)
<table><tr>
<td><img src="reports/figures/M2_run5_curves_lr5e-05.png" alt="XLM-R language ID"></td>
<td><img src="reports/figures/M1_normalizer_continued.png" alt="Normalizer"></td>
</tr></table>

### Example outputs (from the executed notebooks)
![Pipeline](reports/figures/shot_pipeline.png)
![LID examples](reports/figures/shot_lid_examples.png)
![Sentiment examples](reports/figures/shot_sentiment_examples.png)

---

## Data

| Code | Dataset | Used for |
|---|---|---|
| A | Haifa Arabizi code-switching corpus (Shehadi & Wintner, 2022): 29.8K tokens with word-level tags | language ID |
| B | NileChat Arabizi-Egy **joined with its Arabic-script source** NileChat LHV-Egy and aligned word by word (469K pairs) | normalizer |
| B2 | arbml Arabizi_Transliteration (real Franco, Levantine) | normalizer test |
| C / C2 | EESA (Egyptian Arabic–English YouTube comments) / ArSarcasm-v2, Egyptian rows | sentiment |
| D_synth | **Synthetic** challenge set: 108 Egyptian code-switched posts written with an AI assistant, with gold labels | final test |

<table><tr>
<td><img src="reports/figures/A_haifa_tag_distribution.png" alt="Haifa tags"></td>
<td><img src="reports/figures/B_normalizer_alignment.png" alt="Aligner"></td>
</tr></table>

---

## Repository

```
notebooks/          01 exploration · 02 preprocessing · 04 step-by-step attention checks   (local, CPU)
collab_notebooks/   02b normalizer pairs · 03 Model 2 · 05 Model 1 · 06 normalization runs ·
                    07 Model 3 · 08 demo + app · 09 final evaluation                       (Colab, executed)
src/                m1_transformer.py · pipeline.py · text_utils.py · align.py · d_synth.py
app/app.py          Gradio app
docs/               report.md · annotation_guidelines.md
reports/            report.pdf · figures/ · make_figures.py · build_report.py
data/annotation/    D_synth challenge set
```

## How to run
1. **Local (CPU, Python 3.10+):** `pip install -r requirements.txt`, then `notebooks/01_exploration` and `02_preprocessing`.
2. **Google Colab (T4):** put the project at `MyDrive/NLP_final_project/` and run 02b, 03, 05, 06, 07 and 09. Each notebook checks its inputs, skips finished runs and saves to Drive. The gated NileChat data needs the Colab secret `HF_TOKEN`.
3. **App:** run `collab_notebooks/08_demo_app_colab.ipynb`. It prints a public Gradio link.

Seed 42 everywhere; test sets are never used for training or model selection.

## Limitations
The Haifa data mixes Egyptian and Levantine Arabizi and has noisy name labels. The normalizer learned from LLM-generated Franco, and it always writes a standalone `el` as `الي`. EESA contains little Franco. D_synth is synthetic, with a single set of labels. All results use one seed.
