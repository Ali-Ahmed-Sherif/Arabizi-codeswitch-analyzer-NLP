# Cross-Lingual Code-Switching Analyzer: Egyptian Arabic / Franco (Arabizi) / English

NLP course final project, **Option 1**. Given a social-media sentence that mixes Arabic script, Franco (Arabic written in Latin letters and digits: `3`=ع, `7`=ح, `2`=ء/ق, `5`=خ) and English, the system outputs:

1. **Word-level language ID**: one tag per token: `arabic`, `arabizi`, `english`, `ne` (named entity), `other`
2. **Normalization**: Franco → Arabic script, Arabic spelling variants unified, English and names unchanged (English written in Arabic letters is detected, e.g. لايك → *like*)
3. **Sentiment** of the whole sentence: positive / neutral / negative

```
input:      el movie كانت gamda gedan
tags:       arabizi english arabic arabizi arabizi
normalized: ال movie كانت جامده جدا
sentiment:  positive
```

## Three modeling approaches

| | Model 1: Transformer from scratch | Model 2: XLM-R, fine-tuned per task | Model 3: XLM-R multitask |
|---|---|---|---|
| What | Attention, multi-head attention, positional encoding, encoder, decoder, padding and causal masks **written by hand** in PyTorch (`src/m1_transformer.py`, no `nn.Transformer*` / `nn.MultiheadAttention`) | `xlm-roberta-base` fine-tuned separately for token classification and sequence classification | One shared XLM-R encoder with a token head (language ID) and a sentence head (sentiment), trained jointly by alternating batches |
| Tokenizer | Own word + character vocabularies built from the training split (`<pad>`, `<unk>`, `<s>`, `</s>`) | XLM-R SentencePiece (first subword of each word labelled, others `-100`) | same as Model 2 |
| Language ID | encoder + per-token head, ± char-CNN features | token classification | token head |
| Sentiment | encoder + mean pooling + head | sequence classification | head on `<s>` |
| Normalizer | **character-level encoder–decoder** (Franco → Arabic), beam search k=5 + Egyptian word list | uses the Model 1 normalizer | uses the Model 1 normalizer |
| Size | 0.5–4 M parameters | 278 M per task | 278 M for both tasks |

## Data

| Code | Dataset | Used for |
|---|---|---|
| A | Haifa Arabizi code-switching corpus (Shehadi & Wintner, 2022): 29.8K tokens, word-level tags | language ID |
| B | UBC-NLP NileChat Arabizi-Egy (LLM-transliterated Egyptian) joined with its Arabic-script source NileChat LHV-Egy → 469K aligned word pairs | normalizer |
| B2 | arbml Arabizi_Transliteration (real Franco, Levantine) | normalizer, extra test |
| C | EESA: Egyptian Arabic–English code-switched YouTube comments | sentiment |
| C2 | ArSarcasm-v2, Egyptian rows | extra sentiment data (kept: better on C dev) |
| D_synth | **Synthetic** challenge set: 108 Egyptian code-switched posts (1,070 tokens) **written with an AI assistant** with gold tags, normalized forms and sentiment (`data/annotation/`). Not collected from social media | final test (challenge set) |
| D | Real posts collected and annotated by the team with [`docs/annotation_guidelines.md`](docs/annotation_guidelines.md); pre-annotated by notebook 08, corrected by hand | final test (when available) |

Raw and processed data are not in the repo (licences, size). Notebooks 01–02 and 02b rebuild them.

## Results so far (test sets; model selection always on dev)

**Language ID** (A test, token-level macro-F1 over 5 tags)

| Model | macro-F1 | accuracy | F1 arabizi | F1 ne |
|---|---|---|---|---|
| Model 1, no char features (run 1) | 0.807 | 0.897 | 0.821 | 0.437 |
| Model 1, + char-CNN (run 2) | 0.879 | 0.941 | 0.908 | 0.576 |
| Model 2, XLM-R (run 5) | 0.924 (retrained copy used in the pipeline: 0.913) | 0.960 | 0.932 | 0.754 |
| Model 3, multitask (run 8) | **0.927** | 0.961 | 0.930 | 0.769 |
| Model 3, multitask with Arabic cleanup (run 9) | 0.923 | 0.960 | 0.928 | 0.753 |

**Sentiment** (C test, macro-F1; training data C + C2)

| Model | normalization off | normalization on |
|---|---|---|
| Model 1 | 0.736 (run 3) | 0.759 (run 4) |
| Model 2, XLM-R | 0.840 (run 6) | 0.851 (run 7) |
| Model 3, multitask | 0.837 (run 8) | 0.840 (run 9) |

**Normalizer** (Franco → Arabic, words never seen in training)

| Test set | greedy word accuracy | CER | beam 5 + word list | correct answer in top 5 |
|---|---|---|---|---|
| B test (Egyptian) | 0.646 | 0.090 | 0.709 | 0.881 |
| B2 test (real Franco, Levantine) | 0.530 | 0.143 | 0.558 | 0.814 |

**Synthetic challenge set D_synth** (notebook 09): language ID macro-F1 0.696 / 0.834 / 0.905 / **0.930** (Model 1 no char / + char / Model 2 / Model 3); accuracy on the first word after a switch **within** a sentence 0.63 / 0.84 / 0.86 / 0.89; sentiment macro-F1 Model 1 0.574 → 0.589, Model 2 0.873 (on), Model 3 **0.593 → 0.766** with normalization; normalizer 0.636 word accuracy (64 of 327 Franco words are a standalone `el`, always written `الي`).

Full write-up: [`docs/report.md`](docs/report.md).

**Multitask vs separate (Model 3 vs Model 2).** One shared encoder does both tasks as well as two separate fine-tunes: language ID +1.3 (0.927 vs 0.913 for the retrained run 5), sentiment −0.3 (off) and −1.0 (on), with half the total parameters.

**Ablations.** Char features: +7.2 macro-F1 for Model 1 language ID, all of it on words the vocabulary doesn't know (accuracy on unknown words 0.73 → 0.86). Normalization: +2.3 (Model 1) and +1.1 (XLM-R) on EESA, within run-to-run variation. EESA has Franco in only ~5% of comments, so the self-annotated set D is the real test.

## Repository

```
notebooks/            local notebooks (CPU)
  01_exploration      datasets A, B, B2, C, C2: quality checks, charts, limitations, preprocessing decisions
  02_preprocessing    final train/dev/test files (+ preprocessing_log.csv)
  04_model1_build     step-by-step checks of attention and masks
collab_notebooks/     Google Colab notebooks (T4 GPU), executed copies with outputs
  02b  normalizer word pairs (B joined with LHV, consonant-skeleton aligner with 1→2 / 2→1 matches)
  03   Model 2: XLM-R language ID (run 5) and sentiment (runs 6, C vs C+C2)
  05   Model 1: language ID ± char features (runs 1, 2), sentiment (run 3), normalizer (run N)
  06   normalizer continued + frozen, normalization pipeline, runs 4 and 7 (normalization on)
  07   Model 3 multitask (runs 8, 9) vs Model 2
  08   live demonstration, Gradio app, pre-annotation of dataset D
  09   final evaluation on D (synthetic and/or real): language ID by script and switch point, normalization, sentiment off vs on, agreement
src/
  m1_transformer.py   Model 1 (all Transformer parts by hand)
  text_utils.py       cleaning, script detection, Arabic spelling cleanup, dialect markers, Arabic-script English
  align.py            Franco ↔ Arabic word aligner for the normalizer data
  pipeline.py         end-to-end inference for the three models (+ ablation variants for evaluation)
  d_synth.py          builds the synthetic challenge set D_synth from its annotated source text
app/app.py            Gradio app (analyze with one model, or compare all three)
docs/                 annotation guidelines for dataset D
data/annotation/      D_synth (synthetic challenge set: source + posts/tokens CSVs)
reports/              figures and result tables
```

## How to run

1. **Local (CPU, Python 3.10+):** `pip install -r requirements.txt`, then run `notebooks/01_exploration` and `02_preprocessing`.
2. **Google Colab:** put the project folder at `MyDrive/NLP_final_project/` and run the Colab notebooks in order: 02b (CPU), 03, 05, 06, 07 (T4 GPU). Each notebook checks its inputs first, skips finished runs on restart, writes results to Drive after every run and flushes Drive at the end. The gated NileChat datasets need a Hugging Face token stored as the Colab secret `HF_TOKEN`.
3. **Demo / app:** run `collab_notebooks/08_demo_app_colab` on Colab. It prints every model's output on example sentences and opens the Gradio app with a public link. Locally: `python -m app.app --root <folder with data/processed and runs>`.

Every run uses seed 42. Test sets are never used for training or for choosing hyperparameters.

## Limitations

- A mixes Egyptian and Levantine Arabizi (~27% of dialect-marked sentences are Levantine), and its `ne` tag comes from a noisy "shared" label.
- The normalizer is trained on **LLM-transliterated** Franco. Its errors are mostly vowels and similar-sounding letters; Latin-script names that the tagger marks as Franco get "normalized" wrongly.
- EESA contains very little Franco, so the normalization ablation can only be measured properly on D.
- D_synth is synthetic: written and labelled with an AI assistant (one set of labels, no inter-annotator agreement). Results on it show behaviour on targeted phenomena (Franco, switch points, names), not performance on real social-media text.
- Model selection used one seed; differences of 1–2 points on 818 test comments are within run-to-run variation.
