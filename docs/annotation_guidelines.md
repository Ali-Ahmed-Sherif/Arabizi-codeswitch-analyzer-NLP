# Annotation Guidelines — Dataset D (self-annotated Egyptian code-switching sample)

Dataset D is the **final test set** for every model. It is never used for training or for choosing hyperparameters.
It must contain what the public datasets lack: Egyptian posts that mix **Arabic script, Franco (Arabizi) and English**,
including posts that switch **between sentences** and posts with **named entities**.

---

## 1. Collecting the posts

| Rule | Detail |
|---|---|
| Source | Public posts/comments only (YouTube comments, public Facebook pages, X/Twitter, Reddit r/Egypt). No private messages or closed groups. |
| Language | Egyptian Arabic mixed with English and/or Franco. Every post must contain **at least two of**: Arabic script, Franco, English. |
| Target size | **150–200 posts** (≈ 2,000–3,000 tokens). |
| Mix to aim for | ≥ 40% with Franco words · ≥ 40% with Arabic script + English in the **same** sentence · ≥ 20% with **2+ sentences** that switch language **between** sentences · ≥ 30% with a named entity (person, place, brand, show). |
| Privacy | Remove usernames and @handles (write `<user>`), links (write `<url>`), phone numbers. Do not record the author. |
| Duplicates | Skip copies and near-copies. Skip posts that are only emoji, only a link, or only one word. |
| Balance | Try to get all three sentiments (positive / neutral / negative); don't collect only praise. |

Save the collected posts as **`data/raw/D_raw.txt`**, one post per line (replace line breaks inside a post by ` / `).
The Colab notebook `08_demo_app_colab.ipynb` (cell "D pre-annotation") then creates pre-filled annotation files from it:
the models fill in a **first guess**, and the annotator **corrects every row**. Never accept a guess without reading it.

---

## 2. Files

**`D_posts.csv`**: one row per post

| column | values |
|---|---|
| `post_id` | D001, D002, … |
| `text` | the post (after removing handles/links) |
| `sentiment` | `positive` / `neutral` / `negative` (rules in §5) |
| `dialect` | `egyptian` / `other` / `unclear` |
| `source` | youtube / facebook / twitter / reddit / other |
| `annotator` | initials |

**`D_tokens.csv`**: one row per token

| column | values |
|---|---|
| `post_id`, `sent_id`, `token_id` | post, sentence number inside the post (from 1), token number inside the post (from 1) |
| `token` | the token exactly as written |
| `lid` | `arabic` / `arabizi` / `english` / `ne` / `other` (rules in §3) |
| `normalized` | the normalized form (rules in §4) |

Tokenization is done for you (words, and every punctuation mark / emoji as its own token). If a token is clearly split wrongly, fix it and renumber.

---

## 3. Language tag per token (`lid`)

Use **exactly** these 5 tags; they are the same as in our training data (Haifa set, after our mapping).

| Tag | When | Examples |
|---|---|---|
| `arabic` | Arabic **script** word (Egyptian or MSA), **including English loanwords written in Arabic letters** | كانت · جدا · مش · لايك · فيديو |
| `arabizi` | Arabic word written in **Latin letters/digits** (Franco), including the article and conjunctions | gamda · 3ayez · 7aga · msh · el · w · ya |
| `english` | English word in Latin letters | movie · the · love · amazing |
| `ne` | Named entity: people, places, organisations, brands, shows, in **any** script | Mohamed Salah · Cairo · محمد رمضان · Netflix |
| `other` | Punctuation, emoji, numbers, URLs/`<url>`, `<user>`, laughter (haha, ههههه), and **French or other languages** | . ! 😂 2024 |

**Decision rules (in order):**
1. Is it a name of a specific person/place/brand/organisation/title? → `ne` (even if it is also an Arabic or English word, e.g. *Amal* the singer).
2. Is it punctuation, emoji, a number, a link, or laughter? → `other`.
3. Arabic script → `arabic`. Latin script: is it Arabic (would you write it in Arabic letters)? → `arabizi`; else → `english`.
4. **Words that are both** (ok, bye, mama, film): decide by the **sentence**. In a Franco sentence (`ok ya 3am`) tag `arabizi` only if it is spelled the Arabic way (`okay` → english, `2oky` → arabizi). If unsure → `english`.
5. **Article / conjunction rule:** `el`, `al`, `il`, `l`, `w`, `we`, `b`, `fe` written separately are `arabizi` (they are Arabic). Same as in training.
6. Mixed tokens (`el-movie`, `الـvideo`): tag by the **content** part (`movie` → english).

---

## 4. Normalized form (`normalized`)

| Tag | What to write |
|---|---|
| `arabizi` | The word in Arabic script, the way an Egyptian would write it, **then spelling-cleaned** (below). `gamda` → جامده · `3ayez` → عايز · `msh` → مش · `el` → ال (write the article alone if it stands alone) |
| `arabic` | The same word, spelling-cleaned: أ/إ/آ → ا · ى → ي · ة → ه · remove diacritics and tatweel (ـ) · letters repeated 3+ times → one (جداااا → جدا). **English loanwords in Arabic letters**: keep the Arabic word and add the English after a `|`, e.g. `لايك|like` |
| `english`, `ne`, `other` | Copy the token unchanged. |

If a Franco word has two possible Arabic spellings, pick the **more common Egyptian** one (`kda` → كده, not كدا). Write what was meant, not a correction of grammar.

---

## 5. Sentiment (`sentiment`, per post)

| Label | When |
|---|---|
| `positive` | Praise, love, joy, thanks, support, admiration (even if one small complaint) |
| `negative` | Criticism, anger, insults, sadness, disappointment, sarcasm whose meaning is negative |
| `neutral` | Questions, requests ("review movie X please"), information, ads, mixed with no clear winner |

Rules: judge the **overall** attitude of the author. **Sarcasm counts by its meaning** ("حلو اوي ده 🙄" about a bad thing → negative). Emoji count (😍 positive, 😡 negative), but the words win when they disagree. If two readings are equally likely → `neutral`.

---

## 6. Inter-annotator agreement (required for the dataset bonus)

1. A **second person** independently annotates the same **40 posts** (randomly chosen, `post_id`s listed by the notebook), in copies named `D_tokens_annotator2.csv` and `D_posts_annotator2.csv`. No discussion before finishing.
2. The evaluation notebook computes **Cohen's κ** for `lid` (per token) and `sentiment` (per post), and the exact-match rate for `normalized` on `arabizi` tokens.
3. Disagreements are then discussed and the first annotator's file is corrected (adjudication). Report κ **before** adjudication.

Interpretation: κ > 0.8 very good · 0.6–0.8 good · 0.4–0.6 moderate.

---

## 7. Checklist before handing in D

- [ ] 150–200 posts, all Egyptian (`dialect`), with the mix targets of §1 roughly met
- [ ] every token has one of the 5 tags; every `arabizi`/`arabic` token has a `normalized` form
- [ ] every post has a sentiment
- [ ] no usernames, links, phone numbers left
- [ ] 40 posts double-annotated; files saved in `data/annotation/`
