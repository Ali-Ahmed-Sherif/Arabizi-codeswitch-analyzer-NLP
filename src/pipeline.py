"""End-to-end inference for the Code-Switching Analyzer (used by the demo notebook and the Gradio app).

    text --> words --> (1) language tag per word          [selected model]
                   --> (2) normalized form per word       [frozen Model 1 normalizer for arabizi, spelling cleanup for arabic]
                   --> (3) sentiment of the normalized text [selected model]

Models (all loaded from <ROOT>/runs, the folder the Colab notebooks write to):
  Model 1 (from scratch): language ID = run 2 (char-CNN), sentiment = run 4 (normalization on)
  Model 2 (XLM-R, two separate fine-tunes): language ID = run 5, sentiment = run 7 (normalization on)
  Model 3 (XLM-R multitask, one encoder + two heads): run 9 (normalization on), else run 8
"""
import collections
import json
import math
import re
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from . import m1_transformer as m1
from .text_utils import AR, LAT, arabic_cleanup, franco_cleanup, arabic_script_english

TOKEN_RE = re.compile(r'<url>|<user>|\w+|[^\w\s]')
SPECIAL_SEQ = ('<pad>', '<unk>', '<s>', '</s>')
MAX_CHARS, MAX_WORDS, MAX_SENT_TOK = 20, 192, 160


class Vocab:
    """Same vocabulary class as the training notebooks."""

    def __init__(self, counter=None, min_freq=1, specials=('<pad>', '<unk>'), itos=None):
        self.itos = list(itos) if itos is not None else \
            list(specials) + sorted(t for t, c in counter.items() if c >= min_freq and t not in specials)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.unk = self.stoi['<unk>']
        self.n_special = sum(t in SPECIAL_SEQ for t in self.itos[:4])

    def __len__(self):
        return len(self.itos)

    def encode(self, toks):
        return [self.stoi.get(t, self.unk) for t in toks]

    def decode(self, ids):
        return ''.join(self.itos[i] for i in ids if i >= self.n_special)


def tokenize(text):
    return TOKEN_RE.findall(text)


class MultiTaskXLMR(nn.Module):
    """Model 3 (same definition as notebook 07)."""

    def __init__(self, encoder, n_tags, n_sent, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        h = encoder.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.tok_head = nn.Linear(h, n_tags)
        self.sent_head = nn.Sequential(nn.Linear(h, h), nn.Tanh(), nn.Dropout(dropout), nn.Linear(h, n_sent))

    def forward(self, input_ids, attention_mask, task):
        hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.tok_head(self.drop(hs)) if task == 'lid' else self.sent_head(self.drop(hs[:, 0]))


MODEL_NAMES = {'m1': 'Model 1: Transformer from scratch', 'm2': 'Model 2: XLM-R (separate fine-tunes)',
               'm3': 'Model 3: XLM-R multitask'}


class Analyzer:
    def __init__(self, root, device=None, xlmr_name='xlm-roberta-base', build_encoder=None, variants=False):
        """root: project folder containing data/processed and runs. build_encoder: optional factory for a (tiny) encoder in tests."""
        self.root = Path(root)
        self.runs = self.root / 'runs'
        self.data = self.root / 'data' / 'processed'
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        labels = json.load(open(self.data / 'labels.json', encoding='utf-8'))
        self.tags, self.sents = labels['lid'], labels['sentiment']
        self.xlmr_name, self.build_encoder = xlmr_name, build_encoder
        self.available, self.missing = [], {}
        self._load_normalizer()
        for key, fn in [('m1', self._load_m1), ('m2', self._load_m2), ('m3', self._load_m3)]:
            try:
                fn(); self.available.append(key)
            except Exception as e:            # a missing checkpoint disables that model only
                self.missing[key] = f'{type(e).__name__}: {e}'
        # ablation variants for evaluation: m1_nochar (run 1), m1_off (run 3, normalization off), m3_off (run 8)
        self.variants = []
        if variants:
            for key, fn in [('m1_nochar', self._load_m1_nochar), ('m1_off', self._load_m1_off), ('m3_off', self._load_m3_off)]:
                try:
                    fn(); self.variants.append(key)
                except Exception as e:
                    self.missing[key] = f'{type(e).__name__}: {e}'

    # ------------------------------------------------------------ loading
    def _sel(self, group):
        return json.load(open(self.runs / f'{group}_selection.json'))['winner']

    def _load_normalizer(self):
        fz = self.runs / 'FROZEN_normalizer'
        ck = torch.load(fz / 'normalizer_frozen.pt', map_location='cpu')
        self.src_cv, self.tgt_cv = Vocab(itos=ck['src_itos']), Vocab(itos=ck['tgt_itos'])
        self.max_norm = ck.get('max_norm', 30)
        self.norm = m1.Seq2SeqNormalizer(len(self.src_cv), len(self.tgt_cv), pad_id=0, max_len=self.max_norm + 8, **ck['model_cfg'])
        self.norm.load_state_dict(ck['state_dict']); self.norm.to(self.device).eval()
        self.lexicon = set(json.load(open(fz / 'egyptian_wordlist.json', encoding='utf-8')))
        self.bos, self.eos = self.tgt_cv.stoi['<s>'], self.tgt_cv.stoi['</s>']
        self._fr_cache = {}

    def _load_m1(self):
        a_train = pd.read_json(self.data / 'A_lid_train.jsonl', lines=True)     # the LID vocabulary is rebuilt exactly as in training
        self.lid_wv = Vocab(collections.Counter(w.lower() for s in a_train.tokens for w in s), min_freq=2)
        self.lid_cv = Vocab(collections.Counter(ch for s in a_train.tokens for w in s for ch in w.lower()))
        ck = torch.load(self.runs / self._sel('run2_lid_m1_char') / 'best.pt', map_location='cpu')
        self.m1_lid = m1.TokenTagger(len(self.tags), vocab_size=len(self.lid_wv), pad_id=0, n_chars=len(self.lid_cv),
                                     max_len=MAX_WORDS + 8, **ck['model_cfg'])
        self.m1_lid.load_state_dict(ck['state_dict']); self.m1_lid.to(self.device).eval()
        ck = torch.load(self.runs / self._sel('run4_sent_m1_norm') / 'best.pt', map_location='cpu')
        self.sent_wv, self.sent_cv = Vocab(itos=ck['vocab_itos']), Vocab(itos=ck['char_itos'])
        self.m1_char = ck['char_feats']
        self.m1_sent = m1.SentenceClassifier(len(self.sents), vocab_size=len(self.sent_wv), pad_id=0,
                                             n_chars=len(self.sent_cv) if self.m1_char else None, max_len=MAX_SENT_TOK + 8, **ck['model_cfg'])
        self.m1_sent.load_state_dict(ck['state_dict']); self.m1_sent.to(self.device).eval()

    def _load_m1_nochar(self):
        ck = torch.load(self.runs / self._sel('run1_lid_m1_nochar') / 'best.pt', map_location='cpu')
        self.m1_lid_nochar = m1.TokenTagger(len(self.tags), vocab_size=len(self.lid_wv), pad_id=0, n_chars=None, max_len=MAX_WORDS + 8, **ck['model_cfg'])
        self.m1_lid_nochar.load_state_dict(ck['state_dict']); self.m1_lid_nochar.to(self.device).eval()

    def _load_m1_off(self):
        # run 3 vocabulary is rebuilt from its (raw, not normalized) training text, exactly as in notebook 05
        choice = self.runs / 'sentiment_training_data.json'
        use_c2 = 'C2' in (json.load(open(choice))['sentiment_training_data'] if choice.exists() else 'C train + C2 egypt')
        texts = list(pd.read_json(self.data / 'C_sent_train.jsonl', lines=True).text)
        if use_c2:
            texts += list(pd.read_json(self.data / 'C2_sent_egypt.jsonl', lines=True).text)
        toks = [tokenize(t.lower()) for t in texts]
        self.off_wv = Vocab(collections.Counter(w for s in toks for w in s), min_freq=2)
        self.off_cv = Vocab(collections.Counter(ch for s in toks for w in s for ch in w))
        ck = torch.load(self.runs / self._sel('run3_sent_m1') / 'best.pt', map_location='cpu')
        self.off_char = ck['char_feats']
        self.m1_sent_off = m1.SentenceClassifier(len(self.sents), vocab_size=len(self.off_wv), pad_id=0,
                                                 n_chars=len(self.off_cv) if self.off_char else None, max_len=MAX_SENT_TOK + 8, **ck['model_cfg'])
        self.m1_sent_off.load_state_dict(ck['state_dict']); self.m1_sent_off.to(self.device).eval()

    def _load_m3_off(self):
        from transformers import AutoModel
        ck = torch.load(self.runs / 'run8_multitask' / 'best_model.pt', map_location='cpu')
        enc = self.build_encoder() if self.build_encoder else AutoModel.from_pretrained(ck.get('model_name', self.xlmr_name))
        self.m3_off = MultiTaskXLMR(enc, len(self.tags), len(self.sents))
        self.m3_off.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck['state_dict'].items()})
        self.m3_off.to(self.device).eval()

    def _load_m2(self):
        from transformers import AutoTokenizer, AutoModelForTokenClassification, AutoModelForSequenceClassification
        lid_dir, sent_dir = self.runs / 'run5_lid_xlmr' / 'best', self.runs / 'run7_sent_xlmr_norm' / 'best'
        self.xtok = AutoTokenizer.from_pretrained(lid_dir)
        self.m2_lid = AutoModelForTokenClassification.from_pretrained(lid_dir).float().to(self.device).eval()
        self.m2_sent = AutoModelForSequenceClassification.from_pretrained(sent_dir).float().to(self.device).eval()

    def _load_m3(self):
        from transformers import AutoModel, AutoTokenizer
        path = next(p for p in [self.runs / 'run9_multitask_norm' / 'best_model.pt', self.runs / 'run8_multitask' / 'best_model.pt'] if p.exists())
        ck = torch.load(path, map_location='cpu')
        enc = self.build_encoder() if self.build_encoder else AutoModel.from_pretrained(ck.get('model_name', self.xlmr_name))
        self.m3 = MultiTaskXLMR(enc, len(self.tags), len(self.sents))
        self.m3.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck['state_dict'].items()})
        self.m3.to(self.device).eval()
        self.m3_run = path.parent.name
        if not hasattr(self, 'xtok'):
            self.xtok = AutoTokenizer.from_pretrained(self.xlmr_name)

    # ------------------------------------------------------------ the three steps
    @torch.no_grad()
    def _tags_xlmr(self, words, model, multitask=False):
        enc = self.xtok([words], is_split_into_words=True, truncation=True, max_length=256, return_tensors='pt')
        ids, att = enc['input_ids'].to(self.device), enc['attention_mask'].to(self.device)
        logits = model(ids, att, 'lid') if multitask else model(input_ids=ids, attention_mask=att).logits
        pred = logits[0].argmax(-1).tolist()
        tags, seen = ['other'] * len(words), set()
        for pos, w in enumerate(enc.word_ids(0)):
            if w is not None and w not in seen:
                seen.add(w); tags[w] = self.tags[pred[pos]]
        return tags

    @torch.no_grad()
    def tag(self, words, key):
        """key: m1 (run 2, char-CNN), m1_nochar (run 1), m2 (run 5), m3 (run 9), m3_off (run 8)."""
        if not words:
            return []
        if key in ('m1', 'm1_nochar'):
            low = [w.lower() for w in words[:MAX_WORDS]]
            ids = torch.tensor([self.lid_wv.encode(low)], device=self.device)
            if key == 'm1_nochar':
                pred = self.m1_lid_nochar(ids, None)[0].argmax(-1).tolist()
            else:
                chars = [self.lid_cv.encode(list(w[:MAX_CHARS])) or [self.lid_cv.unk] for w in low]
                ch = torch.zeros((1, len(low), max(len(c) for c in chars)), dtype=torch.long, device=self.device)
                for j, c in enumerate(chars):
                    ch[0, j, :len(c)] = torch.tensor(c)
                pred = self.m1_lid(ids, ch)[0].argmax(-1).tolist()
            return [self.tags[k] for k in pred] + ['other'] * (len(words) - len(low))
        if key == 'm2':
            return self._tags_xlmr(words, self.m2_lid)
        return self._tags_xlmr(words, self.m3 if key == 'm3' else self.m3_off, multitask=True)

    @torch.no_grad()
    def normalize_franco(self, word, k=5):
        """Frozen normalizer: beam search (k) + first candidate found in the Egyptian word list."""
        key = franco_cleanup(word)
        if key not in self._fr_cache:
            src = torch.tensor([self.src_cv.encode(list(key[:self.max_norm])) or [self.src_cv.unk]], device=self.device)
            cands = [self.tgt_cv.decode(s) for s, _ in self.norm.beam_search(src, self.bos, self.eos, k=k, max_len=self.max_norm + 2)]
            in_lex = [c for c in cands if c and all(w in self.lexicon for w in c.split())]
            pick = in_lex[0] if in_lex else (cands[0] if cands else key)
            self._fr_cache[key] = (' '.join(arabic_cleanup(w) for w in pick.split()) or word, cands)
        return self._fr_cache[key]

    def normalize(self, text, words, spans, tags):
        rows, pieces, last = [], [], 0
        for (a, b), w, g in zip(spans, words, tags):
            new, how = w, 'unchanged'
            if w in ('<url>', '<user>'):
                how = 'placeholder'
            elif g == 'arabizi' and LAT.search(w):
                new, cands = self.normalize_franco(w)
                how = 'Franco -> Arabic (beam: ' + ' | '.join(cands[:3]) + ')'
            elif g == 'arabic' and AR.search(w):
                eng = arabic_script_english(w)
                new = arabic_cleanup(w)
                how = f'English in Arabic letters ("{eng}"); spelling cleanup' if eng else ('spelling cleanup' if new != w else 'unchanged')
            rows.append({'word': w, 'tag': g, 'normalized': new, 'how': how})
            pieces += [text[last:a], new]; last = b
        pieces.append(text[last:])
        return ''.join(pieces), rows

    def _m1_sent(self, text, model, wv, cv, use_char):
        toks = tokenize(text.lower())[:MAX_SENT_TOK] or ['<unk>']
        ids = torch.tensor([wv.encode(toks)], device=self.device)
        ch = None
        if use_char:
            chars = [cv.encode(list(w[:MAX_CHARS])) or [cv.unk] for w in toks]
            ch = torch.zeros((1, len(toks), max(len(c) for c in chars)), dtype=torch.long, device=self.device)
            for j, c in enumerate(chars):
                ch[0, j, :len(c)] = torch.tensor(c)
        return model(ids, ch)[0]

    @torch.no_grad()
    def sentiment(self, text, key):
        """key: m1 (run 4, normalized input), m1_off (run 3, raw input), m2 (run 7), m3 (run 9), m3_off (run 8)."""
        if key == 'm1':
            logits = self._m1_sent(text, self.m1_sent, self.sent_wv, self.sent_cv, self.m1_char)
        elif key == 'm1_off':
            logits = self._m1_sent(text, self.m1_sent_off, self.off_wv, self.off_cv, self.off_char)
        else:
            enc = self.xtok(text, truncation=True, max_length=256, return_tensors='pt')
            ids, att = enc['input_ids'].to(self.device), enc['attention_mask'].to(self.device)
            if key == 'm2':
                logits = self.m2_sent(input_ids=ids, attention_mask=att).logits[0]
            else:
                logits = (self.m3 if key == 'm3' else self.m3_off)(ids, att, 'sent')[0]
        p = torch.softmax(logits.float(), -1).tolist()
        return self.sents[max(range(len(p)), key=p.__getitem__)], dict(zip(self.sents, p))

    def analyze(self, text, key='m2'):
        """Full system output for one text with one model."""
        if key not in self.available:
            raise ValueError(f'{MODEL_NAMES.get(key, key)} is not available: {self.missing.get(key, "unknown model")}')
        text = text.strip()
        ms = list(TOKEN_RE.finditer(text))
        words, spans = [m.group() for m in ms], [(m.start(), m.end()) for m in ms]
        tags = self.tag(words, key)
        normalized, rows = self.normalize(text, words, spans, tags)
        label, probs = self.sentiment(normalized, key)
        return {'model': MODEL_NAMES[key], 'text': text, 'tokens': rows, 'normalized_text': normalized, 'sentiment': label, 'probabilities': probs}
