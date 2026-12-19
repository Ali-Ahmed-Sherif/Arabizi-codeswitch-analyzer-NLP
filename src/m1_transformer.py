"""Model 1: a Transformer written from scratch in PyTorch.

Only basic layers are used (Linear, Embedding, LayerNorm, Dropout). No nn.Transformer*,
no nn.MultiheadAttention, no pretrained weights. Built step by step:
  1. scaled dot-product attention + padding mask + causal (look-ahead) mask   <- this step
  2. multi-head attention
  3. positional encoding
  4. encoder layer / encoder
  5. decoder layer / decoder
  6. task heads (token tagger, sentence classifier, encoder-decoder normalizer)
"""
import math

import torch
import torch.nn as nn


# ---------------------------------------------------------------- step 1: attention and masks
def scaled_dot_product_attention(q, k, v, mask=None, dropout=None):
    """Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V

    q: (..., Lq, d_k)   one query vector per position that is "asking"
    k: (..., Lk, d_k)   one key vector per position that can be "looked at"
    v: (..., Lk, d_v)   the information each looked-at position hands over
    mask: bool, broadcastable to (..., Lq, Lk); True = allowed to attend, False = blocked
    Returns (output (..., Lq, d_v), attention weights (..., Lq, Lk)).
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)      # similarity of every query with every key
    if mask is not None:
        scores = scores.masked_fill(~mask, float('-inf'))  # blocked pairs get -inf -> weight 0 after softmax
    weights = torch.softmax(scores, dim=-1)                # each row sums to 1
    weights = torch.nan_to_num(weights, nan=0.0)           # a row with every key blocked gives NaN -> 0
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


def padding_mask(ids, pad_id):
    """(B, L) token ids -> (B, 1, 1, L) bool: True where the KEY is a real token, False where it is <pad>.
    The two singleton dims broadcast over attention heads and query positions."""
    return (ids != pad_id)[:, None, None, :]


def causal_mask(length, device=None):
    """(1, 1, L, L) bool lower-triangular matrix: position i may attend to positions 0..i only (no peeking ahead).
    Used in the decoder so that predicting character i cannot use characters i+1, i+2, ..."""
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))[None, None]


# ---------------------------------------------------------------- step 2: multi-head attention
class MultiHeadAttention(nn.Module):
    """h attention "heads" in parallel, each working in a smaller space of size d_k = d_model / h.

    x_q  (B, Lq, d_model): the sequence that asks (queries)
    x_kv (B, Lk, d_model): the sequence that is looked at (keys / values)
      self-attention : x_q = x_kv = x                 (encoder, and decoder over its own characters)
      cross-attention: x_q = decoder, x_kv = encoder   (decoder looking at the Franco input)
    """

    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, 'd_model must be divisible by n_heads'
        self.h, self.d_k = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)   # all heads' query projections packed in one matrix
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)   # mixes the concatenated heads back together
        self.dropout = nn.Dropout(dropout)
        self.last_weights = None                 # kept for visualisation: (B, h, Lq, Lk)

    def _split(self, x):
        """(B, L, d_model) -> (B, h, L, d_k): give every head its own slice."""
        B, L, _ = x.shape
        return x.view(B, L, self.h, self.d_k).transpose(1, 2)

    def forward(self, x_q, x_kv, mask=None):
        q, k, v = self._split(self.w_q(x_q)), self._split(self.w_k(x_kv)), self._split(self.w_v(x_kv))
        out, w = scaled_dot_product_attention(q, k, v, mask, self.dropout)   # (B, h, Lq, d_k)
        self.last_weights = w.detach()
        B, _, Lq, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(B, Lq, self.h * self.d_k)  # concatenate heads
        return self.w_o(out)


# ---------------------------------------------------------------- step 3: positional encoding
class PositionalEncoding(nn.Module):
    """Attention itself ignores word order (it's a weighted sum over a SET). We add a fixed vector per position:
    PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(pos / 10000^(2i/d)).
    Each dimension pair is a wave of a different speed, so every position gets a unique, smooth "barcode"."""

    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe[None])          # (1, max_len, d_model), saved with the model, not trained
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):                             # x: (B, L, d_model)
        return self.dropout(x + self.pe[:, :x.size(1)])


# ---------------------------------------------------------------- step 4: encoder
class FeedForward(nn.Module):
    """Position-wise feed-forward: the same small MLP applied to every token separately."""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    """Pre-LayerNorm encoder layer (more stable than the original post-LN when training from scratch):
        x = x + Dropout(SelfAttention(LN(x)))     tokens exchange information
        x = x + Dropout(FeedForward(LN(x)))       each token processes what it gathered
    The "x + ..." residual connections let gradients flow straight through deep stacks."""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, mask))
        return x + self.drop(self.ff(self.ln2(x)))


class Encoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.ln(x)


# ---------------------------------------------------------------- step 5: decoder
class DecoderLayer(nn.Module):
    """x = x + MaskedSelfAttention(LN(x))          look at the Arabic characters written so far (causal mask)
       x = x + CrossAttention(LN(x), encoder_out)  look at the Franco input characters
       x = x + FeedForward(LN(x))"""

    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d_model), nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask, src_mask):
        h = self.ln1(x)
        x = x + self.drop(self.self_attn(h, h, tgt_mask))
        x = x + self.drop(self.cross_attn(self.ln2(x), memory, src_mask))
        return x + self.drop(self.ff(self.ln3(x)))


class Decoder(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x, memory, tgt_mask, src_mask):
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, src_mask)
        return self.ln(x)


# ---------------------------------------------------------------- step 6: task models
class CharCNN(nn.Module):
    """Character features per word: char embeddings -> 1-D convolution (looks at 3-char windows, e.g. 'a3y')
    -> max over the word. Gives every word a spelling-based vector, even when the word itself is <unk>."""

    def __init__(self, n_chars, char_dim=32, out_dim=64, kernel=3, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=pad_id)
        self.conv = nn.Conv1d(char_dim, out_dim, kernel, padding=kernel // 2)

    def forward(self, chars):                          # chars: (B, L, W) char ids of each word
        B, L, W = chars.shape
        c = chars.view(B * L, W)
        x = torch.relu(self.conv(self.emb(c).transpose(1, 2)))          # (B*L, out_dim, W)
        valid = (c != self.pad_id)[:, None, :]
        x = x.masked_fill(~valid, -1e4).max(-1).values                   # max-pool over real characters
        x = x.masked_fill(~valid.any(-1), 0.0)                           # padded words -> zero vector
        return x.view(B, L, -1)


class WordEncoder(nn.Module):
    """Shared front-end for the LID tagger and the sentiment classifier:
    word embedding (+ optional char-CNN vector, concatenated then projected) -> positional encoding -> encoder."""

    def __init__(self, vocab_size, d_model, n_heads, n_layers, d_ff, dropout, pad_id, n_chars=None, char_out=64, max_len=512):
        super().__init__()
        self.pad_id, self.d_model = pad_id, d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.char_cnn = CharCNN(n_chars, out_dim=char_out) if n_chars else None
        self.proj = nn.Linear(d_model + char_out, d_model) if n_chars else None
        self.pe = PositionalEncoding(d_model, max_len, dropout)
        self.encoder = Encoder(n_layers, d_model, n_heads, d_ff, dropout)

    def encode(self, ids, chars=None):
        mask = padding_mask(ids, self.pad_id)
        x = self.emb(ids) * math.sqrt(self.d_model)
        if self.char_cnn is not None:
            x = self.proj(torch.cat([x, self.char_cnn(chars)], dim=-1))
        return self.encoder(self.pe(x), mask), mask


class TokenTagger(WordEncoder):
    """Language ID: one label per word (sequence labelling)."""

    def __init__(self, n_tags, **kw):
        super().__init__(**kw)
        self.head = nn.Linear(self.d_model, n_tags)

    def forward(self, ids, chars=None):
        h, _ = self.encode(ids, chars)
        return self.head(h)                            # (B, L, n_tags)


class SentenceClassifier(WordEncoder):
    """Sentiment: encoder -> mean over real (non-pad) tokens -> one label per sentence."""

    def __init__(self, n_classes, **kw):
        super().__init__(**kw)
        self.drop = nn.Dropout(kw.get('dropout', 0.1))
        self.head = nn.Linear(self.d_model, n_classes)

    def forward(self, ids, chars=None):
        h, mask = self.encode(ids, chars)
        m = mask[:, 0, 0, :, None].to(h.dtype)          # (B, L, 1)
        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
        return self.head(self.drop(pooled))


class Seq2SeqNormalizer(nn.Module):
    """Character-level encoder-decoder: Franco characters in -> Arabic characters out."""

    def __init__(self, src_vocab, tgt_vocab, d_model=256, n_heads=4, n_enc=3, n_dec=3, d_ff=512, dropout=0.1,
                 pad_id=0, max_len=64):
        super().__init__()
        self.pad_id, self.d_model = pad_id, d_model
        self.src_emb = nn.Embedding(src_vocab, d_model, padding_idx=pad_id)
        self.tgt_emb = nn.Embedding(tgt_vocab, d_model, padding_idx=pad_id)
        self.pe = PositionalEncoding(d_model, max_len, dropout)
        self.encoder = Encoder(n_enc, d_model, n_heads, d_ff, dropout)
        self.decoder = Decoder(n_dec, d_model, n_heads, d_ff, dropout)
        self.out = nn.Linear(d_model, tgt_vocab)

    def encode(self, src):
        mask = padding_mask(src, self.pad_id)
        return self.encoder(self.pe(self.src_emb(src) * math.sqrt(self.d_model)), mask), mask

    def decode(self, tgt_in, memory, src_mask):
        tgt_mask = padding_mask(tgt_in, self.pad_id) & causal_mask(tgt_in.size(1), tgt_in.device)
        h = self.decoder(self.pe(self.tgt_emb(tgt_in) * math.sqrt(self.d_model)), memory, tgt_mask, src_mask)
        return self.out(h)                             # (B, T, tgt_vocab)

    def forward(self, src, tgt_in):                    # teacher forcing: tgt_in = <s> + target[:-1]
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    @torch.no_grad()
    def greedy(self, src, bos, eos, max_len=40):
        memory, src_mask = self.encode(src)
        ys = torch.full((src.size(0), 1), bos, dtype=torch.long, device=src.device)
        done = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
        for _ in range(max_len):
            nxt = self.decode(ys, memory, src_mask)[:, -1].argmax(-1)
            nxt = nxt.masked_fill(done, self.pad_id)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt == eos
            if done.all():
                break
        return ys[:, 1:]

    @torch.no_grad()
    def beam_search(self, src, bos, eos, k=5, max_len=40):
        """src: (1, S). Returns up to k (char_ids, length-normalised log-prob), best first."""
        memory, src_mask = self.encode(src)
        beams, finished = [([bos], 0.0)], []
        for _ in range(max_len):
            seqs = torch.tensor([b[0] for b in beams], device=src.device)
            n = len(beams)
            logp = torch.log_softmax(self.decode(seqs, memory.expand(n, -1, -1), src_mask.expand(n, -1, -1, -1))[:, -1].float(), -1)
            cand = []
            for i, (s, sc) in enumerate(beams):
                top = logp[i].topk(k)
                cand += [(s + [j], sc + lp) for lp, j in zip(top.values.tolist(), top.indices.tolist())]
            cand.sort(key=lambda c: -c[1])
            beams = []
            for s, sc in cand:
                (finished if s[-1] == eos else beams).append((s, sc))
                if len(beams) == k:
                    break
            if len(finished) >= k or not beams:
                break
        finished += beams
        finished = [(s[1:-1] if s[-1] == eos else s[1:], sc / len(s)) for s, sc in finished]
        return sorted(finished, key=lambda c: -c[1])[:k]
