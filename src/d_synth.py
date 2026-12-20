"""Parse data/annotation/D_synth_source.txt (synthetic challenge set, written with an AI assistant) into the same
two-file format a human-annotated D uses (docs/annotation_guidelines.md):
    D_synth_posts.csv   post_id, text, sentiment, dialect, source, annotator
    D_synth_tokens.csv  post_id, sent_id, token_id, token, lid, normalized, english_in_arabic

Usage:  python -m src.d_synth
"""
import re
import sys
from pathlib import Path

import pandas as pd

from .text_utils import AR, LAT, arabic_cleanup

SENT = {'P': 'positive', 'N': 'negative', 'U': 'neutral'}
SENT_END = {'.', '!', '?', '؟'}
NO_SPACE_BEFORE = {'.', ',', '!', '?', '؟', '،'}


def parse_unit(u):
    """One markup unit -> (token, lid, normalized, english_in_arabic)."""
    if u.startswith('~'):
        return u[1:], 'other', u[1:], ''
    if u.startswith('^'):
        return u[1:], 'ne', u[1:], ''
    if '=' in u:
        w, norm = u.split('=', 1)
        return w, 'arabizi', norm.replace('_', ' '), ''
    if '@' in u:
        w, eng = u.split('@', 1)
        return w, 'arabic', arabic_cleanup(w), eng
    if not re.search(r'\w', u):      # no letters/digits at all: punctuation (incl. Arabic ؟ ،) and emoji
        return u, 'other', u, ''
    if LAT.search(u):                 # includes mixed tokens like الlaptop: tagged by their English content
        return u, 'english', u, ''
    if AR.search(u):
        return u, 'arabic', arabic_cleanup(u), ''
    return u, 'other', u, ''          # punctuation, emoji, digits


def parse(src):
    posts, tokens = [], []
    lines = [l for l in Path(src).read_text(encoding='utf-8').splitlines() if l.strip() and not l.startswith('#')]
    for i, line in enumerate(lines, 1):
        lab, body = [x.strip() for x in line.split('|', 1)]
        units = body.split()
        # fel=في ال style multi-word targets are written with a space after '='; re-attach them to their unit
        merged = []
        for u in units:
            if merged and '=' in merged[-1] and not LAT.search(u) and AR.search(u) and '@' not in u and not u.startswith(('^', '~')) \
                    and merged[-1].split('=', 1)[1] in ('في', 'على', 'علي') and u == 'ال':
                merged[-1] += '_' + u
            else:
                merged.append(u)
        pid, sid, words = f'S{i:03d}', 1, []
        for j, u in enumerate(merged, 1):
            tok, lid, norm, eng = parse_unit(u)
            tokens.append({'post_id': pid, 'sent_id': sid, 'token_id': j, 'token': tok, 'lid': lid, 'normalized': norm, 'english_in_arabic': eng})
            words.append(tok)
            if tok in SENT_END and j < len(merged):
                sid += 1
        text = ''
        for w in words:
            text += w if (not text or w in NO_SPACE_BEFORE) else ' ' + w
        posts.append({'post_id': pid, 'text': text, 'sentiment': SENT[lab], 'dialect': 'egyptian',
                      'source': 'synthetic (written with an AI assistant)', 'annotator': 'AI-generated gold labels'})
    return pd.DataFrame(posts), pd.DataFrame(tokens)


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
    ann = root / 'data' / 'annotation'
    P, T = parse(ann / 'D_synth_source.txt')
    P.to_csv(ann / 'D_synth_posts.csv', index=False, encoding='utf-8-sig')
    T.to_csv(ann / 'D_synth_tokens.csv', index=False, encoding='utf-8-sig')
    print(f'{len(P)} posts, {len(T)} tokens ->', ann)
