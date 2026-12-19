"""Word alignment between a Franco line and its Arabic-script line (B <-> LHV).

Idea: map both sides to a coarse CONSONANT SKELETON in one shared alphabet, e.g.
    t7weel -> T H W L        تحويل -> T H W L
then align the two word sequences monotonically (left to right) with dynamic programming.
Allowed moves: 1->1, 1->2, 2->1 word matches, or skip one word on either side.
Each match is scored by the similarity of the two skeletons (0..1); a match is KEPT only
if its score >= threshold, so misaligned or paraphrased words are discarded.
"""
import re
from functools import lru_cache

try:
    from rapidfuzz.distance import Indel

    def _sim(a, b):
        return Indel.normalized_similarity(a, b)
except ImportError:                      # slower fallback, same measure
    from difflib import SequenceMatcher

    def _sim(a, b):
        return SequenceMatcher(None, a, b).ratio()

# ---------------------------------------------------------------- skeleton alphabets
# Confusable sounds share one class: ق/ء/أ -> 2, ج/غ -> G, ح/ه -> H, ت/ط/ث -> T, د/ض -> D, ز/ذ/ظ -> Z, س/ص -> S
AR_CLASS = {
    'ب': 'B', 'ت': 'T', 'ث': 'T', 'ج': 'G', 'ح': 'H', 'خ': 'X', 'د': 'D', 'ذ': 'Z', 'ر': 'R', 'ز': 'Z',
    'س': 'S', 'ش': 'C', 'ص': 'S', 'ض': 'D', 'ط': 'T', 'ظ': 'Z', 'ع': '3', 'غ': 'G', 'ف': 'F', 'ق': '2',
    'ك': 'K', 'ل': 'L', 'م': 'M', 'ن': 'N', 'ه': 'H', 'و': 'W', 'ي': 'Y', 'ء': '2', 'ئ': '2', 'ؤ': '2',
    'پ': 'B', 'ڤ': 'F', 'گ': 'G', 'چ': 'C',
}   # ا أ إ آ ى ة and diacritics are vowels -> dropped
# Franco: digraphs first, then single characters. Vowels a e i o u are dropped.
FR_DIGRAPHS = [("7'", 'X'), ("3'", 'G'), ('kh', 'X'), ('sh', 'C'), ('ch', 'C'), ('gh', 'G'), ('th', 'T'), ('dh', 'Z')]
FR_CLASS = {
    'b': 'B', 'p': 'B', 't': 'T', '6': 'T', 'g': 'G', 'j': 'G', '7': 'H', 'h': 'H', '5': 'X', 'x': 'X',
    'd': 'D', 'r': 'R', 'z': 'Z', 's': 'S', '9': 'S', '3': '3', 'f': 'F', 'v': 'F', '2': '2', 'q': '2',
    '8': '2', 'k': 'K', 'c': 'K', 'l': 'L', 'm': 'M', 'n': 'N', 'w': 'W', 'y': 'Y',
}
EDGE_PUNCT = re.compile(r'^[\W_]+|[\W_]+$')


def _collapse(s):
    return re.sub(r'(.)\1+', r'\1', s)          # doubled consonant (shadda) counts once


@lru_cache(maxsize=500_000)
def ar_skeleton(word):
    return _collapse(''.join(AR_CLASS.get(ch, '') for ch in word))


@lru_cache(maxsize=500_000)
def fr_skeleton(word):
    w = word.lower()
    for dg, c in FR_DIGRAPHS:
        w = w.replace(dg, c)
    return _collapse(''.join(ch if ch in 'XCGTZ' else FR_CLASS.get(ch, '') for ch in w))


@lru_cache(maxsize=1_000_000)
def score(fr_skel, ar_skel):
    if not fr_skel and not ar_skel:
        return 0.5                                # e.g. 'a' vs 'ا': uninformative
    if not fr_skel or not ar_skel:
        return 0.0
    return _sim(fr_skel, ar_skel)


def _is_arabic_word(w):
    return any('\u0600' <= ch <= '\u06FF' for ch in w) and not re.search(r'[A-Za-z0-9٠-٩]', w)


def _is_franco_word(w):
    return bool(re.search(r'[A-Za-z]', w)) and not re.search(r'[\u0600-\u06FF]', w)


# ---------------------------------------------------------------- DP alignment
MOVES = [(1, 1), (1, 2), (2, 1)]
SKIP = -0.05          # small cost for skipping a word, so real matches are preferred


def align_line(fr_line, ar_line, band=6):
    """Return a list of (franco_words, arabic_words, score) matches for one aligned line pair.
    franco_words / arabic_words are tuples of 1 or 2 words (edge punctuation removed)."""
    F = [w for w in (EDGE_PUNCT.sub('', x) for x in fr_line.split()) if w]
    A = [w for w in (EDGE_PUNCT.sub('', x) for x in ar_line.split()) if w]
    n, m = len(F), len(A)
    if n == 0 or m == 0:
        return []
    fs = [fr_skeleton(w) for w in F]
    as_ = [ar_skeleton(w) for w in A]
    NEG = float('-inf')
    best = [[NEG] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    best[0][0] = 0.0
    for i in range(n + 1):
        jc = i * m / n
        lo, hi = max(0, int(jc) - band), min(m, int(jc) + band + 1)
        for j in range(lo, hi + 1):
            cur = best[i][j]
            if cur == NEG:
                continue
            for di, dj in MOVES:                          # word matches
                if i + di <= n and j + dj <= m:
                    s = score(''.join(fs[i:i + di]), ''.join(as_[j:j + dj]))
                    if di + dj == 3:
                        s -= 0.02                         # tiny bias toward 1->1 when equally good
                    if cur + s > best[i + di][j + dj]:
                        best[i + di][j + dj] = cur + s
                        back[i + di][j + dj] = (i, j, s)
            for di, dj in ((1, 0), (0, 1)):               # skips
                if i + di <= n and j + dj <= m and cur + SKIP > best[i + di][j + dj]:
                    best[i + di][j + dj] = cur + SKIP
                    back[i + di][j + dj] = (i, j, None)
    if best[n][m] == NEG:
        return []
    out, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj, s = back[i][j]
        if s is not None:
            out.append((tuple(F[pi:i]), tuple(A[pj:j]), round(s + (0.02 if (i - pi) + (j - pj) == 3 else 0), 3)))
        i, j = pi, pj
    return out[::-1]


def align_pairs(line_pairs, threshold=0.75):
    """Align many (franco_line, arabic_line) pairs. Returns rows
    (franco, arabic, score, n_franco_words, n_arabic_words, status). Used by multiprocessing workers."""
    rows = []
    for fr, ar in line_pairs:
        for f, a, s in align_line(fr, ar):
            rows.append((' '.join(f), ' '.join(a), s, len(f), len(a), classify_match(f, a, s, threshold)))
    return rows


def classify_match(fr_words, ar_words, s, threshold=0.75):
    """'kept' or a discard reason. Only Franco words -> Arabic-script words with a good skeleton score are kept."""
    if not all(_is_franco_word(w) for w in fr_words):
        return 'franco side not a Latin word (number / mixed / Arabic)'
    if not all(_is_arabic_word(w) for w in ar_words):
        return 'arabic side not an Arabic word (Latin / number)'
    if s < threshold:
        return f'low similarity (< {threshold})'
    return 'kept'
