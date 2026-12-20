"""Draws the architecture diagrams, the evaluation charts and the output "screenshots" used by README.md and
reports/report.pdf. All numbers are copied from the executed notebooks (source noted next to each table).

    python reports/make_figures.py
"""
import re
from pathlib import Path

import arabic_reshaper
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from bidi.algorithm import get_display
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

matplotlib.use('Agg')
plt.rcParams['font.family'] = ['Arial', 'Segoe UI Emoji', 'Segoe UI Symbol']   # emoji fall back to Segoe
FIG = Path(__file__).resolve().parent / 'figures'
FIG.mkdir(exist_ok=True)
C = {'in': '#E3F2FD', 'm1': '#FFF3E0', 'm2': '#E8F5E9', 'm3': '#F3E5F5', 'norm': '#FFFDE7', 'out': '#ECEFF1', 'att': '#FCE4EC'}


AR_RUN = re.compile(r'[\u0600-\u06FF](?:[\u0600-\u06FF\s]*[\u0600-\u06FF])?')


def ar(s):
    """Display Arabic correctly inside left-to-right lines: each Arabic run is shaped (letters joined) and
    reversed on its own, so the English around it keeps its order. Also shows XLM-R's \u2581 marker as _."""
    s = s.replace('\u2581', '_')
    return AR_RUN.sub(lambda m: get_display(arabic_reshaper.reshape(m.group())), s)


def box(ax, x, y, w, h, text, color, fs=10, bold=False, ec='#455A64'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=1.2', fc=color, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, ar(text), ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', wrap=True)


def arrow(ax, x1, y1, x2, y2, text=None, fs=8, color='#37474F'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=12, lw=1.3, color=color))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 1.2, text, ha='center', va='bottom', fontsize=fs, color=color, style='italic')


def canvas(w=14, h=7):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')
    return fig, ax


def save(fig, name):
    fig.savefig(FIG / name, dpi=170, bbox_inches='tight', facecolor='white'); plt.close(fig)
    print('saved', name)


# ====================================================================== architecture diagrams
def arch_system():
    fig, ax = canvas(15, 6.5)
    ax.text(50, 97, 'System overview: one input sentence, three outputs', ha='center', fontsize=14, fontweight='bold')
    box(ax, 1, 44, 13, 14, 'Input post\n\nel movie كانت\ngamda gedan 😍', C['in'], 9)
    box(ax, 18, 44, 13, 14, 'Tokenizer\nwords, punctuation,\nemoji, <url>, <user>', C['out'], 9)
    box(ax, 35, 40, 15, 22, '1. LANGUAGE ID\nper word\n\nModel 1 / 2 / 3', C['m2'], 10, True)
    box(ax, 55, 70, 18, 14, 'arabizi → frozen normalizer\n(char encoder–decoder,\nbeam 5 + word list)', C['norm'], 8.5)
    box(ax, 55, 44, 18, 14, 'arabic → spelling cleanup\n(أ إ آ→ا, ى→ي, ة→ه)\n+ English-in-Arabic check', C['norm'], 8.5)
    box(ax, 55, 18, 18, 14, 'english / ne / other\n→ unchanged', C['out'], 9)
    box(ax, 76, 44, 10, 14, '2. NORMALIZED\nTEXT', C['norm'], 9, True)
    box(ax, 88, 44, 11, 14, '3. SENTIMENT\n\nModel 1 / 2 / 3', C['m3'], 9, True)
    for a in [(14, 51, 18, 51), (31, 51, 35, 51), (50, 55, 55, 77), (50, 51, 55, 51), (50, 47, 55, 25),
              (73, 77, 81, 58), (73, 51, 76, 51), (73, 25, 81, 44), (86, 51, 88, 51)]:
        arrow(ax, *a)
    ax.text(42.5, 33, ar('tags: arabizi english\narabic arabizi arabizi'), ha='center', fontsize=8.5, color='#1B5E20')
    ax.text(81, 36, ar('ال movie كانت\nجامده جدا 😍'), ha='center', fontsize=9, color='#F57F17')
    ax.text(93.5, 36, 'positive', ha='center', fontsize=10, color='#6A1B9A', fontweight='bold')
    ax.text(50, 4, 'Normalization uses one fixed language-ID model (XLM-R, run 5) and one frozen normalizer for every "normalization on" run.',
            ha='center', fontsize=9, color='#455A64')
    save(fig, 'arch_system.png')


def arch_attention():
    fig, ax = canvas(14, 7)
    ax.text(25, 97, 'Scaled dot-product attention', ha='center', fontsize=13, fontweight='bold')
    ax.text(75, 97, 'Multi-head attention (h heads)', ha='center', fontsize=13, fontweight='bold')
    for i, (lbl, x) in enumerate([('Q', 8), ('K', 20), ('V', 38)]):
        box(ax, x - 4, 4, 8, 7, lbl, C['in'], 11, True)
    box(ax, 6, 18, 18, 8, 'MatMul  Q·Kᵀ', C['att'], 10)
    box(ax, 6, 31, 18, 8, 'Scale  ÷ √d_k', C['att'], 10)
    box(ax, 6, 44, 18, 9, 'Mask (optional)\npadding / causal → −∞', C['att'], 9)
    box(ax, 6, 58, 18, 8, 'Softmax (rows sum to 1)', C['att'], 9.5)
    box(ax, 22, 72, 20, 8, 'MatMul  weights·V', C['att'], 10)
    box(ax, 22, 85, 20, 7, 'output', C['out'], 10)
    for a in [(8, 11, 12, 18), (20, 11, 18, 18), (15, 26, 15, 31), (15, 39, 15, 44), (15, 53, 15, 58), (15, 66, 27, 72), (38, 11, 36, 72), (32, 80, 32, 85)]:
        arrow(ax, *a)
    # multi-head
    for i, lbl in enumerate(['Q', 'K', 'V']):
        box(ax, 55 + i * 12, 4, 9, 7, lbl, C['in'], 11, True)
        box(ax, 55 + i * 12, 17, 9, 8, f'Linear W_{lbl.lower()}', C['m1'], 9)
        arrow(ax, 59.5 + i * 12, 11, 59.5 + i * 12, 17)
        arrow(ax, 59.5 + i * 12, 25, 70, 36)
    for k in range(3):
        box(ax, 58 + k * 1.2, 36 + k * 1.2, 26, 12, '', '#FFFFFF', 9)
    box(ax, 60.4, 38.4, 26, 12, 'scaled dot-product\nattention  × h heads\n(each in d_model / h dims)', C['att'], 9)
    box(ax, 62, 58, 22, 8, 'Concat heads', C['out'], 10)
    box(ax, 62, 71, 22, 8, 'Linear W_o (mix heads)', C['m1'], 10)
    box(ax, 62, 85, 22, 7, 'output (same shape as input)', C['out'], 9)
    for a in [(73, 50.4, 73, 58), (73, 66, 73, 71), (73, 79, 73, 85)]:
        arrow(ax, *a)
    ax.text(25, -4, 'Attention(Q,K,V) = softmax(QKᵀ/√d_k)V', ha='center', fontsize=11, style='italic')
    ax.text(75, -4, 'Implemented by hand in src/m1_transformer.py (no nn.MultiheadAttention)', ha='center', fontsize=9, color='#455A64')
    save(fig, 'arch_attention.png')


def arch_model1():
    fig, ax = canvas(15, 7.5)
    ax.text(50, 98, 'Model 1: Transformer encoder built from scratch (language ID and sentiment)', ha='center', fontsize=13, fontweight='bold')
    box(ax, 2, 4, 16, 8, 'words (own vocabulary,\n<pad>, <unk>)', C['in'], 9)
    box(ax, 22, 4, 16, 8, 'characters of each word', C['in'], 9)
    box(ax, 2, 18, 16, 8, 'Word embedding ×√d', C['m1'], 9)
    box(ax, 22, 18, 16, 8, 'Char-CNN: conv(3) +\nmax over word (run 2)', C['m1'], 8.5)
    box(ax, 8, 32, 24, 7, 'Concat → Linear → d_model', C['m1'], 9)
    box(ax, 8, 44, 24, 7, '+ sinusoidal positional encoding', C['m1'], 9)
    box(ax, 6, 56, 28, 18, 'Encoder layer  × 2\n(pre-LayerNorm)\n\nd_model 128 · 4 heads · FFN 256\ndropout 0.3 · padding mask', C['m1'], 9, True)
    box(ax, 2, 82, 17, 10, 'Linear per word\n→ 5 language tags', C['m2'], 9)
    box(ax, 21, 82, 17, 10, 'Mean over real tokens\n→ Linear → sentiment', C['m3'], 9)
    for a in [(10, 12, 10, 18), (30, 12, 30, 18), (10, 26, 16, 32), (30, 26, 24, 32), (20, 39, 20, 44), (20, 51, 20, 56), (14, 74, 10.5, 82), (26, 74, 29.5, 82)]:
        arrow(ax, *a)
    # encoder layer detail
    ax.text(72, 90, 'Inside one encoder layer', ha='center', fontsize=11, fontweight='bold')
    box(ax, 60, 4, 24, 7, 'x  (B × L × d_model)', C['in'], 9)
    box(ax, 60, 16, 24, 7, 'LayerNorm', C['out'], 9)
    box(ax, 60, 28, 24, 9, 'Multi-head self-attention\n+ padding mask', C['att'], 9)
    box(ax, 60, 42, 24, 7, 'Dropout, + residual', C['out'], 9)
    box(ax, 60, 54, 24, 7, 'LayerNorm', C['out'], 9)
    box(ax, 60, 66, 24, 8, 'Feed-forward: Linear–GELU–Linear', C['m1'], 9)
    box(ax, 60, 79, 24, 7, 'Dropout, + residual', C['out'], 9)
    for a in [(72, 11, 72, 16), (72, 23, 72, 28), (72, 37, 72, 42), (72, 49, 72, 54), (72, 61, 72, 66), (72, 74, 72, 79)]:
        arrow(ax, *a)
    ax.annotate('', xy=(84.5, 45.5), xytext=(84.5, 7.5), arrowprops=dict(arrowstyle='-|>', connectionstyle='arc3,rad=-0.5', color='#90A4AE'))
    ax.annotate('', xy=(84.5, 82.5), xytext=(84.5, 45.5), arrowprops=dict(arrowstyle='-|>', connectionstyle='arc3,rad=-0.5', color='#90A4AE'))
    ax.text(93, 45, 'residual\nconnections', fontsize=8, color='#607D8B', ha='center')
    save(fig, 'arch_model1.png')


def arch_normalizer():
    fig, ax = canvas(15, 6.5)
    ax.text(50, 97, ar('Model 1 normalizer: character-level encoder–decoder  (gamda → جامده)'), ha='center', fontsize=13, fontweight='bold')
    box(ax, 3, 6, 20, 9, 'Franco characters\ng a m d a', C['in'], 9.5)
    box(ax, 3, 21, 20, 8, 'char embedding + PE', C['m1'], 9)
    box(ax, 1, 35, 24, 22, 'Encoder layer × 3\nself-attention\n+ feed-forward\n(d_model 256, 4 heads)', C['m1'], 9, True)
    box(ax, 40, 6, 22, 9, ar('Arabic so far (shifted)\n<s> ج ا م د'), C['in'], 9)
    box(ax, 40, 21, 22, 8, 'char embedding + PE', C['m1'], 9)
    box(ax, 37, 35, 28, 30, 'Decoder layer × 3\n\nmasked self-attention\n(causal + padding mask)\n\ncross-attention to encoder\n\nfeed-forward', C['m1'], 9, True)
    box(ax, 41, 72, 20, 8, 'Linear + softmax\n→ next Arabic char', C['m2'], 9)
    box(ax, 72, 35, 25, 12, 'Beam search (k = 5)\n5 candidate spellings', C['norm'], 9.5)
    box(ax, 72, 55, 25, 12, 'pick the first candidate\nfound in the Egyptian\nword list (127K words)', C['norm'], 9)
    box(ax, 72, 75, 25, 9, ar('جامده  →  spelling cleanup'), C['out'], 10, True)
    for a in [(13, 15, 13, 21), (13, 29, 13, 35), (51, 15, 51, 21), (51, 29, 51, 35), (51, 65, 51, 72), (61, 76, 72, 41), (84.5, 47, 84.5, 55), (84.5, 67, 84.5, 75)]:
        arrow(ax, *a)
    arrow(ax, 25, 46, 37, 46, 'memory (keys, values)')
    ax.text(50, -3, 'Trained with teacher forcing on 425K Franco→Arabic word pairs; at inference it writes one character at a time.',
            ha='center', fontsize=9, color='#455A64')
    save(fig, 'arch_normalizer.png')


def arch_models23():
    fig, ax = canvas(15, 6.2)
    ax.text(25, 97, 'Model 2: two separate fine-tunes', ha='center', fontsize=13, fontweight='bold')
    ax.text(75, 97, 'Model 3: one shared encoder, two heads', ha='center', fontsize=13, fontweight='bold')
    for i, (task, head, col) in enumerate([('A: Haifa (language ID)', 'token-classification head\n(first subword labelled,\nothers −100)', C['m2']),
                                           ('C + C2 (sentiment)', 'sequence-classification\nhead on <s>', C['m3'])]):
        x = 3 + i * 24
        box(ax, x, 6, 20, 8, task, C['in'], 9)
        box(ax, x, 22, 20, 8, 'XLM-R tokenizer\n(SentencePiece, 250K)', C['out'], 8.5)
        box(ax, x, 38, 20, 22, f'XLM-R base\n12 layers · 278M\n(copy {i + 1})', C['m2'], 10, True)
        box(ax, x, 68, 20, 14, head, col, 8.5)
        for a in [(x + 10, 14, x + 10, 22), (x + 10, 30, x + 10, 38), (x + 10, 60, x + 10, 68)]:
            arrow(ax, *a)
    box(ax, 55, 6, 18, 8, 'A batch (language ID)', C['in'], 9)
    box(ax, 77, 6, 18, 8, 'C + C2 batch (sentiment)', C['in'], 9)
    box(ax, 60, 30, 30, 26, 'ONE shared XLM-R encoder\n12 layers · 278M\n\ntrained on both tasks by\nALTERNATING batches\n(LID step, sentiment step, ...)', C['m3'], 10, True)
    box(ax, 53, 68, 20, 14, 'token head\nLinear → 5 tags', C['m2'], 9)
    box(ax, 77, 68, 20, 14, 'sentence head on <s>\nLinear–Tanh–Linear', C['m3'], 9)
    for a in [(64, 14, 70, 30), (86, 14, 80, 30), (70, 56, 63, 68), (80, 56, 87, 68)]:
        arrow(ax, *a)
    save(fig, 'arch_models23.png')


# ====================================================================== evaluation charts (numbers from the run notebooks)
MODELS = ['Model 1\nno char', 'Model 1\n+ char', 'Model 2\nXLM-R', 'Model 3\nmultitask']
COL = ['#FFB74D', '#FB8C00', '#43A047', '#8E24AA']


def bars(ax, groups, series, labels, colors, ylim=(0, 1), fmt='{:.3f}'):
    x = np.arange(len(groups)); w = 0.8 / len(series)
    for i, (s, l, c) in enumerate(zip(series, labels, colors)):
        b = ax.bar(x + (i - (len(series) - 1) / 2) * w, s, w, label=l, color=c)
        for r, v in zip(b, s):
            if v is not None and not np.isnan(v):
                ax.text(r.get_x() + r.get_width() / 2, v + 0.01, fmt.format(v), ha='center', va='bottom', fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(groups); ax.set_ylim(*ylim); ax.grid(axis='y', alpha=0.3)


def res_lid():
    # notebook 05 (runs 1, 2), 03 + 06 (run 5 original/retrained), 07 (run 8), 09 (D_synth)
    a = [0.807, 0.879, 0.924, 0.927]; d = [0.696, 0.834, 0.905, 0.930]
    fig, ax = plt.subplots(figsize=(9, 4))
    bars(ax, MODELS, [a, d], ['A test (Haifa, 262 sentences)', 'D_synth (synthetic challenge set)'], ['#1E88E5', '#90CAF9'], (0.5, 1.0))
    ax.set_ylabel('token-level macro-F1 (5 tags)'); ax.set_title('Language identification: macro-F1'); ax.legend(fontsize=8, loc='lower right')
    save(fig, 'res_lid.png')


def res_sentiment():
    # notebooks 05/06 (Model 1 runs 3/4), 03/06 (XLM-R runs 6/7), 07 (runs 8/9), 09 (D_synth)
    groups = ['Model 1', 'Model 2 XLM-R', 'Model 3 multitask']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    bars(axes[0], groups, [[0.736, 0.840, 0.837], [0.759, 0.851, 0.840]], ['normalization off', 'normalization on'], ['#B0BEC5', '#7B1FA2'], (0.4, 1.0))
    axes[0].set_title('C test (EESA, 818 comments; ~5% with Franco)'); axes[0].set_ylabel('macro-F1'); axes[0].legend(fontsize=8)
    bars(axes[1], groups, [[0.574, np.nan, 0.593], [0.589, 0.873, 0.766]], ['normalization off', 'normalization on'], ['#B0BEC5', '#7B1FA2'], (0.4, 1.0))
    axes[1].set_title('D_synth (108 posts; 63% with Franco)'); axes[1].text(1 - 0.2, 0.42, 'off checkpoint\nlost', ha='center', fontsize=7, color='#757575')
    fig.suptitle('Sentiment: effect of Franco normalization', fontweight='bold')
    plt.tight_layout(); save(fig, 'res_sentiment.png')


def res_normalizer():
    # notebooks 05 (B, B2) and 09 (D_synth)
    groups = ['B test\n(Egyptian, unseen spellings)', 'B2 test\n(real Franco, Levantine)', 'D_synth\nFranco words']
    fig, ax = plt.subplots(figsize=(10, 4))
    bars(ax, groups, [[0.635, 0.549, 0.590], [0.709, 0.558, 0.636], [0.881, 0.814, 0.758]],
         ['beam search top-1', 'beam 5 + Egyptian word list', 'correct form anywhere in top 5'], ['#FFE082', '#FFB300', '#E65100'])
    ax.set_ylabel('word accuracy'); ax.set_title('Franco → Arabic normalizer (Model 1 encoder–decoder)'); ax.legend(fontsize=8, loc='upper right')
    save(fig, 'res_normalizer.png')


def res_char_ablation():
    # notebook 05, cell 12a (A test words unknown to the Model 1 vocabulary vs known)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    bars(ax, ['words NOT in the vocabulary\n(<unk>, 967 = 31%)', 'words in the vocabulary\n(2,138)'], [[0.731, 0.972], [0.859, 0.979]],
         ['Model 1 without char features (run 1)', 'Model 1 + char-CNN (run 2)'], ['#FFB74D', '#FB8C00'], (0.5, 1.05))
    ax.set_ylabel('token accuracy (A test)'); ax.set_title('Char-feature ablation: the gain is on unknown words'); ax.legend(fontsize=8, loc='lower right')
    save(fig, 'res_char_ablation.png')


def res_per_tag():
    # A test per-tag F1: notebooks 05, 03, 07
    tags = ['arabic', 'arabizi', 'english', 'ne', 'other']
    m = np.array([[0.917, 0.821, 0.935, 0.437, 0.927], [0.995, 0.908, 0.964, 0.576, 0.952],
                  [0.995, 0.932, 0.977, 0.754, 0.962], [0.995, 0.930, 0.979, 0.769, 0.959]])
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    im = ax.imshow(m, cmap='Greens', vmin=0.4, vmax=1)
    ax.set_xticks(range(5)); ax.set_xticklabels(tags); ax.set_yticks(range(4)); ax.set_yticklabels([s.replace('\n', ' ') for s in MODELS])
    for i in range(4):
        for j in range(5):
            ax.text(j, i, f'{m[i, j]:.2f}', ha='center', va='center', fontsize=9, color='white' if m[i, j] > 0.85 else 'black')
    ax.set_title('Language ID F1 per tag (A test)'); fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, 'res_per_tag.png')


def res_compute():
    # parameters and A-test language-ID macro-F1; training minutes on a Tesla T4
    names = ['Model 1 (no char)', 'Model 1 (+ char)', 'Model 2 XLM-R', 'Model 3 multitask']
    params = [0.53, 0.57, 277.5, 278.6]; f1 = [0.807, 0.879, 0.924, 0.927]; mins = [1.2, 1.0, 3.2, 13.8]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for n, p, f, t, c in zip(names, params, f1, mins, COL):
        ax.scatter(p, f, s=60 + t * 25, color=c, edgecolor='k', zorder=3)
        ax.annotate(f'{n}\n{t:g} min training', (p, f), textcoords='offset points', xytext=(8, -18 if 'no char' in n else 6), fontsize=8)
    ax.set_xscale('log'); ax.set_xlabel('parameters (millions, log scale)'); ax.set_ylabel('A-test language-ID macro-F1')
    ax.set_title('Accuracy vs size (bubble size = training time)'); ax.grid(alpha=0.3); ax.set_xlim(0.3, 2000); ax.set_ylim(0.78, 0.95)
    save(fig, 'res_compute.png')


# ====================================================================== output "screenshots" (real outputs of the executed notebooks)
def screenshot(name, title, lines, width=13, fs=10):
    h = 0.55 + 0.3 * len(lines)
    fig = plt.figure(figsize=(width, h)); fig.patch.set_facecolor('#263238')
    fig.text(0.012, 1 - 0.18 / h, title, color='#80CBC4', fontsize=fs + 1, fontweight='bold', va='top')
    for i, (line, col) in enumerate(lines):
        fig.text(0.012, 1 - (0.5 + 0.3 * i) / h, ar(line), color=col, fontsize=fs, va='top')
    fig.savefig(FIG / name, dpi=170, facecolor=fig.get_facecolor()); plt.close(fig)
    print('saved', name)


W, G, Y, R, B, P = '#ECEFF1', '#A5D6A7', '#FFE082', '#EF9A9A', '#90CAF9', '#CE93D8'


def shots():
    screenshot('shot_pipeline.png', 'Notebook 06 (D1): the normalization pipeline on real input (frozen normalizer + XLM-R run 5 tags)', [
        ('IN : el movie كانت gamda gedan 😍', W), ('OUT: الي movie كانت جامده جدا 😍', G),
        ('IN : انا بحب الأغنية دي جداااا bgd 7elwa', W), ('OUT: انا بحب الاغنيه دي جدا بجد حلوه', G),
        ('IN : mesh fahem leh el video da 3amel kda', W), ('OUT: مش فاهم له الي فيديو دا عمل كده', G),
        ('Error visible: the standalone article  el → الي  (expected ال)', R)])
    screenshot('shot_tokenizer.png', 'Notebook 03 (cell 3a): how the XLM-R tokenizer splits our words', [
        ('Arabic script   كانت  →  ▁كانت                     (1 piece)', B),
        ('Arabic script   جامدة  →  ▁جام | دة                 (2 pieces)', B),
        ('Arabic script   مبروووك  →  ▁ | مبر | وو | وك        (4 pieces)', B),
        ('Franco          3ayez  →  ▁3 | aye | z              (3 pieces)', Y),
        ('Franco          delwa2ty  →  ▁del | wa | 2 | ty     (4 pieces)', Y),
        ('Franco          el7amdolelah  →  ▁el | 7 | am | do | le | lah   (6 pieces)', Y),
        ('English         movie  →  ▁movie                    (1 piece)', G),
        ('Mean pieces per word on A train:  arabizi 2.07  ·  arabic 1.80  ·  english 1.21', W)])
    screenshot('shot_lid_examples.png', 'Notebook 09: Model 3 language tags on D_synth  (* = wrong, gold in brackets)', [
        ('Mo/ne Salah/ne is/english the/english king/english 👑/other ,/other rabena/arabizi ykhalih/arabizi', G),
        ('المذيع/arabic ده/arabic annoying/english جدا/arabic ,/other بيقاطع/arabic الضيف/arabic كل/arabic شوية/arabic', G),
        ('Instagram/ne ba2a/arabizi kolo/arabizi ads/english ,/other mafish/arabizi ay/arabizi content/english 3edel/arabizi', G),
        ('el/arabizi hotel/ne*(english) kan/arabizi dirty/english w/arabizi el/arabizi food/english . never/english again/english', R)], 14, 9.5)
    screenshot('shot_sentiment_examples.png', 'Notebook 09: XLM-R sentiment on D_synth (95 of 108 correct)', [
        ('OK     negative   الماتش النهارده كان boring جدا و Ahly ماعملش حاجة', G),
        ('OK     negative   kont mestaneyo yekon a7san men keda, honestly disappointed', G),
        ('OK     neutral    Uber wala Careem a7san fel Cairo?', G),
        ('WRONG  gold negative, predicted neutral   howa leh kol 7aga fel balad di ghalya keda?', R),
        ('WRONG  gold neutral, predicted positive   3amla eh ya Nour? long time!', R)], 14, 9.5)
    screenshot('shot_training_log.png', 'Notebook 07: Model 3 multitask training log (run 8, lr 3e-5)', [
        ('epoch 1: train loss lid 0.5437 sent 0.9596 | dev F1 lid 0.8767 sent 0.7636 mean 0.8202', W),
        ('epoch 2: train loss lid 0.1093 sent 0.6973 | dev F1 lid 0.9135 sent 0.8159 mean 0.8647', W),
        ('epoch 4: train loss lid 0.0257 sent 0.4495 | dev F1 lid 0.9125 sent 0.8179 mean 0.8652', W),
        ('epoch 5: train loss lid 0.0129 sent 0.3419 | dev F1 lid 0.9191 sent 0.8423 mean 0.8807   <- best', G),
        ('epoch 7: train loss lid 0.0031 sent 0.2082 | dev F1 lid 0.9186 sent 0.8349 mean 0.8767', W),
        ('early stop  ->  winner run8_multitask_lr3e-05 | test LID macro-F1 0.9265 | test sentiment macro-F1 0.8371', P)])


if __name__ == '__main__':
    for f in [arch_system, arch_attention, arch_model1, arch_normalizer, arch_models23,
              res_lid, res_sentiment, res_normalizer, res_char_ablation, res_per_tag, res_compute, shots]:
        f()
