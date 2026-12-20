"""Build reports/report.pdf from docs/report.md: headings, paragraphs, lists and tables are converted to ReportLab,
mermaid code blocks are replaced by the drawn architecture figures, and the evaluation charts, loss curves and
app screenshots are inserted in their sections. Arabic is shaped and ordered for display.

    python reports/make_figures.py   (once, draws the figures)
    python reports/build_report.py
"""
import re
from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'reports' / 'figures'
FONTS = Path('C:/Windows/Fonts')
pdfmetrics.registerFont(TTFont('Arial', str(FONTS / 'arial.ttf')))
pdfmetrics.registerFont(TTFont('Arial-Bold', str(FONTS / 'arialbd.ttf')))
pdfmetrics.registerFont(TTFont('Arial-Italic', str(FONTS / 'ariali.ttf')))
pdfmetrics.registerFont(TTFont('Arial-BoldItalic', str(FONTS / 'arialbi.ttf')))
pdfmetrics.registerFontFamily('Arial', normal='Arial', bold='Arial-Bold', italic='Arial-Italic', boldItalic='Arial-BoldItalic')

ss = getSampleStyleSheet()
BODY = ParagraphStyle('body', parent=ss['Normal'], fontName='Arial', fontSize=9.6, leading=13.2, spaceAfter=5)
SMALL = ParagraphStyle('small', parent=BODY, fontSize=8, leading=10.2, spaceAfter=0)
CAP = ParagraphStyle('cap', parent=BODY, fontSize=8.2, leading=10.5, textColor=colors.HexColor('#546E7A'), alignment=TA_CENTER, spaceAfter=10)
H = {1: ParagraphStyle('h1', parent=BODY, fontName='Arial-Bold', fontSize=20, leading=24, spaceAfter=8, textColor=colors.HexColor('#1A237E')),
     2: ParagraphStyle('h2', parent=BODY, fontName='Arial-Bold', fontSize=14.5, leading=18, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor('#283593')),
     3: ParagraphStyle('h3', parent=BODY, fontName='Arial-Bold', fontSize=11.5, leading=14, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor('#3949AB'))}
QUOTE = ParagraphStyle('quote', parent=BODY, leftIndent=14, textColor=colors.HexColor('#37474F'), backColor=colors.HexColor('#F5F5F5'), borderPadding=5)
W = A4[0] - 3.6 * cm

AR_RUN = re.compile(r'[\u0600-\u06FF](?:[\u0600-\u06FF\s]*[\u0600-\u06FF])?')


def ar(s):
    s = s.replace('\u2581', '_')
    return AR_RUN.sub(lambda m: get_display(arabic_reshaper.reshape(m.group())), s)


def inline(t):
    """markdown inline -> ReportLab markup (escape first, then bold/italic/code/links)."""
    t = t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    t = re.sub(r'`([^`]+)`', r'<font color="#AD1457">\1</font>', t)
    t = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', t)
    t = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<i>\1</i>', t)
    t = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'\1', t)
    return ar(t)


def figure(name, caption, width=W):
    p = FIG / name
    if not p.exists():
        return [Paragraph(f'[missing figure {name}]', CAP)]
    iw, ih = ImageReader(str(p)).getSize()
    h = width * ih / iw
    if h > 21 * cm:                      # very tall screenshots: limit height, keep aspect ratio
        h = 21 * cm; width = h * iw / ih
    return [KeepTogether([Image(str(p), width=width, height=h), Paragraph(inline(caption), CAP)])]


def table(rows):
    data = [[Paragraph(inline(c.strip()), SMALL) for c in r] for r in rows]
    n = len(rows[0])
    t = Table(data, colWidths=[W / n] * n, repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#E8EAF6')), ('GRID', (0, 0), (-1, -1), 0.4, colors.HexColor('#B0BEC5')),
                           ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#FAFAFA')]),
                           ('LEFTPADDING', (0, 0), (-1, -1), 4), ('RIGHTPADDING', (0, 0), (-1, -1), 4)]))
    return [t, Spacer(1, 8)]


# figures inserted right after a heading that contains the key text
AFTER_HEADING = {
    '1. Introduction': [('arch_system.png', 'Figure 1: System overview: language ID, normalization and sentiment for one input post.')],
    '2. Dataset description': [('A_haifa_tag_distribution.png', 'Figure 2: Haifa (A) tag distribution, overall and by source.'),
                               ('A_haifa_code_switching.png', 'Figure 3: Code-switching in A: switch types, switches per sentence, position of switches.'),
                               ('C_eesa_label_distribution.png', 'Figure 4: EESA (C) label distribution per split.', W * 0.6)],
    '4.2 Model 2': [('shot_tokenizer.png', 'Figure 9: How the XLM-R tokenizer splits Arabic-script, Franco and English words (notebook 03).'),
                    ('M2_xlmr_pieces_per_tag.png', 'Figure 10: Mean XLM-R pieces per word, by tag (A train).', W * 0.6)],
    '5. Model training': [('M1_loss_curves.png', 'Figure 12: Model 1 loss curves (language ID runs 1-2, sentiment run 3, normalizer run N), two learning rates each.'),
                          ('M2_run5_curves_lr5e-05.png', 'Figure 13: Model 2 (XLM-R) language ID, winning run: loss and dev macro-F1.'),
                          ('M3_loss_curves.png', 'Figure 14: Model 3 multitask: train and dev loss for both tasks (runs 8 and 9).'),
                          ('M1_normalizer_continued.png', 'Figure 15: Normalizer: notebook-05 training and the continued training of notebook 06.'),
                          ('shot_training_log.png', 'Figure 16: Training log of the winning Model 3 run (notebook 07).')],
    '6.1 Language identification': [('res_lid.png', 'Figure 17: Language-ID macro-F1 on A test and D_synth.', W * 0.8),
                                    ('res_per_tag.png', 'Figure 18: Per-tag F1 on A test.', W * 0.75)],
    '6.2 Sentiment': [('res_sentiment.png', 'Figure 19: Sentiment macro-F1, normalization off vs on, on C test and D_synth.')],
    '6.3 Normalizer': [('res_normalizer.png', 'Figure 20: Normalizer word accuracy: beam top-1, beam + word list, top 5.', W * 0.85),
                       ('B_normalizer_alignment.png', 'Figure 21: Word aligner used to build the normalizer pairs: kept vs discarded matches.')],
    '6.4 Final evaluation': [('D_synth_lid_by_switch.png', 'Figure 22: Language-ID accuracy by switch point on D_synth.', W * 0.85)],
    '6.5 Examples': [('shot_pipeline.png', 'Figure 23: Normalization pipeline on real input (notebook 06).'),
                     ('shot_lid_examples.png', 'Figure 24: Model 3 language tags on D_synth (* = wrong).'),
                     ('shot_sentiment_examples.png', 'Figure 25: XLM-R sentiment, correct and incorrect examples (notebook 09).')],
    '7. Model comparison': [('res_char_ablation.png', 'Figure 26: Char-feature ablation: accuracy on unknown vs known words.', W * 0.75),
                            ('res_compute.png', 'Figure 27: Accuracy vs size and training time.', W * 0.75)],
    'Bonus sections': [('app_analyze_model3.png', 'Figure 28: Interactive app, "Analyze" tab, Model 3, on the real trained models.', W * 0.92),
                       ('app_compare.png', 'Figure 29: Interactive app, "Compare all models" tab.', W * 0.92)],
}
MERMAID = [('arch_model1.png', 'Figure 6: Model 1: from-scratch Transformer encoder for language ID and sentiment, and one encoder layer.'),
           ('arch_normalizer.png', 'Figure 7: Model 1 normalizer: character-level encoder–decoder with beam search and word list.'),
           ('arch_models23.png', 'Figure 8: Model 2 (two separate fine-tunes) vs Model 3 (one shared encoder, two heads).'),
           ('arch_system.png', 'Figure 11: The normalization pipeline used by every "normalization on" run.')]
AFTER_TABLE_IN = {'4.1 Model 1': [('arch_attention.png', 'Figure 5: Scaled dot-product attention and multi-head attention, as implemented by hand.')]}


def build():
    md = (ROOT / 'docs' / 'report.md').read_text(encoding='utf-8').splitlines()
    story = []
    # title page
    story += [Spacer(1, 4 * cm), Paragraph('Cross-Lingual Code-Switching Analyzer', H[1]),
              Paragraph('Egyptian Arabic · Franco (Arabizi) · English', H[2]), Spacer(1, 0.6 * cm),
              Paragraph('Word-level language identification, Franco → Arabic normalization and sentiment analysis, '
                        'comparing a Transformer built from scratch, fine-tuned XLM-R and a multitask XLM-R.', BODY),
              Spacer(1, 0.4 * cm), Paragraph('NLP course final project, Option 1', BODY), Spacer(1, 1 * cm)]
    story += figure('arch_system.png', 'System overview')
    story += [PageBreak()]
    i, mermaid_i, section, after_table_done = 0, 0, '', set()
    para, lst = [], []

    def flush_para():
        nonlocal para
        if para:
            story.append(Paragraph(inline(' '.join(para)), BODY)); para = []

    def flush_list():
        nonlocal lst
        if lst:
            story.append(ListFlowable([ListItem(Paragraph(inline(x), BODY), leftIndent=12) for x in lst], bulletType='bullet', start='•', leftIndent=12))
            lst = []

    while i < len(md):
        line = md[i]
        if i == 0 and line.startswith('# '):          # title already on the title page
            i += 1; continue
        if line.startswith('```'):
            flush_para(); flush_list()
            lang = line[3:].strip(); j = i + 1
            while j < len(md) and not md[j].startswith('```'):
                j += 1
            if lang == 'mermaid' and mermaid_i < len(MERMAID):
                story += figure(*MERMAID[mermaid_i]); mermaid_i += 1
            i = j + 1; continue
        m = re.match(r'^(#{1,3})\s+(.*)', line)
        if m:
            flush_para(); flush_list()
            level, text = len(m.group(1)), m.group(2)
            if level == 2 and story and section:
                story.append(PageBreak())
            story.append(Paragraph(inline(text), H[min(level, 3)]))
            section = text
            for key, figs in AFTER_HEADING.items():
                if text.startswith(key):
                    for f in figs:
                        story += figure(*f)
            i += 1; continue
        if line.startswith('|'):
            flush_para(); flush_list()
            rows = []
            while i < len(md) and md[i].startswith('|'):
                cells = md[i].strip().strip('|').split('|')
                if not all(re.fullmatch(r'\s*:?-+:?\s*', c) for c in cells):
                    rows.append(cells)
                i += 1
            story += table(rows)
            for key, figs in AFTER_TABLE_IN.items():
                if section.startswith(key) and key not in after_table_done:
                    after_table_done.add(key)
                    for f in figs:
                        story += figure(*f)
            continue
        if re.match(r'^\s*[-*]\s+', line) or re.match(r'^\s*\d+\.\s+', line):
            flush_para()
            lst.append(re.sub(r'^\s*([-*]|\d+\.)\s+', '', line)); i += 1; continue
        if line.startswith('>'):
            flush_para(); flush_list()
            story.append(Paragraph(inline(line.lstrip('> ')), QUOTE)); i += 1; continue
        if line.strip() in ('', '---'):
            flush_para(); flush_list(); i += 1; continue
        if lst and line.startswith('  '):
            lst[-1] += ' ' + line.strip(); i += 1; continue
        para.append(line.strip()); i += 1
    flush_para(); flush_list()

    def footer(c, d):
        c.saveState(); c.setFont('Arial', 7.5); c.setFillColor(colors.HexColor('#78909C'))
        c.drawString(1.8 * cm, 1.1 * cm, 'Cross-Lingual Code-Switching Analyzer: NLP final project')
        c.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f'page {d.page}'); c.restoreState()

    out = ROOT / 'reports' / 'report.pdf'
    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.8 * cm,
                      title='Cross-Lingual Code-Switching Analyzer', author='NLP final project').build(story, onFirstPage=footer, onLaterPages=footer)
    print('written', out)


if __name__ == '__main__':
    build()
