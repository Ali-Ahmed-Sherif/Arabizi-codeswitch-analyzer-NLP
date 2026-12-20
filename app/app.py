"""Gradio app for the Code-Switching Analyzer (bonus 5.1). Connected to the real trained models through src.pipeline.Analyzer.

Run on Colab with collab_notebooks/08_demo_app_colab.ipynb, or locally:
    python -m app.app --root <folder with data/processed and runs>
"""
import argparse
import html

import gradio as gr

from src.pipeline import Analyzer, MODEL_NAMES

TAG_COLORS = {'arabic': '#2e7d32', 'arabizi': '#ef6c00', 'english': '#1565c0', 'ne': '#6a1b9a', 'other': '#757575'}
SENT_EMOJI = {'positive': '🙂 positive', 'neutral': '😐 neutral', 'negative': '🙁 negative'}
EXAMPLES = ['el movie كانت gamda gedan 😍',
            'mesh fahem leh el video da 3amel kda, bgd zay el zeft',
            'انا بحب الأغنية دي جداااا bgd 7elwa',
            'the acting was so bad و القصة مملة جدا',
            'اعملوا لايك و شير للفيديو بليز ❤️']


def tokens_html(rows):
    spans = []
    for r in rows:
        c = TAG_COLORS.get(r['tag'], '#757575')
        spans.append(f'<span title="{html.escape(r["how"])}" style="display:inline-block;margin:3px;padding:4px 8px;border-radius:6px;'
                     f'background:{c}1A;border:1px solid {c};direction:auto"><b>{html.escape(r["word"])}</b>'
                     f'<br><small style="color:{c}">{r["tag"]}</small>'
                     + (f'<br><small>→ {html.escape(r["normalized"])}</small>' if r['normalized'] != r['word'] else '') + '</span>')
    legend = ' '.join(f'<span style="color:{c}">■ {t}</span>' for t, c in TAG_COLORS.items())
    return f'<div style="line-height:1.4">{"".join(spans)}</div><div style="margin-top:6px;font-size:12px">{legend}</div>'


def build_app(analyzer: Analyzer):
    choices = [(MODEL_NAMES[k], k) for k in analyzer.available]

    def check(text):
        if not text or not text.strip():
            raise gr.Error('Please type or paste a sentence first.')
        if len(text) > 1000:
            raise gr.Error('Please keep the text under 1000 characters.')

    def run_one(text, key):
        check(text)
        r = analyzer.analyze(text, key)
        table = [[t['word'], t['tag'], t['normalized'], t['how']] for t in r['tokens']]
        return tokens_html(r['tokens']), r['normalized_text'], SENT_EMOJI[r['sentiment']], r['probabilities'], table

    def run_all(text):
        check(text)
        rows, blocks = [], []
        for k in analyzer.available:
            r = analyzer.analyze(text, k)
            rows.append([r['model'], ' '.join(t['tag'] for t in r['tokens']), r['normalized_text'], SENT_EMOJI[r['sentiment']],
                         round(max(r['probabilities'].values()), 3)])
            blocks.append(f'<h4 style="margin:8px 0 2px">{r["model"]}</h4>' + tokens_html(r['tokens']))
        return ''.join(blocks), rows

    with gr.Blocks(title='Code-Switching Analyzer') as demo:
        gr.Markdown('## Cross-Lingual Code-Switching Analyzer: Egyptian Arabic / Franco / English\n'
                    'For every sentence the system gives (1) a **language tag per word**, (2) the **normalized text** '
                    '(Franco → Arabic script, Arabic spelling unified, English and names unchanged) and (3) the **sentiment**. '
                    'Hover over a word to see how it was normalized.')
        if analyzer.missing:
            gr.Markdown('⚠️ Not loaded: ' + '; '.join(f'{MODEL_NAMES[k]} ({v[:80]})' for k, v in analyzer.missing.items()))
        with gr.Tab('Analyze'):
            with gr.Row():
                text = gr.Textbox(label='Text (Arabic, Franco, English or a mix)', lines=2, scale=4)
                model = gr.Dropdown(choices=choices, value=choices[-1][1] if choices else None, label='Model', scale=2)
            btn = gr.Button('Analyze', variant='primary')
            tags_out = gr.HTML(label='Language tags')
            norm_out = gr.Textbox(label='Normalized text')
            with gr.Row():
                sent_out = gr.Textbox(label='Sentiment')
                prob_out = gr.Label(label='Sentiment probabilities')
            table_out = gr.Dataframe(headers=['word', 'tag', 'normalized', 'how'], label='Details per word', wrap=True)
            gr.Examples(EXAMPLES, inputs=text)
            btn.click(run_one, [text, model], [tags_out, norm_out, sent_out, prob_out, table_out])
            text.submit(run_one, [text, model], [tags_out, norm_out, sent_out, prob_out, table_out])
        with gr.Tab('Compare all models'):
            text2 = gr.Textbox(label='Text', lines=2)
            btn2 = gr.Button('Compare', variant='primary')
            cmp_html = gr.HTML()
            cmp_table = gr.Dataframe(headers=['model', 'tags', 'normalized text', 'sentiment', 'confidence'], wrap=True)
            gr.Examples(EXAMPLES, inputs=text2)
            btn2.click(run_all, [text2], [cmp_html, cmp_table])
        gr.Markdown('Models: Model 1 = Transformer built from scratch (runs 2 and 4); Model 2 = XLM-R fine-tuned separately for each task '
                    '(runs 5 and 7); Model 3 = one XLM-R encoder with two heads (run 9). All use the same frozen Franco normalizer.')
    return demo


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--share', action='store_true')
    args = ap.parse_args()
    build_app(Analyzer(args.root)).launch(share=args.share)
