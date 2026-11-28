"""Build Appendix B (all source code as text) and Appendix C (AI prompt/response log) for the report.

Run from the repository root after the notebook has been executed:
    python Report/Draft1/appendix/build_appendices.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent


def listing(body: str, caption: str, language: str = 'Python') -> str:
    lang = f'language={language}, ' if language else ''
    return (f'\\begin{{lstlisting}}[{lang}caption={{{caption}}}]\n'
            f'{body.rstrip()}\n\\end{{lstlisting}}\n\n')


# Appendix B: every code cell of the notebook, in order, plus the two scraper modules it imports.
nb = json.loads((ROOT / 'Notebooks' / 'used_car_price_prediction.ipynb').read_text())
parts = ['\\section{Source code}\\label{app:code}\n',
         'Complete code of \\texttt{Notebooks/used\\_car\\_price\\_prediction.ipynb}, one listing per code cell, '
         'followed by the scraper modules it imports. Markdown cells and outputs are in the notebook on GitHub.\n\n']
cell_no = 0
for cell in nb['cells']:
    if cell['cell_type'] == 'code' and ''.join(cell['source']).strip():
        cell_no += 1
        parts.append(listing(''.join(cell['source']), f'Notebook code cell {cell_no}'))
for module in ['hatla2ee_scraper.py', 'clean_used_cars_csv.py']:
    parts.append(listing((ROOT / 'Scraper' / module).read_text(), f'\\texttt{{Scraper/{module.replace("_", "\\_")}}}'))
(OUT / 'appendix_b.tex').write_text(''.join(parts))

# Appendix C: the prompt and the full response, verbatim.
prompt = (ROOT / 'AI_Baseline' / 'prompt.md').read_text()
response = (ROOT / 'AI_Baseline' / 'response.md').read_text()
(OUT / 'appendix_c.tex').write_text(
    '\\section{AI interaction log}\\label{app:ai}\n'
    'Tool: Claude Opus 5.5 (\\texttt{claude-opus-5-5}), run on 28 November 2026 in a separate T3 Code session '
    'in an empty folder outside the project, with tool use blocked. The prompt and the response are reproduced in full and unedited. '
    'The 20 sample rows were drawn at random from the clean 2026-10-13 snapshot.\n\n'
    '\\subsection*{Prompt}\n' + listing(prompt, 'Prompt given to Claude Opus 5.5', language='') +
    '\\subsection*{Response}\n' + listing(response, 'Full response from Claude Opus 5.5', language='')
)
print(f'Appendix B: {cell_no} notebook cells + 2 scraper modules; Appendix C written.')
