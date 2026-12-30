import sys
import pandas as pd
pd.set_option('display.width', 200)
path = sys.argv[1] if len(sys.argv) > 1 else 'pr_nst/benchmark/file_scores.csv'
s = pd.read_csv(path, keep_default_na=False)
s['target_err'] = pd.to_numeric(s.target_err, errors='coerce')
st = s[(s.stress == 'stressed') & s.target_err.notna() & (s.n_gold >= 5)].copy()
st['gold_q'] = st.target_gold.str.replace('ː', '').str[:1]
st['hyp_q'] = st.target_hyp.str.replace('ː', '').str[:1]
print('=== NST human speech, stressed targets in words with >= 5 phones')
print(st.groupby(['recognizer', 'condition']).apply(lambda g: pd.Series({
    'n': len(g), 'exact': (g.target_hyp == g.target_gold).mean(),
    'quality': (g.hyp_q == g.gold_q).mean()})).round(3).to_string())
st['hyp'] = st.target_hyp.replace('', '<del>')
for rec, g in st[st.condition == 'nst_sent'].groupby('recognizer'):
    tab = pd.crosstab(g.target_gold, g.hyp)
    pct = (tab.div(tab.sum(axis=1), axis=0) * 100).round(1)
    cols = [c for c in ['i', 'iː', 'e', 'eː', 'ɛ', 'æ', 'ɪ', '<del>'] if c in pct.columns]
    rows = [r for r in ['i', 'iː', 'e', 'æ'] if r in pct.index]
    print(f'\n=== {rec} (NST sentences): what was heard for each dictionary vowel (row %)')
    print(pct.loc[rows, cols].to_string())
