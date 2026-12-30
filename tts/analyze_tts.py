"""Compare recognisers on TTS output against their own NST human-speech baseline.
Run from /work/ATDL_2/PP after pr_score has written pr_nst/<bench> and pr_full/<bench>.
Usage: python analyze_tts.py [pr_full/<bench>] [pr_nst/<bench>/file_scores.csv]"""
import sys
import pandas as pd
pd.set_option('display.width', 220)
bench = sys.argv[1] if len(sys.argv) > 1 else 'pr_full/benchmark_compare3'
nst_path = sys.argv[2] if len(sys.argv) > 2 else 'pr_nst/benchmark/file_scores.csv'


def prep(path, extra=None):
    s = pd.read_csv(path, keep_default_na=False)
    s['target_err'] = pd.to_numeric(s.target_err, errors='coerce')
    s = s[(s.stress == 'stressed') & s.target_err.notna()].copy()
    if extra is not None:
        s = s[extra(s)]
    s['gq'] = s.target_gold.str.replace('ː', '').str[:1]
    s['hq'] = s.target_hyp.str.replace('ː', '').str[:1]
    s['long_g'] = s.target_gold.str.contains('ː')
    s['long_h'] = s.target_hyp.str.contains('ː')
    return s


def metrics(g):
    i, e, l = g[g.gq == 'i'], g[g.gq == 'e'], g[g.long_g & g.gq.isin(['i', 'e', 'ɛ'])]
    return pd.Series({'n': len(g), 'quality': (g.gq == g.hq).mean(),
                      'i->e %': 100 * (i.hq == 'e').mean() if len(i) else float('nan'),
                      'e->i %': 100 * (e.hq == 'i').mean() if len(e) else float('nan'),
                      'long heard long %': 100 * l.long_h.mean() if len(l) else float('nan')})


nst = prep(nst_path, lambda s: (s.condition == 'nst_sent') & (s.n_gold >= 5))
tts = prep(f'{bench}/file_scores.csv')
base = nst.groupby('recognizer').apply(metrics).round(3)
print('=== baseline: NST human read speech (stressed targets, words >= 5 phones)')
print(base.to_string())
t = tts.groupby(['recognizer', 'tts_model']).apply(metrics).round(3)
print('\n=== TTS (stressed targets)')
print(t.to_string())
print('\n=== TTS minus NST baseline (excess that is more likely caused by the TTS model)')
ex = t.copy()
for rec in ex.index.get_level_values(0).unique():
    if rec in base.index:
        for c in ['quality', 'i->e %', 'e->i %']:
            ex.loc[rec, c] = (t.loc[rec, c] - base.loc[rec, c]).values
print(ex[['quality', 'i->e %', 'e->i %']].round(3).to_string())
