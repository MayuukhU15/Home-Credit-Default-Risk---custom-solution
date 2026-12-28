"""Blend final/pipeline.py members into a submission, with an honest (cross-fitted) estimate of the blend gain.

1. Members (model_seed) are collected from output/final and output/kaggle/*/final; each needs all 5 folds.
2. Seeds are averaged inside a family (lgb, xgb, cat) in logit space.
3. Family weights: non-negative, sum to 1, on a 0.05 simplex grid, maximising OOF AUC of the logit blend.
   Honest estimate: for each outer fold the weights are chosen on the other 4 folds only and scored on that fold.
   Final weights: chosen on all OOF (reported separately; the honest number is the one to trust).
4. Test prediction = sigmoid(weighted logit blend of the families' test predictions, each the mean of 5 fold models).
Usage: python final/blend.py [--out submission.csv]
"""
import os, sys, glob, json, itertools, hashlib
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline as P

Y, FOLDS = P.Y, [iv for _, iv in P.FOLDS]
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def members():
    found = {}
    for d in [P.OUT] + glob.glob(os.path.join(ROOT, 'output', 'kaggle', '*', 'final')):
        for f in glob.glob(os.path.join(d, '*_0.npz')):
            name = os.path.basename(f)[:-6]
            if name not in found and all(os.path.exists(os.path.join(d, f'{name}_{k}.npz')) for k in range(5)):
                found[name] = d
    out = {}
    for name, d in sorted(found.items()):
        oof = np.zeros(P.N); test = 0
        for k in range(5):
            z = np.load(os.path.join(d, f'{name}_{k}.npz')); assert np.array_equal(z['idx'], FOLDS[k])
            oof[z['idx']] = z['oof']; test = test + z['test'] / 5
        out[name] = (oof, test, d)
    return out


def fold_aucs(p):
    return [roc_auc_score(Y[f], p[f]) for f in FOLDS]


def best_weights(L, rows):
    m = L.shape[1]; best, bw = -1, None
    for c in itertools.product(range(21), repeat=m - 1):
        if sum(c) > 20: continue
        w = np.array(list(c) + [20 - sum(c)]) / 20; a = roc_auc_score(Y[rows], L[rows] @ w)
        if a > best: best, bw = a, w
    return bw


def main():
    out_csv = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(P.OUT, 'submission.csv')
    M = members(); assert M, 'no complete members found'
    fam = {}
    for name, (oof, test, d) in M.items():
        fam.setdefault(name.split('_')[0], []).append((name, oof, test))
    rep = {'members': {n: {'oof_auc': roc_auc_score(Y, o), 'fold_auc': fold_aucs(o), 'dir': os.path.relpath(d, ROOT)}
                       for n, (o, t, d) in M.items()}, 'families': {}}
    names = sorted(fam); Lo, Lt = [], []
    for f in names:
        lo = np.mean([logit(o) for _, o, _ in fam[f]], axis=0); lt = np.mean([logit(t) for _, _, t in fam[f]], axis=0)
        Lo.append(lo); Lt.append(lt)
        rep['families'][f] = {'seeds': [n for n, _, _ in fam[f]], 'oof_auc': roc_auc_score(Y, lo), 'fold_auc': fold_aucs(lo)}
    Lo, Lt = np.column_stack(Lo), np.column_stack(Lt)
    honest = np.zeros(P.N); wf = []
    for k, f in enumerate(FOLDS):
        rows = np.concatenate([FOLDS[j] for j in range(5) if j != k])
        w = best_weights(Lo, rows) if len(names) > 1 else np.ones(1); wf.append(w.tolist()); honest[f] = Lo[f] @ w
    w_all = best_weights(Lo, np.arange(P.N)) if len(names) > 1 else np.ones(1)
    best_single = max(rep['families'].values(), key=lambda r: r['oof_auc'])['oof_auc']
    rep['blend'] = {'families': names, 'weights_all_oof': w_all.tolist(), 'weights_per_fold': wf,
                    'honest_crossfit_oof_auc': roc_auc_score(Y, honest), 'honest_fold_auc': fold_aucs(honest),
                    'in_sample_oof_auc': roc_auc_score(Y, Lo @ w_all), 'best_single_family_oof_auc': best_single}
    pt = 1 / (1 + np.exp(-(Lt @ w_all)))
    sub = pd.read_csv(os.path.join(P.DATA, 'sample_submission.csv'))
    assert np.array_equal(sub.SK_ID_CURR.to_numpy(), P.TEST.SK_ID_CURR.to_numpy())
    assert len(pt) == len(sub) and np.isfinite(pt).all() and ((pt >= 0) & (pt <= 1)).all()
    sub['TARGET'] = pt; sub.to_csv(out_csv, index=False, float_format='%.10f')
    rep['csv'] = {'path': os.path.relpath(out_csv, ROOT), 'sha256': hashlib.sha256(open(out_csv, 'rb').read()).hexdigest()}
    json.dump(rep, open(out_csv.replace('.csv', '_report.json'), 'w'), indent=1)
    for n, r in rep['families'].items():
        print(f'family {n:4s} seeds={len(r["seeds"])} OOF {r["oof_auc"]:.6f}')
    b = rep['blend']; print(f'blend weights {dict(zip(names, np.round(w_all, 2)))}')
    print(f'HONEST cross-fit blend OOF {b["honest_crossfit_oof_auc"]:.6f} (best single family {best_single:.6f}); '
          f'in-sample {b["in_sample_oof_auc"]:.6f}'); print('csv', rep['csv'])


if __name__ == '__main__':
    main()
