# =====================================================================
# GCI 2026: Home Credit Default Risk - Machine Learning Pipeline
# =====================================================================
# This script is a structured pipeline to train and evaluate machine learning models 
# (such as LightGBM, CatBoost, and XGBoost) to predict if a client will default on a loan.
# Let's break down the code step by step for beginners!

"""Self-contained, leakage-safe training pipeline.

Inputs: input/train.csv, input/test.csv (official course files only). Nothing else is read.
Outer CV: StratifiedKFold(5, shuffle=True, random_state=42). For outer fold k:
  rows are split into  F = 90% of outer-train (fit), H = 10% of outer-train (early stopping), V = outer-valid, T = test.
  * Label-derived features (nested target encoding, partner labels) use labels of F rows only: F rows get an inner
    cross-fit (never their own label or their inner fold's labels); H, V and T rows get the mapping fitted on all F.
  * Label-free fitted transforms (category frequencies, EXT_SOURCE imputers) are fitted on F rows only.
  * Row-wise features (v1 ratios, finance block) need no fitting.
  * Repeat-applicant relational features are label-free and computed from train+test X (transductive; no labels).
  * Models train on F, early-stop on H, and predict V and T. V labels are never used for anything but scoring.
Usage: python final/pipeline.py <model> <seed> [fold|all]     model in {lgb, xgb, cat, nbr, tabm, lgbs}
  lgbs = lgb + temporal partner labels (nearest earlier/later labelled application of the same person, cross-fitted).
  nbr = lgb + cross-fitted 200-NN TARGET mean (EXT1/2/3 + credit/annuity space), a diversity member.
Env: GCI_DATA (default <repo>/input), GCI_OUT (default <repo>/output/final), GCI_THREADS (default 4).
"""
import os, sys, json, time, hashlib
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get('GCI_DATA', os.path.join(ROOT, 'input'))
OUT = os.environ.get('GCI_OUT', os.path.join(ROOT, 'output', 'final'))
THREADS = int(os.environ.get('GCI_THREADS', 4))
os.makedirs(OUT, exist_ok=True)
DATA_SHA = {'train.csv': 'b8dd5a61771d8eb2821972c1b7d3f2f747cc66471f4d34153036d2d9c458ecf1',
            'test.csv': 'dfb7aeb96e5af3d8616acaaba6b23cec8680845cfd525f7c08de15c6d2d42c65'}


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


for _f, _h in DATA_SHA.items():
    assert sha(os.path.join(DATA, _f)) == _h, f'{_f} is not the official file'
TRAIN = pd.read_csv(os.path.join(DATA, 'train.csv')); TEST = pd.read_csv(os.path.join(DATA, 'test.csv'))
Y = TRAIN.TARGET.to_numpy().astype(int); N, NT = len(TRAIN), len(TEST)
RAW = pd.concat([TRAIN.drop(columns=['TARGET']), TEST], ignore_index=True)   # X only, train rows first
CATS = TRAIN.drop(columns=['TARGET', 'SK_ID_CURR']).select_dtypes('object').columns.tolist()
FOLDS = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(N), Y))


# row-wise features (no fitting, no labels)
def v1_rowwise(d):
    d = d.drop(columns=['SK_ID_CURR']).copy()
    d['EMPLOYED_ANOM'] = (d.DAYS_EMPLOYED == 365243).astype('int8'); d.loc[d.DAYS_EMPLOYED == 365243, 'DAYS_EMPLOYED'] = np.nan
    e = d[['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']]
    for st in ['mean', 'min', 'max', 'std', 'median']:
        d['EXT_' + st] = getattr(e, st)(axis=1)
    d['EXT_PRODUCT'] = e.prod(axis=1, min_count=3); d['EXT_MISSING'] = e.isna().sum(axis=1)
    for n, (p, q) in {'EXT12': ('EXT_SOURCE_1', 'EXT_SOURCE_2'), 'EXT13': ('EXT_SOURCE_1', 'EXT_SOURCE_3'),
                      'EXT23': ('EXT_SOURCE_2', 'EXT_SOURCE_3')}.items():
        d[n] = d[p] * d[q]
    for p, q in [('AMT_CREDIT', 'AMT_INCOME_TOTAL'), ('AMT_ANNUITY', 'AMT_INCOME_TOTAL'), ('AMT_ANNUITY', 'AMT_CREDIT'),
                 ('AMT_CREDIT', 'AMT_GOODS_PRICE'), ('AMT_GOODS_PRICE', 'AMT_INCOME_TOTAL'), ('DAYS_EMPLOYED', 'DAYS_BIRTH'),
                 ('DAYS_REGISTRATION', 'DAYS_BIRTH'), ('DAYS_ID_PUBLISH', 'DAYS_BIRTH'), ('DAYS_LAST_PHONE_CHANGE', 'DAYS_BIRTH'),
                 ('AMT_INCOME_TOTAL', 'CNT_FAM_MEMBERS'), ('AMT_CREDIT', 'CNT_FAM_MEMBERS'), ('CNT_CHILDREN', 'CNT_FAM_MEMBERS')]:
        d[f'{p}_DIV_{q}'] = d[p] / d[q].replace(0, np.nan)
    d['INCOME_PER_ADULT'] = d.AMT_INCOME_TOTAL / (d.CNT_FAM_MEMBERS - d.CNT_CHILDREN).replace(0, np.nan)
    d['CREDIT_MINUS_GOODS'] = d.AMT_CREDIT - d.AMT_GOODS_PRICE
    d['AGE_YEARS'] = -d.DAYS_BIRTH / 365.25; d['EMPLOYED_YEARS'] = -d.DAYS_EMPLOYED / 365.25
    d['CAR_AGE_DIV_AGE'] = d.OWN_CAR_AGE / d.AGE_YEARS
    d['BUREAU_TOTAL'] = d[[c for c in d if c.startswith('AMT_REQ_CREDIT_BUREAU')]].sum(axis=1, min_count=1)
    d['NUM_MISSING'] = d.isna().sum(axis=1)
    for c in CATS:   # integer codes over the joint category vocabulary (label-free)
        d[c] = pd.Categorical(d[c], categories=sorted(d[c].dropna().unique())).codes
    return d


HEURISTIC_MONTHS = [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 72, 84, 96, 120]
PAYMENT_MONTHS = [12, 18, 24, 30, 36, 48, 60, 72, 84, 120]


def finance(d):
    c, a, g, inc = d.AMT_CREDIT, d.AMT_ANNUITY, d.AMT_GOODS_PRICE, d.AMT_INCOME_TOTAL
    o = pd.DataFrame(index=d.index); term = c / a.replace(0, np.nan); nxt = np.ceil(term / 6) * 6
    o['FB_TERM'] = term; o['FB_ROUNDED_TERM'] = nxt; o['FB_TERM_GAP'] = nxt - term
    o['FB_ENDAGE'] = -d.DAYS_BIRTH / 365.25 + term / 12
    with np.errstate(all='ignore'):
        h = pd.DataFrame({m: ((m / term) ** (12 / m) - 1) for m in HEURISTIC_MONTHS}, index=d.index)
    h = h.where((h >= 0) & (h <= .5))
    for st in ['min', 'max', 'mean', 'median']:
        o['FB_RATE_' + st] = getattr(h, st)(axis=1)
    o['FB_RATE_count'] = h.notna().sum(axis=1)
    q = (a / c).to_numpy(dtype='float64')[:, None]; n = np.array(PAYMENT_MONTHS, dtype=float)[None, :]
    lo, hi = np.zeros((len(d), len(PAYMENT_MONTHS))), np.full((len(d), len(PAYMENT_MONTHS)), .04)
    for _ in range(25):   # bisection for the monthly rate of a constant-payment loan
        mid = (lo + hi) / 2; less = mid / (-np.expm1(-n * np.log1p(mid))) < q
        lo, hi = np.where(less, mid, lo), np.where(less, hi, mid)
    ok = np.isfinite(q) & (c.to_numpy()[:, None] > 0) & (q > 1 / n) & (q < .04 / (-np.expm1(-n * np.log1p(.04))))
    r = pd.DataFrame(np.where(ok, 6 * (lo + hi), np.nan), index=d.index)
    for st in ['min', 'max', 'mean', 'median']:
        o['FB_AMORT_' + st] = getattr(r, st)(axis=1)
    o['FB_AMORT_count'] = r.notna().sum(axis=1)
    o['FB_EXCESS_CREDIT'] = (c - g) / c.replace(0, np.nan); o['FB_EXCESS_INCOME'] = (c - g) / inc.replace(0, np.nan)
    o['FB_GOODS_MINUS_CREDIT'] = (g - c) / g.replace(0, np.nan)
    o['FB_PAYMENT_ADULT'] = a / (d.CNT_FAM_MEMBERS - d.CNT_CHILDREN).replace(0, np.nan)
    o['FB_MONTHLY_RESIDUAL'] = inc / 12 - a
    return o


# repeat-applicant linkage (label-free part)
def person_key(d):
    # DAYS_* count back from the application date, so these offsets are fixed across one person's applications.
    return (d.CODE_GENDER.astype(str) + '|' + (d.DAYS_BIRTH - d.DAYS_ID_PUBLISH).astype(str) + '|'
            + (d.DAYS_BIRTH - d.DAYS_REGISTRATION).round().astype(str))


def relational(d, key):
    f = pd.DataFrame({'key': key.to_numpy(), 'age': -d.DAYS_BIRTH.to_numpy(float),
                      'is_tr': (np.arange(len(d)) < N).astype(float)}, index=d.index)
    f['EMP_START'] = (d.DAYS_BIRTH - d.DAYS_EMPLOYED.where(d.DAYS_EMPLOYED != 365243)).to_numpy(float)
    dcols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_INCOME_TOTAL', 'AMT_GOODS_PRICE']
    for c in dcols:
        f[c] = d[c].to_numpy(float)
    s = f.sort_values(['key', 'age']); g = s.groupby('key', sort=False); o = pd.DataFrame(index=s.index)
    o['LK_SIZE'] = f.key.map(f.key.value_counts()).loc[s.index]; o['LK_POS'] = g.cumcount()
    o['LK_N_AFTER'] = o.LK_SIZE - 1 - o.LK_POS; o['LK_N_TRAIN_OTHERS'] = g.is_tr.transform('sum') - s.is_tr
    o['LK_GAP_PREV'] = s.age - g.age.shift(1); o['LK_GAP_NEXT'] = g.age.shift(-1) - s.age
    for c in dcols + ['EMP_START']:
        o[f'LK_D_PREV_{c}'] = s[c] - g[c].shift(1); o[f'LK_D_NEXT_{c}'] = g[c].shift(-1) - s[c]
    for c, nm in [('EXT_SOURCE_1', 'EXT1'), ('EXT_SOURCE_3', 'EXT3')]:
        o[f'LK_SAME_{nm}_ANY'] = g[c].transform(lambda x: x.duplicated(keep=False) & x.notna()).astype(float)
    o = o.loc[d.index]; solo = (o.LK_SIZE <= 1).to_numpy()
    o.loc[solo, [c for c in o.columns if c != 'LK_SIZE']] = np.nan
    return o.astype('float32')


_STATIC = {}
def static():
    """Everything that needs no fitting: computed once on train+test X."""
    if not _STATIC:
        X = v1_rowwise(RAW)
        X = pd.concat([X, finance(RAW).astype('float32')], axis=1)
        key = person_key(RAW)
        X = pd.concat([X, relational(RAW, key)], axis=1)
        _STATIC['X'] = X.replace([np.inf, -np.inf], np.nan).astype('float32'); _STATIC['key'] = key
    return _STATIC['X'], _STATIC['key']


# fitted features (fit on F rows only)
def freq(X, F, rows):
    o = {}
    for c in CATS:
        vc = X[c].iloc[F].value_counts(normalize=True)
        o[c + '_FREQ'] = X[c].iloc[rows].map(vc).fillna(0).to_numpy('float32')
    return pd.DataFrame(o)


def te_map(codes, y, prior, alpha=20.0):
    g = pd.DataFrame({'c': codes, 'y': y}).groupby('c').y.agg(['sum', 'count'])
    return (g['sum'] + alpha * prior) / (g['count'] + alpha)


def target_enc(X, F, query_sets, seed):
    """Nested TE: F rows from a 3-fold cross-fit inside F; every other row set from all F labels."""
    yF = Y[F]; prior = yF.mean(); outF = {}; outQ = [dict() for _ in query_sets]
    for c in CATS:
        cf = X[c].iloc[F].to_numpy(); v = np.zeros(len(F), dtype='float32')
        for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(cf, yF):
            v[b] = pd.Series(cf[b]).map(te_map(cf[a], yF[a], yF[a].mean())).fillna(yF[a].mean()).to_numpy()
        outF[c + '_TE'] = v; m = te_map(cf, yF, prior)
        for qs, o in zip(query_sets, outQ):
            o[c + '_TE'] = X[c].iloc[qs].map(m).fillna(prior).to_numpy('float32')
    return pd.DataFrame(outF), [pd.DataFrame(o) for o in outQ]


def ext_fill(X, F, rows_list, seed=0):
    import lightgbm as lgb
    cols = [c for c in X.columns if 'EXT' not in c and not c.startswith('LK_')]
    outs = [dict() for _ in rows_list]
    for c, nm in [('EXT_SOURCE_1', 'EXT1'), ('EXT_SOURCE_3', 'EXT3')]:
        XF = X.iloc[F]; obs = XF[c].notna().to_numpy()
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=50, colsample_bytree=.8,
                              subsample=.8, subsample_freq=1, random_state=seed, n_jobs=THREADS, verbosity=-1)
        m.fit(XF.loc[XF.index[obs], cols], XF.loc[XF.index[obs], c])
        for rows, o in zip(rows_list, outs):
            v = X[c].iloc[rows].to_numpy(float).copy(); miss = np.isnan(v)
            if miss.any():
                v[miss] = m.predict(X.iloc[rows][cols].iloc[np.where(miss)[0]])
            o[nm + '_FILL'] = v.astype('float32')
    res = []
    for rows, o in zip(rows_list, outs):
        df = pd.DataFrame(o); e = np.column_stack([df.EXT1_FILL, X.EXT_SOURCE_2.iloc[rows].to_numpy(), df.EXT3_FILL])
        df['EXT_MEAN_FILL'] = np.nanmean(e, axis=1).astype('float32'); df['EXT_PROD_FILL'] = np.prod(e, axis=1).astype('float32')
        res.append(df)
    return res


def sib(key, q_rows, ref_rows, y_ref, prior):
    g = pd.DataFrame({'k': key.iloc[ref_rows].to_numpy(), 'y': y_ref}).groupby('k').y.agg(['sum', 'count'])
    kq = key.iloc[q_rows]; s = kq.map(g['sum']).fillna(0).to_numpy(float); c = kq.map(g['count']).fillna(0).to_numpy(float)
    return pd.DataFrame({'SIB_N': c, 'SIB_MEAN': (s + prior) / (c + 1.0), 'SIB_ANY': (s > 0).astype(float)}).astype('float32')


AGE_APP = (-RAW.DAYS_BIRTH).to_numpy(float)   # age (days) at application: orders one person's applications


def sib_temporal(key, q_rows, ref_rows, y_ref):
    """Labels of the nearest EARLIER and LATER labelled application of the same person (reference rows only),
    with the gaps in days, plus the mean label of same-day duplicates. NaN when absent."""
    ref = pd.DataFrame({'k': key.iloc[ref_rows].to_numpy(), 'age': AGE_APP[ref_rows], 'y': y_ref.astype(float)})
    q = pd.DataFrame({'k': key.iloc[q_rows].to_numpy(), 'age': AGE_APP[q_rows], 'qi': np.arange(len(q_rows))})
    m = q.merge(ref, on='k', suffixes=('', '_r')); m['gap'] = m.age - m.age_r     # >0: partner applied earlier
    out = pd.DataFrame(np.nan, index=np.arange(len(q_rows)), columns=['SIB_PREV_Y', 'SIB_PREV_GAP', 'SIB_NEXT_Y',
                                                                      'SIB_NEXT_GAP', 'SIB_SAMEDAY_Y'])
    e = m[m.gap > 0].sort_values('gap').drop_duplicates('qi'); out.loc[e.qi, 'SIB_PREV_Y'] = e.y.to_numpy(); out.loc[e.qi, 'SIB_PREV_GAP'] = e.gap.to_numpy()
    l = m[m.gap < 0].sort_values('gap', ascending=False).drop_duplicates('qi')
    out.loc[l.qi, 'SIB_NEXT_Y'] = l.y.to_numpy(); out.loc[l.qi, 'SIB_NEXT_GAP'] = -l.gap.to_numpy()
    sd = m[m.gap == 0].groupby('qi').y.mean(); out.loc[sd.index, 'SIB_SAMEDAY_Y'] = sd.to_numpy()
    return out.astype('float32')


def partner_labels_temporal(key, F, query_sets, seed):
    yF = Y[F]; outF = None
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(F)), yF):
        part = sib_temporal(key, F[b], F[a], yF[a])
        if outF is None:
            outF = pd.DataFrame(np.nan, index=np.arange(len(F)), columns=part.columns, dtype='float32')
        outF.iloc[b] = part.to_numpy()
    return outF, [sib_temporal(key, qs, F, yF) for qs in query_sets]


def partner_labels(key, F, query_sets, seed):
    yF = Y[F]; prior = yF.mean(); outF = pd.DataFrame(np.zeros((len(F), 3), 'float32'), columns=['SIB_N', 'SIB_MEAN', 'SIB_ANY'])
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(F)), yF):
        outF.iloc[b] = sib(key, F[b], F[a], yF[a], yF[a].mean()).to_numpy()
    return outF, [sib(key, qs, F, yF, prior) for qs in query_sets]


def knn_target(X, F, query_sets, seed, kn=200):
    """Mean TARGET of the kn nearest F rows in (EXT1, EXT2, EXT3, credit/annuity) space, scaled on F only.
    F rows: 5-fold cross-fit inside F (never their own label). Other rows: neighbours among all F rows."""
    from sklearn.neighbors import NearestNeighbors
    cols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
    def space(rows):
        d = X.iloc[rows]; return np.column_stack([d[cols].to_numpy(float), (d.AMT_CREDIT / d.AMT_ANNUITY).to_numpy(float)])
    SF = space(F); med = np.nanmedian(SF, 0); SF = np.where(np.isnan(SF), med, SF); mu, sd = SF.mean(0), SF.std(0) + 1e-9
    z = lambda S: (np.where(np.isnan(S), med, S) - mu) / sd
    ZF = (SF - mu) / sd; yF = Y[F]
    def means(pool_idx, Q):
        nn = NearestNeighbors(n_neighbors=kn, n_jobs=THREADS).fit(ZF[pool_idx]); _, ix = nn.kneighbors(Q)
        return yF[pool_idx][ix].mean(1)
    outF = np.zeros(len(F))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(ZF, yF):
        outF[b] = means(a, ZF[b])
    allF = np.arange(len(F))
    return [pd.DataFrame({'KNN_TE_200': outF.astype('float32')})] + \
           [pd.DataFrame({'KNN_TE_200': means(allF, z(space(q))).astype('float32')}) for q in query_sets]


def fold_data(k, seed, knn=False, sib2=False):
    X, key = static(); it, iv = FOLDS[k]
    F, H = train_test_split(it, test_size=.1, stratify=Y[it], random_state=seed)
    T = N + np.arange(NT); sets = [F, H, iv, T]
    blocks = [X.iloc[s].reset_index(drop=True) for s in sets]
    fq = [freq(X, F, s) for s in sets]
    teF, teQ = target_enc(X, F, [H, iv, T], seed); te = [teF] + teQ
    ef = ext_fill(X, F, sets, seed=0)
    sbF, sbQ = partner_labels(key, F, [H, iv, T], seed); sb = [sbF] + sbQ
    frames = [pd.concat([b, f, t, e, s], axis=1) for b, f, t, e, s in zip(blocks, fq, te, ef, sb)]
    if sib2:
        tF, tQ = partner_labels_temporal(key, F, [H, iv, T], seed)
        frames = [pd.concat([fr, tt], axis=1) for fr, tt in zip(frames, [tF] + tQ)]
    if knn:
        kt = knn_target(X, F, [H, iv, T], seed)
        frames = [pd.concat([fr, kk], axis=1) for fr, kk in zip(frames, kt)]
    return frames, (F, H, iv, T)


# models
def fit_predict(model, seed, frames):
    XF, XH, XV, XT = frames; yF, yH = Y[FIDX], Y[HIDX]
    if model == 'tabm':
        return tabm_fit_predict(seed, frames, yF, yH)
    if model in ('lgb', 'nbr', 'lgbs'):
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=10000, learning_rate=.01, num_leaves=15, min_child_samples=200,
                               colsample_bytree=.5, subsample=.85, subsample_freq=1, reg_alpha=1, reg_lambda=20,
                               random_state=seed, n_jobs=THREADS, verbosity=-1, deterministic=True)
        m.fit(XF, yF, eval_set=[(XH, yH)], eval_metric='auc', callbacks=[lgb.early_stopping(300, verbose=False)])
        it = m.best_iteration_
    elif model == 'xgb':
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=10000, learning_rate=.01, max_depth=4, min_child_weight=50, subsample=.8,
                          colsample_bytree=.5, reg_lambda=30, reg_alpha=1, tree_method='hist', eval_metric='auc',
                          early_stopping_rounds=300, random_state=seed, n_jobs=THREADS)
        m.fit(XF, yF, eval_set=[(XH, yH)], verbose=False); it = m.best_iteration
    elif model == 'cat':
        from catboost import CatBoostClassifier
        cat_idx = [XF.columns.get_loc(c) for c in CATS]
        conv = lambda d: d.assign(**{c: d[c].astype('int32') for c in CATS})
        XF, XH, XV, XT = map(conv, (XF, XH, XV, XT))
        m = CatBoostClassifier(iterations=8000, learning_rate=.04, depth=6, l2_leaf_reg=5, eval_metric='AUC',
                               random_seed=seed, od_type='Iter', od_wait=300, thread_count=THREADS, verbose=False,
                               allow_writing_files=False)
        m.fit(XF, yF, cat_features=cat_idx, eval_set=(XH, yH), use_best_model=True); it = m.get_best_iteration()
    return m.predict_proba(XV)[:, 1], m.predict_proba(XT)[:, 1], int(it)


def tabm_fit_predict(seed, frames, yF, yH):
    """TabM (Gorishniy et al., ICLR 2025; random init, no pretrained weights). All preprocessing is fitted on F rows:
    median imputation + missing flags, quantile-normal scaling, piecewise-linear bins. Early stopping on H."""
    import torch, torch.nn.functional as Fn, tabm, rtdl_num_embeddings as rne
    from sklearn.preprocessing import QuantileTransformer
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    XF, XH, XV, XT = frames; num = [c for c in XF.columns if c not in CATS]
    nF = XF[num].to_numpy('float32'); med = np.nan_to_num(np.nanmedian(nF, 0)); mc = np.where(np.isnan(nF).any(0))[0]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=10**9, random_state=0)
    qt.fit(np.where(np.isnan(nF), med, nF) + np.random.default_rng(0).normal(0, 1e-6, nF.shape).astype('float32'))
    def numx(d):
        x = d[num].to_numpy('float32'); m = np.isnan(x[:, mc]).astype('float32')
        return np.hstack([qt.transform(np.where(np.isnan(x), med, x)).astype('float32'), m])
    cats = lambda d: d[CATS].to_numpy('int64') + 1
    card = [int(max(cats(f)[:, j].max() for f in frames) + 1) for j in range(len(CATS))]
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
    xn = {n: t(numx(f)) for n, f in zip('FHVT', frames)}; xc = {n: t(cats(f), torch.long) for n, f in zip('FHVT', frames)}
    bins = rne.compute_bins(xn['F'].cpu(), n_bins=32)
    model = tabm.TabM.make(n_num_features=xn['F'].shape[1], cat_cardinalities=card, d_out=1, k=32, n_blocks=4,
                           d_block=512, dropout=.25,
                           num_embeddings=rne.PiecewiseLinearEmbeddings(bins, 16, activation=False, version='B')).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=3e-4); yt = t(yF)
    @torch.no_grad()
    def pred(n):
        model.eval(); out = []
        for s in range(0, len(xn[n]), 8192):
            out.append(torch.sigmoid(model(xn[n][s:s + 8192], xc[n][s:s + 8192]).squeeze(-1)).mean(1))
        return torch.cat(out).float().cpu().numpy()
    g = torch.Generator().manual_seed(seed); best, best_ep, state, bad = -1, 0, None, 0
    for ep in range(int(os.environ.get('TABM_EPOCHS', 60))):
        model.train()
        for b in torch.randperm(len(yF), generator=g).split(512):
            b = b.to(dev); lo = model(xn['F'][b], xc['F'][b]).squeeze(-1)
            loss = Fn.binary_cross_entropy_with_logits(lo, yt[b][:, None].expand_as(lo)); opt.zero_grad(); loss.backward(); opt.step()
        a = roc_auc_score(yH, pred('H'))
        if a > best:
            best, best_ep, bad = a, ep, 0; state = {k_: v.detach().clone() for k_, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    model.load_state_dict(state)
    return pred('V'), pred('T'), best_ep


def run(model, seed, k):
    global FIDX, HIDX
    path = f'{OUT}/{model}_{seed}_{k}'
    if os.path.exists(path + '.npz'):
        return
    t0 = time.time(); frames, (F, H, iv, T) = fold_data(k, seed, knn=(model == 'nbr'), sib2=(model == 'lgbs')); FIDX, HIDX = F, H
    pv, pt, it = fit_predict(model, seed, frames)
    auc = roc_auc_score(Y[iv], pv)
    np.savez_compressed(path + '.npz', idx=iv, oof=pv, test=pt)
    json.dump({'model': model, 'seed': seed, 'fold': k, 'auc': auc, 'iteration': it, 'n_features': frames[0].shape[1],
               'n_fit': len(F), 'n_es': len(H), 'sec': round(time.time() - t0, 1)}, open(path + '.json', 'w'))
    print(f'{model}_{seed} fold{k} auc={auc:.6f} it={it} feats={frames[0].shape[1]} sec={time.time()-t0:.0f}', flush=True)


if __name__ == '__main__':
    model, seed = sys.argv[1], int(sys.argv[2])
    for k in (range(5) if len(sys.argv) < 4 or sys.argv[3] == 'all' else [int(sys.argv[3])]):
        run(model, seed, k)
