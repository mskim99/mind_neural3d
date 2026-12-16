# MS-2 ⓪ (12-11 총괄 인계, 사용자 확인 11:10): 회차별로 정규화한 피질 반응을 Semantic에 보태면 13범주 해독이 오르나 — 학습 · 생성 없음
#  (b) 늦은 합치기: 지금 Semantic(P-10 저장 test 점수 cls_score) + 회차 정규화 원시 피질 로지스틱(MS-1 "회차 앎", 피험자마다 MS-1 CV가 고른 정규화 · k · C)
#      두 점수를 물체마다 13범주 안에서 표준화(z)한 뒤 가중 합 — 온도 · 척도를 맞출 필요가 없게(Semantic train 점수가 학습 물체라 부풀어 온도를 train에서 못 맞춤)
#      ① 가중 0.5 고정(미리 정함, 판정용)  ② train 회차 빼기 CV로 고름(원시 = CV 확률, Semantic = 부푼 train 점수 → Semantic 쪽으로 치우침, 참고)
#      ③ test 가중 곡선(그림만, 고르기에 안 씀)
#  (a) ViT 앞 정규화: ms2_feat.py 특징 → 층 · 풀링 · C를 train 회차 빼기 8겹 CV로 고름(MS-1과 같은 접기) → test
#  부트스트랩 = MS-1과 같음: test 물체 이름을 7명 공통으로 다시 뽑기 5,000번, 기준 = 지금 Semantic 저장 예측(S-4 ⓪-c)
import os, sys, csv, glob, json, time, argparse, numpy as np, warnings
from joblib import Parallel, delayed
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')
W = os.path.expanduser('~/neuro3d_work/jhj/MinD-3D++')
ap = argparse.ArgumentParser()
ap.add_argument('--subs', nargs='+', default=['sub-0001', 'sub-0002', 'sub-0003', 'sub-0005', 'sub-0006', 'sub-0007', 'sub-0008'])
ap.add_argument('--parts', default='b')
ap.add_argument('--out', default=f'{W}/prism_ms2')
ap.add_argument('--feat2', default=f'{W}/prism_ms2/feat')
ap.add_argument('--jobs', type=int, default=5)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
FEAT, IT, ANN = f'{W}/prism_s4/feat', f'{W}/prism_s4/infer_train', f'{W}/data/fMRI-Shape/annotations'
MS1 = json.load(open(f'{W}/prism_ms1/ms1.json')); NR, NC = 32, 13
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]; WS = [round(x, 2) for x in np.linspace(0, 1, 21)]
def test_comp(s): n = int(s[-1]); return f'{W}/prism_p10/infer_test/sub-0001_keep/components.npz' if n == 1 else f'{W}/prism_g20k/s{n}/infer/{s}_keep/components.npz'

def load(s):   # MS-1 load()의 원시 · Semantic 부분
    d = np.load(f'{FEAT}/{s}.npz'); sp = d['split']; name = [str(x) for x in d['name']]; y = d['cat'].astype(int)
    tr = np.where(sp == 'train')[0]; te = np.where(sp == 'test')[0]; te = te[np.argsort([name[i] for i in te])]
    ci = np.load(f'{IT}/{s}_keep/components.npz', allow_pickle=True); ct = np.load(test_comp(s), allow_pickle=True)
    ix = {str(n): i for i, n in enumerate(ci['name'])}; jx = {str(n): i for i, n in enumerate(ct['name'])}
    itr = [ix[name[i]] for i in tr]; ite = [jx[name[i]] for i in te]
    assert (ci['cls'][itr] == y[tr]).all() and (ct['cls'][ite] == y[te]).all()
    occ = {}
    for fn in glob.glob(f'{ANN}/sub_{s[-4:]}_beh/shape_*_*.csv'):
        run = int(os.path.basename(fn)[:-4].split('_')[-1]); j = 0
        for r in csv.DictReader(open(fn)):
            pth = r.get('stim_path', '') or ''
            if pth.endswith('.mp4'): occ.setdefault(pth.split('stimuli/')[1][:-4], []).append((run, j)); j += 1
    ntr, nte = [name[i] for i in tr], [name[i] for i in te]
    return dict(ntr=ntr, nte=nte, ytr=y[tr], yte=y[te], rtr=np.array([occ[k][0][0] for k in ntr]), rte=np.array([sorted(q for q, _ in occ[k]) for k in nte]),
                raw=(d['raw'][tr].astype(np.float32), d['raw'][te].astype(np.float32)),
                sem_tr=ci['cls_score'][itr].astype(np.float64), sem_te=ct['cls_score'][ite].astype(np.float64), sem_pred=ct['cls_pred'][ite].astype(int))

def zfit(X): m = X.mean(0); sd = X.std(0); sd[sd < 1e-6] = 1.0; return m, sd
def run_stats(X, r): return {int(q): zfit(X[r == q]) for q in np.unique(r)}
def normalize(X, r, st, kind):
    M = np.stack([st[int(q)][0] for q in r]); out = X - M
    return out if kind == 'mean' else out / np.stack([st[int(q)][1] for q in r])
def normalize_two(X, r2, st, kind):
    M = np.stack([(st[int(a)][0] + st[int(b)][0]) / 2 for a, b in r2]); out = X - M
    return out if kind == 'mean' else out / np.stack([(st[int(a)][1] + st[int(b)][1]) / 2 for a, b in r2])
def group_folds(groups, n=8, seed=0):   # MS-1과 같음
    u = np.random.RandomState(seed).permutation(np.unique(groups)); return [np.isin(groups, g) for g in np.array_split(u, n)]
def prep(Xa, ya, Xb, k):   # MS-1과 같음
    if k and k < Xa.shape[1]:
        Fv, _ = f_classif(Xa, ya); idx = np.argsort(-np.nan_to_num(Fv))[:k]; Xa, Xb = Xa[:, idx], Xb[:, idx]
    m, sd = zfit(Xa); Xa = (Xa - m) / sd; Xb = (Xb - m) / sd
    if Xa.shape[1] > Xa.shape[0]:
        ev, U = np.linalg.eigh(Xa @ Xa.T); kp = ev > ev.max() * 1e-9; U, ev = U[:, kp], ev[kp]
        Xb = (Xb @ Xa.T) @ U / np.sqrt(ev); Xa = U * np.sqrt(ev)
    return Xa.astype(np.float64), Xb.astype(np.float64)
def logp(Xa, ya, Xb, C): return LogisticRegression(C=C, max_iter=3000).fit(Xa, ya).predict_log_proba(Xb)
def zc(S): S = S - S.mean(1, keepdims=True); return S / (S.std(1, keepdims=True) + 1e-12)   # 물체마다 13범주 안 표준화
def fuse(Lr, Ss, w): return w * zc(Lr) + (1 - w) * zc(Ss)

R = json.load(open(f'{A.out}/ms2.json')) if os.path.exists(f'{A.out}/ms2.json') else {}
T0 = time.time()
for s in A.subs:
    D = load(s); Rs = R.setdefault(s, {}); ytr, yte, rtr = D['ytr'], D['yte'], D['rtr']
    Rs['y_test'] = yte.tolist(); Rs['names_test'] = D['nte']; Rs['sem_pred'] = D['sem_pred'].tolist(); Rs['sem_acc'] = float((D['sem_pred'] == yte).mean())
    if 'b' in A.parts:
        m1 = MS1[s]['d']['res']; kind = max(('mean', 'z'), key=lambda kd: m1[f'raw|{kd}|B']['cv']); k, C = m1[f'raw|{kind}|B']['k'], m1[f'raw|{kind}|B']['C']
        Xtr, Xte = D['raw']; st = run_stats(Xtr, rtr)
        Xa, Xb = prep(normalize(Xtr, rtr, st, kind), ytr, normalize_two(Xte, D['rte'], st, kind), k); Lte = logp(Xa, ytr, Xb, C)
        folds = group_folds(rtr)
        def cvf(te):
            tri = ~te; st1 = run_stats(Xtr[tri], rtr[tri]); st2 = run_stats(Xtr[te], rtr[te])   # 빠진 회차는 자기 train 물체 통계(MS-1 CV "회차 앎"과 같음)
            a, b = prep(normalize(Xtr[tri], rtr[tri], st1, kind), ytr[tri], normalize(Xtr[te], rtr[te], st2, kind), k); return logp(a, ytr[tri], b, C)
        outs = Parallel(n_jobs=min(A.jobs, 8))(delayed(cvf)(te) for te in folds)
        Lcv = np.zeros((len(ytr), NC))
        for te, o in zip(folds, outs): Lcv[te] = o
        cv_w = {w: float((fuse(Lcv, D['sem_tr'], w).argmax(1) == ytr).mean()) for w in WS}
        w2 = max(WS, key=lambda w: (cv_w[w], -abs(w - 0.5)))
        Rs['b'] = {'kind': kind, 'k': k, 'C': C, 'raw_cv_acc': float((Lcv.argmax(1) == ytr).mean()), 'sem_train_acc_inflated': float((D['sem_tr'].argmax(1) == ytr).mean()),
                   'raw_test_pred': Lte.argmax(1).tolist(), 'raw_test_acc': float((Lte.argmax(1) == yte).mean()),
                   'fixed': {'w': 0.5, 'pred': fuse(Lte, D['sem_te'], 0.5).argmax(1).tolist()}, 'cvpick': {'w': w2, 'cv': cv_w, 'pred': fuse(Lte, D['sem_te'], w2).argmax(1).tolist()},
                   'test_curve_reference_only': {w: float((fuse(Lte, D['sem_te'], w).argmax(1) == yte).mean()) for w in WS},
                   'raw_logp_test': Lte.round(5).tolist(), 'sem_score_test': D['sem_te'].round(6).tolist()}
        for kk in ('fixed', 'cvpick'): Rs['b'][kk]['acc'] = float((np.array(Rs['b'][kk]['pred']) == yte).mean())
        b = Rs['b']; print(f'MS2 {s} (b) {kind} k {k} C {C} | 원시 test {b["raw_test_acc"]:.3f} (CV {b["raw_cv_acc"]:.3f}) · Semantic {Rs["sem_acc"]:.3f} (train 부풂 {b["sem_train_acc_inflated"]:.3f}) | 합침 0.5 {b["fixed"]["acc"]:.3f} · CV 가중 {w2} {b["cvpick"]["acc"]:.3f} | {time.time() - T0:.0f}s', flush=True)
    if 'a' in A.parts:
        d2 = np.load(f'{A.feat2}/{s}.npz'); nm = [str(x) for x in d2['name']]; ix = {n: i for i, n in enumerate(nm)}
        itr = [ix[n] for n in D['ntr']]; ite = [ix[n] for n in D['nte']]; assert (d2['cat'][itr] == ytr).all() and (d2['cat'][ite] == yte).all()
        folds = group_folds(rtr); Ra = Rs.setdefault('a', {})
        for kind in ('mean', 'z'):
            V = d2[f'vit_{kind}']
            def task(l, p, fi):
                te = folds[fi]; X = V[itr, l, p].astype(np.float64); m, sd = zfit(X[~te]); Xa, Xb = (X[~te] - m) / sd, (X[te] - m) / sd
                clf = LogisticRegression(C=CS[0], max_iter=3000, warm_start=True); o = {}
                for C in CS: clf.set_params(C=C); clf.fit(Xa, ytr[~te]); o[C] = int((clf.predict(Xb) == ytr[te]).sum())
                return o
            jobs = [(l, p, fi) for l in range(25) for p in range(2) for fi in range(len(folds))]
            outs = Parallel(n_jobs=A.jobs)(delayed(task)(*j) for j in jobs)
            cv = {}
            for (l, p, fi), o in zip(jobs, outs):
                for C, v in o.items(): cv[(l, p, C)] = cv.get((l, p, C), 0) + v / len(ytr)
            def fit_test(l, p, C):
                X = V[itr, l, p].astype(np.float64); Xt = V[ite, l, p].astype(np.float64); m, sd = zfit(X)
                return LogisticRegression(C=C, max_iter=3000).fit((X - m) / sd, ytr).predict((Xt - m) / sd)
            (lb, pb, Cb) = max(cv, key=lambda t: cv[t]); pr = fit_test(lb, pb, Cb)
            per_layer = {}
            for l in range(25):   # 층마다 CV로 고른 풀링 · C의 test (곡선용, 판정은 위 한 번)
                (_, pl, Cl) = max(((l, p, C) for p in range(2) for C in CS), key=lambda t: cv[t]); per_layer[l + 1] = {'pool': ['cls', 'patch'][pl], 'C': Cl, 'cv': cv[(l, pl, Cl)], 'acc': float((fit_test(l, pl, Cl) == yte).mean())}
            Ra[kind] = {'layer': lb + 1, 'pool': ['cls', 'patch'][pb], 'C': Cb, 'cv': cv[(lb, pb, Cb)], 'pred': pr.tolist(), 'acc': float((pr == yte).mean()), 'per_layer': per_layer,
                        'cv_all': {f'{l + 1}|{p}|{C}': v for (l, p, C), v in cv.items()}}
            print(f'MS2 {s} (a) {kind}: 층 {lb + 1} {["cls", "patch"][pb]} C {Cb} CV {cv[(lb, pb, Cb)]:.3f} test {Ra[kind]["acc"]:.3f} | {time.time() - T0:.0f}s', flush=True)
    json.dump(R, open(f'{A.out}/ms2.json', 'w'))
print('MS2_DONE', flush=True)
