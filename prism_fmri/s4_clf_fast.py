# S-4 ⓪ (12-10 총괄 인계, 사용자 확인 22:34): 같은 선형 분류기로 13범주 판독 — ⓪-a 원시 피질 · ⓪-b 얼린 ViT 층별 · ⓪-d 지금 Semantic 특징, ⓪-c = 저장된 Semantic test 예측
#  분류기 = (원시만: train fold ANOVA F 상위 k 화소) → train 통계 표준화 → L2 다항 로지스틱(sklearn lbfgs)
#  k · 층 · 풀링 · C는 train 1,300 안 5겹(물체 단위, 범주 층화, seed 0) 교차검증 평균 정확도로만 고름 → train 전체로 다시 학습 → test 104 한 번
# 사용 (meshgen venv, sklearn): NJ=<병렬 수> python s4_clf_fast.py <feat 폴더> <train 추론 폴더> <재개 json> <out json> <sub ...>
import os, sys, json, time, numpy as np, warnings
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')
F, IT, RES, OUT = sys.argv[1:5]; SUBS = sys.argv[5:]; W = os.path.expanduser('~/neuro3d_work/jhj/MinD-3D++')   # RES = 재개용 기존 json(그 칸은 다시 안 계산)
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]   # 12-10 23:00: 첫 격자(~1.0) 끝에서 CV가 아직 올라 10 · 100 추가 — 이미 계산한 칸은 다시 안 함
CS_RAW = CS   # 12-11 00:40 빠른 방식(train 행 공간)으로 원시도 C 10 · 100까지 — 이전 메모: 12-11 00:25: 원시 고차원(최대 31,141)은 C 1에서도 한 칸 50분+ 걸려 10 · 100은 안 넣음 (ViT · Semantic만 확장)
KS = [250, 500, 1000, 2000, 5000, 10000, 0]   # 0 = 유효 화소 전부
def test_comp(s): n = int(s[-1]); return f'{W}/prism_p10/infer_test/sub-0001_keep/components.npz' if n == 1 else f'{W}/prism_g20k/s{n}/infer/{s}_keep/components.npz'
def prep(Xa, ya, Xb, k=None):
    if k and k < Xa.shape[1]: sel = SelectKBest(f_classif, k=k).fit(Xa, ya); Xa, Xb = sel.transform(Xa), sel.transform(Xb)
    sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb)
    if Xa.shape[1] > Xa.shape[0]:   # 12-11: 원시 고차원은 train 행 공간(그람 고유분해)으로 — L2 로지스틱 해가 이 공간 안이라 같은 문제, 속도만 다름
        ev, U = np.linalg.eigh(Xa @ Xa.T); kp = ev > ev.max() * 1e-9; U, ev = U[:, kp], ev[kp]; Xb = (Xb @ Xa.T) @ U / np.sqrt(ev); Xa = U * np.sqrt(ev)
    return Xa, Xb
def lr(C): return LogisticRegression(C=C, max_iter=3000)
def fold_task(X, y, a, b, k, Cs):
    Xa, Xb = prep(X[a], y[a], X[b], k); return {C: int((lr(C).fit(Xa, y[a]).predict(Xb) == y[b]).sum()) for C in Cs}
def fit_test(X, y, Xt, C, k=None):
    Xa, Xb = prep(X, y, Xt, k); return lr(C).fit(Xa, y).predict(Xb)
NJ = int(os.environ.get('NJ', '10'))
R = json.load(open(OUT)) if os.path.exists(OUT) else {}
R0 = json.load(open(RES)) if os.path.exists(RES) else {}
for s in SUBS:
    key = lambda t: f'{t[0]}|{t[1]}|{t[2]}|{t[3]}'
    if s not in R and s in R0: R[s] = R0[s]
    if s in R and all(key(t) in R[s]['cv'] for t in [('raw', k, None, C) for k in KS for C in CS_RAW] + [('vit', l, p, C) for l in range(25) for p in range(2) for C in CS] + [('sem', None, None, C) for C in CS]): continue
    t0 = time.time(); d = np.load(f'{F}/{s}.npz'); sp = d['split']; name = [str(x) for x in d['name']]; y = d['cat']
    tr, te = np.where(sp == 'train')[0], np.where(sp == 'test')[0]; ytr, yte = y[tr], y[te]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(tr, ytr))
    raw = d['raw'].astype(np.float32); vit = d['vit'].astype(np.float32)   # [N, 25, 2, 1024]
    # Semantic 특징 (train = 이번 추론, test = 저장된 추론) · ⓪-c 예측
    ci = np.load(f'{IT}/{s}_keep/components.npz', allow_pickle=True); ct = np.load(test_comp(s), allow_pickle=True)
    ix = {str(n): i for i, n in enumerate(ci['name'])}; jx = {str(n): i for i, n in enumerate(ct['name'])}
    sem_tr = ci['sem'][[ix[name[i]] for i in tr]].astype(np.float32); sem_te = ct['sem'][[jx[name[i]] for i in te]].astype(np.float32)
    assert (ci['cls'][[ix[name[i]] for i in tr]] == ytr).all() and (ct['cls'][[jx[name[i]] for i in te]] == yte).all()
    pc = ct['cls_pred'][[jx[name[i]] for i in te]].astype(int)
    tasks = [('raw', k, None, C) for k in KS for C in CS_RAW] + [('vit', l, p, C) for l in range(25) for p in range(2) for C in CS] + [('sem', None, None, C) for C in CS]
    cv = dict(R[s]['cv']) if s in R else {}
    todo = [t for t in tasks if key(t) not in cv]
    groups = {}
    for t in todo: groups.setdefault((t[0], t[1], t[2]), []).append(t[3])
    jobs = [(g, fi) for g in groups for fi in range(len(folds))]
    def XY(g): return raw[tr] if g[0] == 'raw' else vit[tr, g[1], g[2]] if g[0] == 'vit' else sem_tr
    out = Parallel(n_jobs=NJ)(delayed(fold_task)(XY(g), ytr, folds[fi][0], folds[fi][1], (g[1] or None) if g[0] == 'raw' else None, groups[g]) for g, fi in jobs)
    acc = {}
    for (g, fi), o in zip(jobs, out):
        for C, v in o.items(): acc.setdefault((g, C), []).append(v / len(folds[fi][1]))
    for (g, C), v in acc.items(): cv[key((g[0], g[1], g[2], C))] = float(np.mean(v))
    sc = [cv[key(t)] for t in tasks]
    best = lambda kind: max(((t, v) for t, v in zip(tasks, sc) if t[0] == kind), key=lambda z: z[1])
    res = {'n_train': len(tr), 'n_test': len(te), 'cv': cv, 'y_test': yte.tolist(), 'names_test': [name[i] for i in te],
           'c': {'pred': pc.tolist(), 'acc': float((pc == yte).mean())}}
    (_, ka, _, Ca), va = best('raw'); res['a'] = {'k': ka, 'C': Ca, 'cv': va, 'pred': fit_test(raw[tr], ytr, raw[te], Ca, ka if ka else None).tolist()}
    (_, lb, pb, Cb), vb = best('vit'); res['b'] = {'layer': lb + 1, 'pool': ['cls', 'patch'][pb], 'C': Cb, 'cv': vb, 'pred': fit_test(vit[tr, lb, pb], ytr, vit[te, lb, pb], Cb).tolist()}
    (_, _, _, Cd), vd = best('sem'); res['d'] = {'C': Cd, 'cv': vd, 'pred': fit_test(sem_tr, ytr, sem_te, Cd).tolist()}
    # 참고: ViT 마지막 출력(LayerNorm 뒤 = Semantic 입력 층) 고정일 때 test (선택은 CV C만)
    for x in ('a', 'b', 'd'): res[x]['acc'] = float((np.array(res[x]['pred']) == yte).mean())
    R[s] = res; json.dump(R, open(OUT, 'w'))
    print(f'S4_CLF {s} | ⓪-a k {ka} C {Ca} cv {va:.3f} test {res["a"]["acc"]:.3f} | ⓪-b 층 {lb + 1} {["cls", "patch"][pb]} C {Cb} cv {vb:.3f} test {res["b"]["acc"]:.3f} | ⓪-c {res["c"]["acc"]:.3f} | ⓪-d C {Cd} cv {vd:.3f} test {res["d"]["acc"]:.3f} | {time.time() - t0:.0f}s', flush=True)
print('S4_CLF_DONE', flush=True)
