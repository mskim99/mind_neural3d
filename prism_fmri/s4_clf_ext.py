# S-4 ⓪ (12-10 총괄 인계, 사용자 확인 22:34): 같은 선형 분류기로 13범주 판독 — ⓪-a 원시 피질 · ⓪-b 얼린 ViT 층별 · ⓪-d 지금 Semantic 특징, ⓪-c = 저장된 Semantic test 예측
#  분류기 = (원시만: train fold ANOVA F 상위 k 화소) → train 통계 표준화 → L2 다항 로지스틱(sklearn lbfgs)
#  k · 층 · 풀링 · C는 train 1,300 안 5겹(물체 단위, 범주 층화, seed 0) 교차검증 평균 정확도로만 고름 → train 전체로 다시 학습 → test 104 한 번
# 사용 (meshgen venv, sklearn): python s4_clf.py <feat 폴더> <train 추론 폴더> <out json> <sub ...>
import os, sys, json, time, numpy as np, warnings
from joblib import Parallel, delayed
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
warnings.filterwarnings('ignore')
F, IT, OUT = sys.argv[1:4]; SUBS = sys.argv[4:]; W = os.path.expanduser('~/neuro3d_work/jhj/MinD-3D++')
CS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]   # 12-10 23:00: 첫 격자(~1.0) 끝에서 CV가 아직 올라 10 · 100 추가 — 이미 계산한 칸은 다시 안 함
CS_RAW = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]   # 12-11 00:25: 원시 고차원(최대 31,141)은 C 1에서도 한 칸 50분+ 걸려 10 · 100은 안 넣음 (ViT · Semantic만 확장)
KS = [250, 500, 1000, 2000, 5000, 10000, 0]   # 0 = 유효 화소 전부
def test_comp(s): n = int(s[-1]); return f'{W}/prism_p10/infer_test/sub-0001_keep/components.npz' if n == 1 else f'{W}/prism_g20k/s{n}/infer/{s}_keep/components.npz'
def model(C, k=None):
    st = [SelectKBest(f_classif, k=k)] if k else []
    return make_pipeline(*st, StandardScaler(), LogisticRegression(C=C, max_iter=3000))
def cv_score(X, y, folds, C, k=None):
    return float(np.mean([(model(C, k).fit(X[a], y[a]).predict(X[b]) == y[b]).mean() for a, b in folds]))
def fit_test(X, y, Xt, C, k=None):
    m = model(C, k).fit(X, y); return m.predict(Xt)
R = json.load(open(OUT)) if os.path.exists(OUT) else {}
for s in SUBS:
    key = lambda t: f'{t[0]}|{t[1]}|{t[2]}|{t[3]}'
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
    def run(t):
        kind, a, p, C = t
        if kind == 'raw': X = raw[tr]; return cv_score(X, ytr, folds, C, a if a else None)
        if kind == 'vit': return cv_score(vit[tr, a, p], ytr, folds, C)
        return cv_score(sem_tr, ytr, folds, C)
    cv = dict(R[s]['cv']) if s in R else {}
    todo = [t for t in tasks if key(t) not in cv]
    for t, v in zip(todo, Parallel(n_jobs=10)(delayed(run)(t) for t in todo)): cv[key(t)] = v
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
