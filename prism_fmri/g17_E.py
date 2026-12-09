# G-17b (CPU): ⓔ = 예측(Semantic) category의 train 평균 r + s × (fMRI로 읽은 범주 안 나머지)
#  나머지 정답 = GT r − (그 물체 GT category의 train 평균 r, fold 안 train에서만)
#  고정 ViT 몸통(1,024) → 나머지 릿지, train 1,300 물체 단위 5겹 out-of-fold. 표준화 · 알파 · s는 fold 안에서(안쪽 5겹)
#  s ∈ {0, .25, .5, .75, 1}: 안쪽 out-of-fold에서 |예측 category 평균 + s·나머지 − r| 최소
#  그 뒤 train 검증 104에 ⓑ ⓒ ⓓ ⓔ를 k 두 범위([0.67, 1.5] · [0.5, 2.0])로 → CD · EMD · 비율 절대오차 · 잘린 수
#  ⓐ · 기존 범위 ⓑⓒⓓ는 B_result_d.json 값을 그대로 씀(k가 같으면 같은 메시라 다시 재지 않음)
#  --test: 통과 뒤 D용 — 전체 train 1,300으로 고정한 계수(알파 · s는 train 5겹 중앙값)로 test 104의 r̂ⓔ · r̂ⓒ를 test_targets.json에
# 사용: python g17_E.py --dir /home/oem/jhj/MinD-3D++/prism_g17 [--test]
import os, sys, json, argparse, numpy as np, trimesh
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, '/home/oem/jhj/fair_eval/fair_eval/scripts')
from g17_ratio import points, ratio, scale_y
from multiprocessing import Pool
p = argparse.ArgumentParser(); p.add_argument('--dir', required=True); p.add_argument('--workers', type=int, default=6); p.add_argument('--test', action='store_true'); p.add_argument('--test_comp', default=''); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; T = a.dir; rng = np.random.default_rng(0)
RG = json.load(open(f'{T}/r_train_gt.json'))
F = np.load(f'{W}/prism_g16/feat/sub-0001.npz'); names = [str(x).split('/')[-1] for x in F['name_tr']]; X0 = F['trunk_tr'].astype(np.float64)
comp = np.load(f'{T}/infer_train/sub-0001_keep/components.npz', allow_pickle=True); cls = [str(c) for c in comp['classes']]
PRED = {str(n).split('/')[-1]: cls[int(cp)] for n, cp in zip(comp['name'], comp['cls_pred'])}
ok = np.array([RG.get(u, {}).get('r') is not None for u in names])
X = X0[ok]; nm = [n for n, o in zip(names, ok) if o]; y = np.array([RG[u]['r'] for u in nm]); cat = np.array([RG[u]['cat'] for u in nm]); pcat = np.array([PRED[u] for u in nm])
ALPH = np.logspace(-2, 5, 15); SS = [0, 0.25, 0.5, 0.75, 1.0]
def ridge_fit(Xt, yt, al):
    m, s = Xt.mean(0), Xt.std(0) + 1e-6; Z = (Xt - m) / s; ym = yt.mean(); K = Z @ Z.T / Z.shape[1]
    w = np.linalg.solve(K + al * np.eye(len(Z)), yt - ym); return lambda Xn: ((Xn - m) / s) @ Z.T / Z.shape[1] @ w + ym
def cmeans(idx):  # GT category 평균 (주어진 물체들만)
    return {c: float(y[idx][cat[idx] == c].mean()) for c in np.unique(cat[idx])}
def fit_fold(tr):
    """tr(불리언) 안에서: 안쪽 5겹으로 알파(나머지 MSE) · s(비율 절대오차) 고르고, tr 전체로 적합한 예측기 반환"""
    it = np.where(tr)[0]; f = np.arange(len(it)) % 5; rng.shuffle(f)
    # 안쪽 fold마다 범주 평균 · 나머지를 안쪽 train에서만
    best, ba, oofs = 1e9, ALPH[0], None
    for al in ALPH:
        pr = np.zeros(len(it)); mu_p = np.zeros(len(it))
        for k in range(5):
            itr, ite = it[f != k], it[f == k]; cm = cmeans(itr); res = y[itr] - np.array([cm[c] for c in cat[itr]])
            pr[f == k] = ridge_fit(X[itr], res, al)(X[ite]); mu_p[f == k] = [cm.get(c, y[itr].mean()) for c in pcat[ite]]
            # 나머지 정답(안쪽 test, 안쪽 train 평균 기준)
        rt = np.zeros(len(it))
        for k in range(5):
            itr, ite = it[f != k], it[f == k]; cm = cmeans(itr); rt[f == k] = y[ite] - np.array([cm.get(c, y[itr].mean()) for c in cat[ite]])
        sc = np.mean((pr - rt) ** 2)
        if sc < best: best, ba, oofs = sc, al, (pr.copy(), mu_p.copy())
    pr, mu_p = oofs; err = {s: float(np.mean(np.abs(mu_p + s * pr - y[it]))) for s in SS}; sb = min(err, key=err.get)
    cm = cmeans(it); res = y[it] - np.array([cm[c] for c in cat[it]]); g = ridge_fit(X[it], res, ba)
    return g, float(ba), float(sb), err
fold = np.arange(len(y)) % 5; rng.shuffle(fold); oof = np.zeros_like(y); INFO = []
for k in range(5):
    g, al, sb, err = fit_fold(fold != k); oof[fold == k] = sb * g(X[fold == k]); INFO.append({'alpha': al, 's': sb, 'inner_abs_err': err})
    print('fold', k, 'alpha', round(al, 3), 's', sb, {kk: round(v, 4) for kk, v in err.items()}, flush=True)
L = [l.strip().split('/')[1] for l in open(f'{T}/train104.txt') if l.strip()]; idx = {n: i for i, n in enumerate(nm)}; EX = set(L)
CMEAN = {c: float(np.mean([v['r'] for u2, v in RG.items() if v['cat'] == c and v['r'] is not None and u2 not in EX])) for c in sorted({v['cat'] for v in RG.values()})}
RE = {u: CMEAN[PRED[u]] + float(oof[idx[u]]) for u in L}
json.dump(RE, open(f'{T}/r_pred_e.json', 'w'), indent=0)
if a.test:
    g, al, sb, err = fit_fold(np.ones(len(y), bool)); s_fix = float(np.median([i['s'] for i in INFO]))
    Ft = [str(x).split('/')[-1] for x in F['name_te']]; Xt = F['trunk_te'].astype(np.float64)
    tc = np.load(a.test_comp, allow_pickle=True)
    TP = {str(n).split('/')[-1]: [str(c) for c in tc['classes']][int(cp)] for n, cp in zip(tc['name'], tc['cls_pred'])}
    CM_all = {c: float(np.mean([v['r'] for v in RG.values() if v['cat'] == c and v['r'] is not None])) for c in sorted({v['cat'] for v in RG.values()})}
    rp = g(Xt); TT = {u: {'c': CM_all[TP[u]], 'e': CM_all[TP[u]] + s_fix * float(rp[i]), 'pred_cat': TP[u]} for i, u in enumerate(Ft)}
    json.dump({'alpha': al, 's': s_fix, 'targets': TT}, open(f'{T}/test_targets.json', 'w'), indent=0); print('TEST_TARGETS', len(TT), 's', s_fix); sys.exit()
# ---- train 검증 104: k 두 범위
OLD = {r['u']: r for r in json.load(open(f'{T}/B_result_d.json'))}; RD = json.load(open(f'{T}/r_pred.json'))
GTP = lambda c, u: f'{W}/data/shapenet_b/{c}/{u}/models/model_normalized.obj'
from official_pc import compute_trimesh_chamfer, compute_emd, pc_norm
RANGES = {'k067_15': (0.67, 1.5), 'k05_2': (0.5, 2.0)}
def work(u):
    o = OLD[u]; c = o['cat']; src = f'{T}/yawg_a/{u}/{u}.glb'; m0 = trimesh.load(src, force='mesh'); r0 = o['r_gen']
    tg = {'b': RG[u]['r'], 'c': CMEAN[PRED[u]], 'd': RD[u], 'e': RE[u]}
    G = [pc_norm(trimesh.sample.sample_surface(trimesh.load(GTP(c, u), force='mesh'), 2048, seed=s)[0]).astype(np.float32) for s in range(5)]
    def dist(mesh):
        cd, em = [], []
        for s in range(5):
            P = pc_norm(trimesh.sample.sample_surface(mesh, 2048, seed=s)[0]).astype(np.float32)
            cd.append(compute_trimesh_chamfer(G[s], P) * 100); em.append(compute_emd(G[s], P) * 100)
        return float(np.mean(cd)), float(np.mean(em))
    out = {'u': u, 'cat': c, 'pred_cat': PRED[u], 'r_gen': r0, 'r_gt': RG[u]['r'], 'a': o['sets']['a'], 'sets': {}}
    for rk, (lo, hi) in RANGES.items():
        for s, t in tg.items():
            k = float(np.exp(t - r0)); kc = float(np.clip(k, lo, hi))
            if s in o['sets'] and abs(o['sets'][s]['k'] - kc) < 1e-9: cd, em = o['sets'][s]['cd'], o['sets'][s]['emd']
            else:
                m = scale_y(m0.copy(), kc); cd, em = dist(m)
                if s == 'e' or rk == 'k05_2': os.makedirs(f'{T}/mesh_{s}_{rk}/{u}', exist_ok=True); m.export(f'{T}/mesh_{s}_{rk}/{u}/{u}.glb')
            out['sets'][f'{s}|{rk}'] = {'cd': cd, 'emd': em, 'r': float(r0 + np.log(kc)), 'k': kc, 'clipped': bool(k != kc), 'target': float(t)}
    return out
with Pool(a.workers) as pl: RES = pl.map(work, L)
S = {}
for rk in RANGES:
    for s in 'bcde':
        rows = [r['sets'][f'{s}|{rk}'] for r in RES]
        S[f'{s}|{rk}'] = {'cd': float(np.mean([x['cd'] for x in rows])), 'emd': float(np.mean([x['emd'] for x in rows])), 'abs_err': float(np.mean([abs(x['r'] - r['r_gt']) for x, r in zip(rows, RES)])),
                          'target_abs_err': float(np.mean([abs(x['target'] - r['r_gt']) for x, r in zip(rows, RES)])), 'clipped': int(sum(x['clipped'] for x in rows)),
                          'cd_minus_a_mean': float(np.mean([x['cd'] - r['a']['cd'] for x, r in zip(rows, RES)])), 'cd_better_than_a': int(sum(x['cd'] < r['a']['cd'] for x, r in zip(rows, RES)))}
    ce = np.array([r['sets'][f'e|{rk}']['cd'] - r['sets'][f'c|{rk}']['cd'] for r in RES]); S[f'e_minus_c|{rk}'] = {'cd_mean': float(ce.mean()), 'cd_median': float(np.median(ce)), 'e_better': int((ce < 0).sum())}
S['a'] = {'cd': float(np.mean([r['a']['cd'] for r in RES])), 'emd': float(np.mean([r['a']['emd'] for r in RES])), 'abs_err': float(np.mean([abs(r['r_gen'] - r['r_gt']) for r in RES]))}
S['folds'] = INFO
json.dump({'summary': S, 'per_obj': RES}, open(f'{T}/E_result.json', 'w'), indent=1)
print(json.dumps({k: v for k, v in S.items() if k != 'folds'}, ensure_ascii=False, indent=1)); print('G17_E_DONE')
