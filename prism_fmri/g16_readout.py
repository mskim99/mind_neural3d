# G-16 진단 0 판독 (12-08): fMRI 특징 → 정답 임베딩 선형 판독(릿지, 학습 없음 · CPU), test에서 같은 범주 양자택일 · 전체 식별 · 범주 정확도
#  특징(G-13과 같은 파일): ㉠ 몸통 trunk 1024 · ㉡ Semantic sem 768 · ㉢ Appearance var 384 · ㉣ 이어 붙임 · ㉤ 피질 원 신호 ctx 47,408
#  정답: Uni3D-L 형상 임베딩(GT 메시 점구름, 물체마다 L2 정규화) · 비교 기준 프레임 0 DINOv2 조건 토큰 평균 · TRELLIS 구조 잠재 PCA 64
#  릿지: X는 train 평균 · 표준편차로 표준화, Y도 train으로 표준화. 커널 형태로 풀고 알파는 train 안 5겹(held-out 차원별 상관 평균 최대)
#  분산 보정(Cross-cue Methods 식 1): 차원마다 train GT 표준편차 / train 교차검증 예측 표준편차로 test 예측의 편차를 다시 늘림(test 정답 안 씀)
#  채점(표준화 공간, 상관 = 가운데 맞춘 cos): 같은 범주 양자택일 = corr(예측 i, GT i) > corr(예측 i, GT j), j는 같은 category 다른 test 물체, 모든 쌍 평균(우연 50 %)
#    permutation: test 예측 줄을 섞어 1,000번 → p = (null ≥ 관측 수 + 1) / 1,001 · 전체 식별 = 104개 중 GT i 순위 백분위 · 범주 정확도 = 예측과 가장 가까운 test GT의 category
#  교사 상한: Uni3D seed 1 점구름 임베딩으로 seed 0 GT를 같은 범주 양자택일(교사가 같은 범주 물체를 구별하는지)
# 사용: python g16_readout.py --dir /home/oem/jhj/MinD-3D++/prism_g16 --subs 1 6 --out g16_readout.json
import json, argparse, time, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--dir', required=True); p.add_argument('--subs', nargs='+', default=['1']); p.add_argument('--out', required=True)
p.add_argument('--perm', type=int, default=1000); p.add_argument('--ann', default='/home/oem/jhj/MinD-3D++/data/fMRI-Shape/annotations'); a = p.parse_args(); D = a.dir; rng = np.random.default_rng(0)
CAT_te = None
def z(tr, te):
    m, s = tr.mean(0), tr.std(0) + 1e-6; return (tr - m) / s, (te - m) / s
def corr_rows(A, B):   # 줄마다 가운데 맞춘 cos, [n,d] x [m,d] → [n,m]
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-9; B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-9; return A @ B.T
ALPHAS = np.logspace(-1, 6, 15)
def ridge(Xtr, Ytr, Xte, mtr=None):
    if mtr is not None: Xtr, Ytr = Xtr[mtr], Ytr[mtr]
    Xtr, Xte = z(Xtr, Xte); my, sy = Ytr.mean(0), Ytr.std(0) + 1e-6; Y = (Ytr - my) / sy
    n, pdim = Xtr.shape; K = Xtr @ Xtr.T / pdim; Kte = Xte @ Xtr.T / pdim
    fold = np.arange(n) % 5; rng.shuffle(fold); best, bestA, cvbest = -9, None, None
    for al in ALPHAS:
        cv = np.zeros_like(Y)
        for f in range(5):
            t, v = fold != f, fold == f
            cv[v] = K[np.ix_(v, t)] @ np.linalg.solve(K[np.ix_(t, t)] + al * np.eye(t.sum()), Y[t])
        r = np.nanmean([np.corrcoef(cv[:, d], Y[:, d])[0, 1] for d in range(Y.shape[1]) if cv[:, d].std() > 0] or [0])
        if r > best: best, bestA, cvbest = r, al, cv
    P = Kte @ np.linalg.solve(K + bestA * np.eye(n), Y)
    sc = 1.0 / (cvbest.std(0) + 1e-9); Pc = (P - cvbest.mean(0)) * sc   # 식 1: GT 표준편차(=1) / 교차검증 예측 표준편차
    return P, Pc, bestA, best, (Ytr - my) / sy
def score(P, Gte, cat):
    C = corr_rows(P, Gte); n = len(cat)
    M = (cat[:, None] == cat[None, :]) & ~np.eye(n, dtype=bool)
    def tafc(C): return float(((np.diag(C)[:, None] > C) & M).sum() / M.sum())
    obs = tafc(C); null = []
    for _ in range(a.perm):
        pi = rng.permutation(n); null.append(tafc(C[pi]))   # 예측 줄을 섞음 (GT 열은 그대로)
    pv = (np.sum(np.array(null) >= obs) + 1) / (a.perm + 1)
    rank = np.array([(C[i] > C[i, i]).sum() for i in range(n)]); ident = float(1 - rank.mean() / (n - 1))
    catacc = float(np.mean([cat[int(np.argmax(C[i]))] == cat[i] for i in range(n)]))
    return {'tafc_same_cat': round(float(obs), 4), 'p': round(float(pv), 4), 'null_mean': round(float(np.mean(null)), 4), 'ident_pct': round(ident, 4), 'top1': int((rank == 0).sum()), 'cat_acc': round(catacc, 4)}
TE = [l.strip() for l in open(f'{a.ann}/core_test_list.txt') if l.strip()]
CAT_te = np.array([k.split('/')[0] for k in TE])
U0tr, U0te = [np.load(f'{D}/teacher/uni3d_{s}_s0.npz') for s in ('train', 'test')]; U1te = np.load(f'{D}/teacher/uni3d_test_s1.npz')
nrm = lambda E: E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
TG = {'uni3d': (nrm(U0tr['emb']), nrm(U0te['emb']), U0tr['ok'])}
d0 = np.load(f'{D}/feat/targets_dino0.npz'); TG['dino0'] = (d0['dino_train'].astype(np.float32), d0['dino_test'].astype(np.float32), None)
s6 = np.load(f'{D}/feat/targets_ss_pca64.npz'); TG['ss_pca64'] = (s6['pca_train'].astype(np.float32), s6['pca_test'].astype(np.float32), s6['ok_train'].astype(bool) if 'ok_train' in s6 else None)
assert list(U0te['name']) == TE
R = {'teacher_upper': {}}
# 교사 상한: seed 1 임베딩을 "예측"으로, seed 0 GT와 같은 범주 양자택일 (표준화는 train seed 0 통계)
_, g0 = z(TG['uni3d'][0], TG['uni3d'][1]); _, g1 = z(TG['uni3d'][0], nrm(U1te['emb']))
R['teacher_upper']['uni3d'] = score(g1, g0, CAT_te); print('교사 상한 uni3d', R['teacher_upper']['uni3d'], flush=True)
for sub in a.subs:
    F = np.load(f'{D}/feat/sub-000{sub}.npz'); assert [str(x) for x in F['name_te']] == TE or [str(x).split('/')[-1] for x in F['name_te']] == [k.split('/')[1] for k in TE]
    FEAT = {'trunk': (F['trunk_tr'], F['trunk_te']), 'sem': (F['sem_tr'], F['sem_te']), 'var': (F['var_tr'], F['var_te'])}
    FEAT['concat'] = tuple(np.concatenate([FEAT[k][i] for k in ('trunk', 'sem', 'var')], 1) for i in (0, 1))
    FEAT['ctx'] = (F['ctx_tr'], F['ctx_te'])
    for fn, (Xtr, Xte) in FEAT.items():
        Xtr, Xte = Xtr.astype(np.float32), Xte.astype(np.float32)
        for tn, (Ytr, Yte, mtr) in TG.items():
            t0 = time.time(); P, Pc, al, cvr, _ = ridge(Xtr, Ytr, Xte, mtr)
            ytr = Ytr[mtr] if mtr is not None else Ytr; my, sy = ytr.mean(0), ytr.std(0) + 1e-6; G = (Yte - my) / sy
            r = {'alpha': float(al), 'cv_r': round(float(cvr), 4), 'raw': score(P, G, CAT_te), 'corrected': score(Pc, G, CAT_te)}
            R[f's{sub}|{fn}|{tn}'] = r; print(f's{sub} {fn:6s} {tn:8s} α {al:.3g} cv_r {cvr:.3f} | 양자택일 {r["corrected"]["tafc_same_cat"]:.3f} p {r["corrected"]["p"]:.3f} · 식별 {r["corrected"]["ident_pct"]:.3f} · 범주 {r["corrected"]["cat_acc"]:.3f} | 보정 전 {r["raw"]["tafc_same_cat"]:.3f} ({time.time() - t0:.0f}초)', flush=True)
json.dump(R, open(a.out, 'w'), indent=1); print('G16_READOUT_DONE', flush=True)
