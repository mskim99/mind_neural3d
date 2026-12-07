# P-8 (12-07 총괄 인계, 사용자 확인 14:43): 세 갈래 특징(Semantic sem · Appearance 입력 var · Perceptive perc · 피험자 코드 zb · 셋 이어 붙임)에 각각 무엇이 들어 있나 — 선형 읽기만 (학습 · 생성 없음)
#  입력: 최종 인코더(S-3 7명) 추론 기록 components.npz — train 1,300(prism_g9/infer_train) · test 104(prism_p8/infer_test), 피험자 1 · 2 · 3 · 5 · 6 · 7 · 8
#  읽기 = 릿지(닫힌 식, 특징은 피험자별 train 평균 · 표준편차로 표준화), 정칙화 세기는 train 안 5겹 교차검증으로만 고름. sklearn 없음(numpy)
#  ① category 13: 릿지 분류(one-hot), train → test 정확도 / ② 같은 물체(피험자 사이, test 104): (가) 표준화만 · 상관 1등 (나) train으로 맞춘 릿지 정렬 a → b 뒤 상관 1등, 42 순서쌍 평균
#  ③ 자극 저수준(v5_feat: band_hi 세밀함 · L_mean 밝기 · area 실루엣 크기): 릿지 회귀 train → test 상관, 전체 · category 안(test 정답 category 평균 뺌)
#  ④ 피험자 7: 7명 train 합쳐 릿지 분류 → 7명 test / ⑤ 회차(실행 기록 CSV shape_<피험자>_<회차>.csv, 1 ~ 32, 두 번 나온 물체는 처음 회차) 분류 · 전체 제시 순서 회귀(피험자 안)
#  순열 검정 1,000번: ① ④ ⑤ = test 라벨 섞기, ② = 짝 섞기(쌍마다), ③ = test 값 섞기(category 안은 category 안에서). 7명 평균의 p는 피험자마다 같은 순열 수를 따로 섞어 평균
# 사용 (MinD-3D++ venv, CPU): python p8_linear_read.py --train <prism_g9/infer_train> --test <prism_p8/infer_test> --v5 <v5_feat.npz> --ann <annotations> --out <폴더>
import os, csv, glob, json, time, argparse, numpy as np
p = argparse.ArgumentParser()
for k in ('train', 'test', 'v5', 'ann', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--nperm', type=int, default=1000); p.add_argument('--seed', type=int, default=0)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time(); rng = np.random.default_rng(a.seed)
SUBS = ['sub-0001', 'sub-0002', 'sub-0003', 'sub-0005', 'sub-0006', 'sub-0007', 'sub-0008']; LAM = [10.0 ** e for e in range(-1, 6)]
FEATS = ['sem', 'var', 'perc', 'zb', 'cat3']
def load(d, s):
    z = np.load(f'{d}/{s}_keep/components.npz'); o = {k: z[k].astype(np.float64) for k in ('sem', 'var', 'perc', 'zb')}
    o['cat3'] = np.concatenate([o['sem'], o['var'], o['perc']], 1); o['name'] = [str(x) for x in z['name']]; o['cls'] = z['cls'].astype(int); return o
TR = {s: load(a.train, s) for s in SUBS}; TE = {s: load(a.test, s) for s in SUBS}
for s in SUBS: assert TR[s]['name'] == TR[SUBS[0]]['name'] and TE[s]['name'] == TE[SUBS[0]]['name'], '피험자 사이 물체 순서 다름'
NTR, NTE = TR[SUBS[0]]['name'], TE[SUBS[0]]['name']; ctr, cte = TR[SUBS[0]]['cls'], TE[SUBS[0]]['cls']
print(f'[P-8] train {len(NTR)} · test {len(NTE)} · 특징 ' + ' · '.join(f'{f} {TR[SUBS[0]][f].shape[1]}' for f in FEATS), flush=True)
def zs(Xtr, Xte): m = Xtr.mean(0); sd = Xtr.std(0) + 1e-8; return (Xtr - m) / sd, (Xte - m) / sd
def ridge_fit(X, Y, lam):   # 가운데 맞춘 X · Y로 W, 절편은 평균
    mx, my = X.mean(0), Y.mean(0); U, S, Vt = np.linalg.svd(X - mx, full_matrices=False)
    W = Vt.T @ ((S / (S ** 2 + lam))[:, None] * (U.T @ (Y - my))); return lambda Z: (Z - mx) @ W + my
def cv_lam(X, Y, score, k=5):   # score(pred, true) 클수록 좋음
    idx = np.random.default_rng(0).permutation(len(X)); fo = np.array_split(idx, k); sc = np.zeros(len(LAM))
    for f in fo:   # 겹마다 SVD 한 번, λ는 그 위에서 모두
        t = np.setdiff1d(idx, f); mx, my = X[t].mean(0), Y[t].mean(0); U, S, Vt = np.linalg.svd(X[t] - mx, full_matrices=False); UY = U.T @ (Y[t] - my); Xf = (X[f] - mx) @ Vt.T
        for li, lam in enumerate(LAM): sc[li] += score(Xf @ ((S / (S ** 2 + lam))[:, None] * UY) + my, Y[f])
    return LAM[int(np.argmax(sc))]
acc_sc = lambda P, Y: float((P.argmax(1) == Y.argmax(1)).mean())
def r_sc(P, Y): return float(np.nan_to_num(np.mean([np.corrcoef(P[:, j], Y[:, j])[0, 1] for j in range(Y.shape[1])]), nan=-1.0))
def neg_mse(P, Y): return -float(((P - Y) ** 2).mean())
def onehot(y, k): o = np.zeros((len(y), k)); o[np.arange(len(y)), y] = 1; return o
def classify(Xtr, ytr, Xte, k):
    Y = onehot(ytr, k); lam = cv_lam(Xtr, Y, acc_sc); return ridge_fit(Xtr, Y, lam)(Xte).argmax(1), lam
def perm_p(obs, null): return float((1 + np.sum(np.asarray(null) >= obs - 1e-12)) / (1 + len(null)))
R = {'subs': SUBS, 'feats': FEATS, 'lam_grid': LAM}

# ① category
R['cat'] = {}
for f in FEATS:
    acc, nul, lams = [], np.zeros((a.nperm, len(SUBS))), []
    for i, s in enumerate(SUBS):
        Xtr, Xte = zs(TR[s][f], TE[s][f]); pr, lam = classify(Xtr, ctr, Xte, 13); acc.append(float((pr == cte).mean())); lams.append(lam)
        nul[:, i] = [(pr == rng.permutation(cte)).mean() for _ in range(a.nperm)]
    R['cat'][f] = {'acc': acc, 'mean': float(np.mean(acc)), 'p': perm_p(np.mean(acc), nul.mean(1)), 'chance': 1 / 13, 'lam': lams}
    print(f'① category {f}: {np.mean(acc):.3f} ({min(acc):.3f} ~ {max(acc):.3f}) p {R["cat"][f]["p"]:.4f} | {time.time() - T0:.0f}s', flush=True)

# ② 같은 물체 찾기 (피험자 사이)
def corr_mat(A, B):
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    return (A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)) @ (B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)).T
R['match'] = {}
for f in FEATS:
    out = {}
    for mode in ('z', 'align'):
        accs, argm = {}, []
        for sa in SUBS:
            Ztr_a, Zte_a = zs(TR[sa][f], TE[sa][f])
            for sb in SUBS:
                if sa == sb: continue
                Ztr_b, Zte_b = zs(TR[sb][f], TE[sb][f])
                if mode == 'z': P = Zte_a
                else: lam = cv_lam(Ztr_a, Ztr_b, neg_mse, k=3); P = ridge_fit(Ztr_a, Ztr_b, lam)(Zte_a)
                m = corr_mat(P, Zte_b).argmax(1); argm.append(m); accs[f'{sa[-1]}>{sb[-1]}'] = float((m == np.arange(len(m))).mean())
        nul = [np.mean([(m == rng.permutation(len(m))).mean() for m in argm]) for _ in range(a.nperm)]
        per_sub = {s: float(np.mean([v for k, v in accs.items() if k.startswith(s[-1] + '>') or k.endswith('>' + s[-1])])) for s in SUBS}
        out[mode] = {'mean': float(np.mean(list(accs.values()))), 'min': float(min(accs.values())), 'max': float(max(accs.values())), 'p': perm_p(np.mean(list(accs.values())), nul),
                     'chance': 1 / len(NTE), 'per_pair': accs, 'per_sub': per_sub}
        print(f'② 같은 물체 {f} {mode}: {out[mode]["mean"]:.4f} ({out[mode]["min"]:.3f} ~ {out[mode]["max"]:.3f}) p {out[mode]["p"]:.4f} | {time.time() - T0:.0f}s', flush=True)
    R['match'][f] = out

# ③ 자극 저수준
Z5 = np.load(a.v5); K5 = {str(k): i for i, k in enumerate(Z5['keys'])}; NM = [str(x) for x in Z5['names']]
LOW = {'band_hi': '세밀함(고주파 에너지)', 'L_mean': '밝기(평균 L)', 'area': '실루엣 크기(면적)'}
Ytr = np.array([[Z5['feat'][K5[k], NM.index(t)] for t in LOW] for k in NTR], np.float64); Yte = np.array([[Z5['feat'][K5[k], NM.index(t)] for t in LOW] for k in NTE], np.float64)
def wcat(v, c): v = v.copy(); [v.__setitem__(c == u, v[c == u] - v[c == u].mean()) for u in np.unique(c)]; return v
def perm_wcat(v, c, g): v = v.copy(); [v.__setitem__(np.where(c == u)[0], g.permutation(v[c == u])) for u in np.unique(c)]; return v
R['low'] = {}
for f in FEATS:
    out = {}
    for j, t in enumerate(LOW):
        rr, rw, n1, n2 = [], [], np.zeros((a.nperm, len(SUBS))), np.zeros((a.nperm, len(SUBS)))
        for i, s in enumerate(SUBS):
            Xtr, Xte = zs(TR[s][f], TE[s][f]); y = Ytr[:, j:j + 1]; lam = cv_lam(Xtr, y, r_sc); pr = ridge_fit(Xtr, y, lam)(Xte)[:, 0]; yt = Yte[:, j]
            rr.append(float(np.corrcoef(pr, yt)[0, 1])); pw, yw = wcat(pr, cte), wcat(yt, cte); rw.append(float(np.corrcoef(pw, yw)[0, 1]))
            n1[:, i] = [np.corrcoef(pr, rng.permutation(yt))[0, 1] for _ in range(a.nperm)]; n2[:, i] = [np.corrcoef(pw, perm_wcat(yw, cte, rng))[0, 1] for _ in range(a.nperm)]
        out[t] = {'r': rr, 'r_mean': float(np.mean(rr)), 'p': perm_p(np.mean(rr), n1.mean(1)), 'r_wcat': rw, 'r_wcat_mean': float(np.mean(rw)), 'p_wcat': perm_p(np.mean(rw), n2.mean(1))}
        print(f'③ {t} {f}: r {np.mean(rr):.3f} (p {out[t]["p"]:.4f}) · category 안 {np.mean(rw):.3f} (p {out[t]["p_wcat"]:.4f}) | {time.time() - T0:.0f}s', flush=True)
    R['low'][f] = out

# ④ 피험자
R['subj'] = {}
for f in FEATS:
    Xtr = np.concatenate([TR[s][f] for s in SUBS]); Xte = np.concatenate([TE[s][f] for s in SUBS]); m, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    ytr = np.repeat(np.arange(len(SUBS)), len(NTR)); yte = np.repeat(np.arange(len(SUBS)), len(NTE))
    pr, lam = classify((Xtr - m) / sd, ytr, (Xte - m) / sd, len(SUBS)); acc = float((pr == yte).mean())
    nul = [(pr == rng.permutation(yte)).mean() for _ in range(a.nperm)]
    R['subj'][f] = {'acc': acc, 'p': perm_p(acc, nul), 'chance': 1 / len(SUBS), 'per_sub': [float((pr[yte == i] == i).mean()) for i in range(len(SUBS))], 'lam': lam}
    print(f'④ 피험자 {f}: {acc:.3f} p {R["subj"][f]["p"]:.4f} | {time.time() - T0:.0f}s', flush=True)

# ⑤ 회차 · 제시 순서 (실행 기록)
RUN, ORD = {}, {}
for s in SUBS:
    occ = {}
    for fn in glob.glob(f'{a.ann}/sub_{s[-4:]}_beh/shape_*_*.csv'):
        run = int(os.path.basename(fn)[:-4].split('_')[-1])
        for i, r in enumerate(csv.DictReader(open(fn))):
            pth = r.get('stim_path', '') or ''
            if pth.endswith('.mp4'): k = pth.split('stimuli/')[1][:-4]; occ.setdefault(k, []).append((run, i))
    RUN[s] = {k: min(v)[0] for k, v in occ.items()}; ORD[s] = {k: min(v)[0] * 1000 + min(v)[1] for k, v in occ.items()}
    assert all(k in RUN[s] for k in NTR + NTE), f'{s} 실행 기록에 없는 물체'
R['run'], R['order'] = {}, {}
for f in FEATS:
    acc, nul, rr, nr = [], np.zeros((a.nperm, len(SUBS))), [], np.zeros((a.nperm, len(SUBS)))
    for i, s in enumerate(SUBS):
        Xtr, Xte = zs(TR[s][f], TE[s][f]); rtr = np.array([RUN[s][k] - 1 for k in NTR]); rte = np.array([RUN[s][k] - 1 for k in NTE])
        pr, _ = classify(Xtr, rtr, Xte, 32); acc.append(float((pr == rte).mean())); nul[:, i] = [(pr == rng.permutation(rte)).mean() for _ in range(a.nperm)]
        otr = np.array([ORD[s][k] for k in NTR], np.float64)[:, None]; ote = np.array([ORD[s][k] for k in NTE], np.float64)
        lam = cv_lam(Xtr, otr, r_sc); po = ridge_fit(Xtr, otr, lam)(Xte)[:, 0]; rr.append(float(np.corrcoef(po, ote)[0, 1])); nr[:, i] = [np.corrcoef(po, rng.permutation(ote))[0, 1] for _ in range(a.nperm)]
    R['run'][f] = {'acc': acc, 'mean': float(np.mean(acc)), 'p': perm_p(np.mean(acc), nul.mean(1)), 'chance': 1 / 32}
    R['order'][f] = {'r': rr, 'mean': float(np.mean(rr)), 'p': perm_p(np.mean(rr), nr.mean(1))}
    print(f'⑤ 회차 {f}: {np.mean(acc):.3f} p {R["run"][f]["p"]:.4f} · 순서 r {np.mean(rr):.3f} p {R["order"][f]["p"]:.4f} | {time.time() - T0:.0f}s', flush=True)
R['run_note'] = {'test_per_run': {s: [int(sum(RUN[s][k] == r for k in NTE)) for r in range(1, 33)] for s in SUBS}}
json.dump(R, open(f'{a.out}/p8_results.json', 'w'), indent=1, ensure_ascii=False)
print(f'P8_DONE {time.time() - T0:.0f}s', flush=True)
