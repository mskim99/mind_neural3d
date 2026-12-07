# P-8 ⑥ · ⑦ (12-07 총괄 14:50 추가, 사용자 14:48 "Perceptive에 256만 넣지 말고 전체를 넣어야 하나"): 학습 없는 읽기
#  ⑥ 기준 물체 고르기를 갈래별 특징으로: test 입력마다 같은 피험자 train 1,300개와 Pearson 점수(P-6 _bank와 같은 식: 벡터마다 평균 빼고 정규화 → 내적)
#     1등 · 5등 안 기준 물체 category 일치율 (우연 = 기준 물체 category 비율 1/13). 원 특징 그대로 · 피험자별 표준화 뒤 두 가지
#  ⑦ Peer Contrast가 뜻 있는 값인가: train 1,300을 고정 seed로 반 A · B(650 · 650, category마다 반씩)로 나눔
#     반마다 피험자별 물체 쌍 유사도 S_s(Pearson) → ΔS_s = S_s − 다른 6명 평균 → 요약 = category 쌍 블록 평균(13 × 13 위 삼각 + 대각 = 91차원)
#     A 요약으로 B 요약 중 같은 피험자 찾기(상관 1등, A→B · B→A 평균, 우연 1/7) + 같은 피험자 A-B 상관 대 다른 피험자 A-B 상관. 참고: ΔS 대신 S_s 그대로
#     순열 1,000번 = B 쪽 피험자 이름 섞기
# 사용 (MinD-3D++ venv, CPU): python p8b_extra.py --train <prism_g9/infer_train> --test <prism_p8/infer_test> --out <폴더>
import os, json, time, argparse, numpy as np
p = argparse.ArgumentParser()
for k in ('train', 'test', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--nperm', type=int, default=1000)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time(); rng = np.random.default_rng(0)
SUBS = ['sub-0001', 'sub-0002', 'sub-0003', 'sub-0005', 'sub-0006', 'sub-0007', 'sub-0008']; FEATS = ['sem', 'var', 'perc', 'zb', 'cat3']
def load(d, s):
    z = np.load(f'{d}/{s}_keep/components.npz'); o = {k: z[k].astype(np.float64) for k in ('sem', 'var', 'perc', 'zb')}
    o['cat3'] = np.concatenate([o['sem'], o['var'], o['perc']], 1); o['cls'] = z['cls'].astype(int); return o
TR = {s: load(a.train, s) for s in SUBS}; TE = {s: load(a.test, s) for s in SUBS}; ctr, cte = TR[SUBS[0]]['cls'], TE[SUBS[0]]['cls']
cn = lambda X: (lambda Y: Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12))(X - X.mean(1, keepdims=True))
def zs(Xtr, Xte): m = Xtr.mean(0); sd = Xtr.std(0) + 1e-8; return (Xtr - m) / sd, (Xte - m) / sd
R = {'subs': SUBS, 'chance6': float(np.mean([(ctr == c).mean() for c in cte]))}
# ⑥
R['pick'] = {}
for f in FEATS:
    out = {}
    for mode in ('raw', 'z'):
        t1, t5 = [], []
        for s in SUBS:
            Xtr, Xte = (TR[s][f], TE[s][f]) if mode == 'raw' else zs(TR[s][f], TE[s][f])
            r = cn(Xte) @ cn(Xtr).T; top = np.argsort(-r, 1)[:, :5]
            t1.append(float((ctr[top[:, 0]] == cte).mean())); t5.append(float((ctr[top] == cte[:, None]).mean()))
        out[mode] = {'top1': t1, 'top1_mean': float(np.mean(t1)), 'top5': t5, 'top5_mean': float(np.mean(t5)), 'top1_over_chance': float(np.mean(t1) / R['chance6'])}
        print(f'⑥ {f} {mode}: 1등 {np.mean(t1):.3f} ({np.mean(t1) / R["chance6"]:.2f}배) · 5등 안 {np.mean(t5):.3f}', flush=True)
    R['pick'][f] = out
# ⑦
g = np.random.default_rng(1); A_, B_ = [], []
for c in range(13):
    ix = g.permutation(np.where(ctr == c)[0]); A_ += list(ix[: len(ix) // 2]); B_ += list(ix[len(ix) // 2:])
A_, B_ = np.array(sorted(A_)), np.array(sorted(B_)); iu = np.triu_indices(13)
def blocks(M, cl):   # category 쌍 블록 평균 (대각 블록은 자기 자신 쌍 뺌)
    out = np.zeros((13, 13))
    for i in range(13):
        for j in range(i, 13):
            sub = M[np.ix_(cl == i, cl == j)]
            out[i, j] = (sub.sum() - np.trace(sub)) / max(sub.size - min(sub.shape), 1) if i == j else sub.mean()
    return out[iu]
def ident(SA, SB):   # SA, SB [S, 91] → 1등 정확도(A→B, B→A 평균), 같은 피험자 상관, 다른 피험자 상관
    C = np.corrcoef(SA, SB)[:len(SA), len(SA):]; acc = (np.mean(C.argmax(1) == np.arange(len(SA))) + np.mean(C.argmax(0) == np.arange(len(SA)))) / 2
    return float(acc), float(np.mean(np.diag(C))), float(C[~np.eye(len(SA), dtype=bool)].mean()), C
R['peer'] = {}
for f in FEATS:
    out = {}
    for half, idx in (('A', A_), ('B', B_)):
        S = np.stack([cn(TR[s][f][idx]) @ cn(TR[s][f][idx]).T for s in SUBS])                # [7, n, n]
        D = S - (S.sum(0, keepdims=True) - S) / (len(SUBS) - 1)                              # ΔS_s
        out[half] = {'S': np.stack([blocks(S[i], ctr[idx]) for i in range(len(SUBS))]), 'D': np.stack([blocks(D[i], ctr[idx]) for i in range(len(SUBS))]),
                     'D_absmean': [float(np.abs(D[i][np.triu_indices(len(idx), 1)]).mean()) for i in range(len(SUBS))], 'S_absmean': [float(np.abs(S[i][np.triu_indices(len(idx), 1)]).mean()) for i in range(len(SUBS))]}
    res = {}
    for kind in ('D', 'S'):
        acc, same, diff, C = ident(out['A'][kind], out['B'][kind])
        nul = [ident(out['A'][kind], out['B'][kind][pp])[0] for pp in (rng.permutation(len(SUBS)) for _ in range(a.nperm))]
        res[kind] = {'ident_acc': acc, 'p': float((1 + np.sum(np.array(nul) >= acc - 1e-12)) / (1 + a.nperm)), 'corr_same': same, 'corr_diff': diff, 'C': C.round(4).tolist()}
        print(f'⑦ {f} {"ΔS" if kind == "D" else "S"}: 피험자 맞히기 {acc:.3f} (우연 {1 / len(SUBS):.3f}, p {res[kind]["p"]:.4f}) · 같은 피험자 A-B 상관 {same:.3f} 대 다른 {diff:.3f}', flush=True)
    res['D_absmean'] = out['A']['D_absmean']; res['S_absmean'] = out['A']['S_absmean']; R['peer'][f] = res
R['peer_split'] = {'A': len(A_), 'B': len(B_), 'how': 'category마다 반씩, seed 1'}
json.dump(R, open(f'{a.out}/p8b_results.json', 'w'), indent=1, ensure_ascii=False)
print(f'P8B_DONE {time.time() - T0:.0f}s', flush=True)
