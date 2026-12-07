# P-8 추가 (12-07 총괄 14:58, 학습 없음): Bank가 실제로 읽게 될 "채널 나눈 뒤 patch 토큰"으로 ⑥ · ⑦ 다시 — 사용자 검토안 "Bank 입력을 Perceptive 256 → Semantic + Appearance 768"
#  특징 = Mixed Features [B, T, 257, D]를 splits로 나눈 채널(㉠ Semantic ㉡ Appearance ㉢ ㉠+㉡ ㉣ Perceptive), cls 토큰 빼고 프레임 평균 [256, C]
#    mean : 토큰 평균 [C]  /  flat : 펼침 [256 × C] (지금 Bank처럼, 단 학습된 Linear · BN 없음)  /  flatz : 펼침 + 채널별 표준화(그 피험자 train 토큰 평균 · 표준편차)
#  ⑥ test 104 → 같은 피험자 train 1,300 Pearson(P-6 _bank 식) 1등 · 5등 안 category 일치 / ⑦ ΔS 반분(category마다 반, seed 1, p8b_extra.py와 같음) 피험자 맞히기 · A-B 상관
#  ㉢ 온도 눈금: 1등 − 중앙값, τ 1 · 0.1 · 0.05 · 0.02에서 w 엔트로피 · 최댓값 · w 가중 category 일치 (P-6 A2 · A4 식)
# 사용 (MinD-3D++ venv, 실행 위치 $W/MinD-3D): python p8c_chan.py --ckpt <model_final_4090.pt> --out <폴더>
import os, sys, json, time, argparse, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser(); p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True); p.add_argument('--nperm', type=int, default=1000)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time()
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); AR = ck['args']; SUBS = ck['subs']; SYN = ck['classes']; FRAMES = list(range(2, 8)); DR = AR['data_root']
model = build_from_ckpt(ck, AR['repo']).cuda().eval(); assert not model.comp_sel; SP = list(model.splits); print('[P-8c] splits', SP, flush=True)
CAP = {}; model.shared.register_forward_hook(lambda m, i, o: CAP.__setitem__('mixed', o))
trn = [l.strip() for l in open(f'{DR}/annotations/core_train_list.txt') if l.strip()]; tst = [l.strip() for l in open(f'{DR}/annotations/core_test_list.txt') if l.strip()]
ctr = np.array([SYN.index(k.split('/')[0]) for k in trn]); cte = np.array([SYN.index(k.split('/')[0]) for k in tst])
g1 = np.random.default_rng(1); HA, HB = [], []
for c in range(13): ix = g1.permutation(np.where(ctr == c)[0]); HA += list(ix[: len(ix) // 2]); HB += list(ix[len(ix) // 2:])
HA, HB = np.array(sorted(HA)), np.array(sorted(HB)); iu = np.triu_indices(13)
o0 = np.cumsum([0] + SP); GR = {'S384': [(o0[0], o0[1])], 'A384': [(o0[1], o0[2])], 'SA768': [(o0[0], o0[2])], 'P256': [(o0[2], o0[3])]}
def feats(sub, ids):   # → {그룹: [N, 256, C] fp16 (GPU)}
    out = {k: [] for k in GR}; si = SUBS.index(sub)
    for i in range(0, len(ids), 16):
        x = torch.from_numpy(np.stack([np.load(f'{DR}/{sub}/npy_data/{k}.npy').astype(np.float32)[FRAMES] for k in ids[i:i + 16]])).cuda(); fi = torch.tensor(FRAMES).expand(len(x), -1).cuda()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): model(x, fi, torch.full((len(x),), si, dtype=torch.long, device='cuda'), bank_init=True)
        m = CAP['mixed'].float()[:, :, 1:].mean(1)                                   # [B, 256, D] (cls 빼고 프레임 평균)
        for k, rg in GR.items(): out[k].append(torch.cat([m[..., s:e] for s, e in rg], -1).half())
    return {k: torch.cat(v) for k, v in out.items()}
def cn(X): X = X.float(); X = X - X.mean(1, keepdim=True); return X / (X.norm(dim=1, keepdim=True) + 1e-12)
def blocks(M, cl):
    o = np.zeros((13, 13))
    for i in range(13):
        for j in range(i, 13):
            s = M[np.ix_(cl == i, cl == j)]; o[i, j] = (s.sum() - np.trace(s)) / max(s.size - min(s.shape), 1) if i == j else s.mean()
    return o[iu]
MODES = ['mean', 'flat', 'flatz']; R = {'subs': SUBS, 'splits': SP, 'chance': float(np.mean([(ctr == c).mean() for c in cte]))}; PK = {}; BL = {}; TAU = {}
for sub in SUBS:
    Ftr = feats(sub, trn); Fte = feats(sub, tst)
    for k in GR:
        for md in MODES:
            if md == 'mean': A_, B_ = Ftr[k].float().mean(1), Fte[k].float().mean(1)
            else:
                A_, B_ = Ftr[k].float(), Fte[k].float()
                if md == 'flatz': mu = A_.mean((0, 1)); sd = A_.std((0, 1)) + 1e-6; A_, B_ = (A_ - mu) / sd, (B_ - mu) / sd
                A_, B_ = A_.flatten(1), B_.flatten(1)
            qa, ua = cn(B_), cn(A_); r = (qa @ ua.T).cpu().numpy(); top = np.argsort(-r, 1)[:, :5]
            PK.setdefault(k, {}).setdefault(md, {'top1': [], 'top5': []}); PK[k][md]['top1'].append(float((ctr[top[:, 0]] == cte).mean())); PK[k][md]['top5'].append(float((ctr[top] == cte[:, None]).mean()))
            BL.setdefault(k, {}).setdefault(md, {'A': [], 'B': []})
            for h, ix in (('A', HA), ('B', HB)): u = ua[torch.from_numpy(ix).cuda()]; BL[k][md][h].append((u @ u.T).cpu().numpy())
            if k == 'SA768':
                rt = torch.from_numpy(r).double(); M = torch.from_numpy(ctr[None] == cte[:, None]).double(); d = {'max_minus_median': float((rt.max(1).values - rt.median(1).values).mean()), 'r_std': float(rt.std(1).mean())}
                for t in (1.0, 0.1, 0.05, 0.02):
                    w = torch.softmax(rt / t, 1); d[f'tau_{t}'] = {'w_ent': float(-(w * w.clamp_min(1e-300).log()).sum(1).mean()), 'w_max': float(w.max(1).values.mean()), 'w_cat': float((w * M).sum(1).mean())}
                TAU.setdefault(md, []).append(d)
            del A_, B_, qa, ua
    del Ftr, Fte; torch.cuda.empty_cache(); print(f'[P-8c] {sub} 끝 {time.time() - T0:.0f}s', flush=True)
rng = np.random.default_rng(0)
def ident(SA, SB):
    C = np.corrcoef(SA, SB)[:len(SA), len(SA):]; acc = (np.mean(C.argmax(1) == np.arange(len(SA))) + np.mean(C.argmax(0) == np.arange(len(SA)))) / 2
    return float(acc), float(np.mean(np.diag(C))), float(C[~np.eye(len(SA), dtype=bool)].mean())
R['pick'], R['peer'], R['tau'] = {}, {}, {}
for k in GR:
    R['pick'][k], R['peer'][k] = {}, {}
    for md in MODES:
        t1 = PK[k][md]['top1']; R['pick'][k][md] = {'top1': t1, 'top1_mean': float(np.mean(t1)), 'top1_over_chance': float(np.mean(t1) / R['chance']), 'top5': PK[k][md]['top5'], 'top5_mean': float(np.mean(PK[k][md]['top5']))}
        sumr = {}
        for h, ix in (('A', HA), ('B', HB)):
            S = np.stack(BL[k][md][h]); D = S - (S.sum(0, keepdims=True) - S) / (len(SUBS) - 1); sumr[h] = np.stack([blocks(D[i], ctr[ix]) for i in range(len(SUBS))])
        acc, same, diff = ident(sumr['A'], sumr['B']); nul = [ident(sumr['A'], sumr['B'][rng.permutation(len(SUBS))])[0] for _ in range(a.nperm)]
        R['peer'][k][md] = {'ident_acc': acc, 'p': float((1 + np.sum(np.array(nul) >= acc - 1e-12)) / (1 + a.nperm)), 'corr_same': same, 'corr_diff': diff}
        print(f'{k} {md}: ⑥ 1등 {np.mean(t1):.3f} ({np.mean(t1) / R["chance"]:.2f}배) 5등 안 {np.mean(PK[k][md]["top5"]):.3f} | ⑦ ΔS 맞히기 {acc:.3f} (p {R["peer"][k][md]["p"]:.4f}) 상관 {same:.3f} 대 {diff:.3f}', flush=True)
for md in MODES:
    T = TAU[md]; R['tau'][md] = {'max_minus_median': float(np.mean([d['max_minus_median'] for d in T])), 'r_std': float(np.mean([d['r_std'] for d in T])),
                                 **{f'tau_{t}': {m: float(np.mean([d[f'tau_{t}'][m] for d in T])) for m in ('w_ent', 'w_max', 'w_cat')} for t in (1.0, 0.1, 0.05, 0.02)}}
    print(f'㉢ 온도 {md}: 1등 − 중앙값 {R["tau"][md]["max_minus_median"]:.3f} | ' + ' | '.join(f'τ {t}: 엔트로피 {R["tau"][md][f"tau_{t}"]["w_ent"]:.2f} 최댓값 {R["tau"][md][f"tau_{t}"]["w_max"]:.4f} category {R["tau"][md][f"tau_{t}"]["w_cat"]:.3f}' for t in (1.0, 0.1, 0.05, 0.02)), flush=True)
json.dump(R, open(f'{a.out}/p8c_results.json', 'w'), indent=1, ensure_ascii=False); print(f'P8C_DONE {time.time() - T0:.0f}s', flush=True)
