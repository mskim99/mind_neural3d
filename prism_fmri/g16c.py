# G-16c (12-08 총괄 인계, 사용자 확인 20:41): 보조 3D 손실이 고정 특징 위에서는 학습되나 — 인코더 고정, 보조 머리만
#  특징 = 진단 0과 같은 인코더 몸통(G-13 trunk, 피험자 1, 고정 ViT 프레임 · 토큰 평균 1,024), 교사 = Uni3D-L GT 임베딩(seed 0)
#  머리 = G-16 1단계와 같음: LayerNorm → Linear 1,024 → GELU → Linear 1,024. 손실 = (1 − cos) + 대칭 InfoNCE(τ 학습, 처음 0.07)
#  채점 = 진단 0과 같은 같은 범주 양자택일: 예측 · GT를 train GT 통계(물체마다 L2 정규화 → 차원 표준화)로 표준화, 가운데 맞춘 cos, 같은 category 다른 test 물체와 모든 쌍
#  설정 여러 개(아래 CFG)를 차례로, train만으로 학습(test로 고르지 않음, 끝 step 값)
import sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
FE, TT, TE, O = sys.argv[1:5]; dev = 'cuda'; T0 = time.time()
f = np.load(FE); Utr, Ute = np.load(TT), np.load(TE)
ntr = [str(x) for x in f['name_tr']]; nte = [str(x) for x in f['name_te']]
assert [str(x) for x in Utr['name']] == ntr and [str(x) for x in Ute['name']] == nte
ok = Utr['ok'].astype(bool); Xtr0, Xte0 = f['trunk_tr'][ok].astype(np.float32), f['trunk_te'].astype(np.float32)
nrm = lambda E: E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
Ytr_raw, Yte_raw = Utr['emb'][ok].astype(np.float32), Ute['emb'].astype(np.float32)
cat = np.array([k.split('/')[0] for k in nte]); n = len(cat); M = (cat[:, None] == cat[None]) & ~np.eye(n, dtype=bool)
gm, gs = nrm(Ytr_raw).mean(0), nrm(Ytr_raw).std(0) + 1e-6; G = (nrm(Yte_raw) - gm) / gs
def tafc(P):   # P: 예측 [n, 1024] (정규화 전) → 진단 0과 같은 표준화 · 채점
    Z = (nrm(P) - gm) / gs; A = Z - Z.mean(1, keepdims=True); B = G - G.mean(1, keepdims=True)
    C = (A / np.linalg.norm(A, axis=1, keepdims=True)) @ (B / np.linalg.norm(B, axis=1, keepdims=True)).T
    return float(((np.diag(C)[:, None] > C) & M).sum() / M.sum())
CFG = [   # 이름, 특징 표준화, 교사 정규화, lr, τ 학습 여부(τ 처음), 배치, 손실(cos · nce), step
    ('A_1단계그대로', False, False, 1e-4, (True, 0.07), 14, (1, 1), 3000),
    ('B_특징표준화', True, False, 1e-4, (True, 0.07), 14, (1, 1), 3000),
    ('C_교사정규화', True, True, 1e-4, (True, 0.07), 14, (1, 1), 3000),
    ('D_lr1e-3', True, True, 1e-3, (True, 0.07), 14, (1, 1), 3000),
    ('E_배치128', True, True, 1e-3, (True, 0.07), 128, (1, 1), 3000),
    ('F_tau고정0.1', True, True, 1e-3, (False, 0.1), 128, (1, 1), 3000),
    ('G_cos만', True, True, 1e-3, (True, 0.07), 128, (1, 0), 3000),
    ('H_nce만', True, True, 1e-3, (True, 0.07), 128, (0, 1), 3000),
    ('I_1단계설정_배치128', False, False, 1e-4, (True, 0.07), 128, (1, 1), 3000)]
R = {}
for name, fstd, tnorm, lr, (tl, t0), bs, (wc, wn), steps in CFG:
    torch.manual_seed(0); rng = np.random.default_rng(0)
    if fstd: m, s = Xtr0.mean(0), Xtr0.std(0) + 1e-6; Xtr, Xte = (Xtr0 - m) / s, (Xte0 - m) / s
    else: Xtr, Xte = Xtr0, Xte0
    Ytr = nrm(Ytr_raw) if tnorm else Ytr_raw
    X = torch.from_numpy(Xtr).to(dev); Y = torch.from_numpy(Ytr).to(dev); Xt = torch.from_numpy(Xte).to(dev)
    H = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024)).to(dev); logT = nn.Parameter(torch.tensor(float(np.log(t0)), device=dev), requires_grad=tl)
    opt = torch.optim.AdamW(list(H.parameters()) + ([logT] if tl else []), lr=lr, weight_decay=0.01); hist = []
    for st in range(1, steps + 1):
        b = torch.from_numpy(rng.choice(len(X), bs, replace=False)).to(dev); e = F.normalize(H(X[b]), dim=-1); t = F.normalize(Y[b], dim=-1)
        cosl = (1 - (e * t).sum(-1)).mean(); lg = e @ t.t() / logT.exp().clamp_min(0.01); y = torch.arange(bs, device=dev)
        nce = (F.cross_entropy(lg, y) + F.cross_entropy(lg.t(), y)) / 2; L = wc * cosl + wn * nce; opt.zero_grad(); L.backward(); opt.step()
        if st % 100 == 0: hist.append((st, float(cosl), float(nce), float((lg.argmax(-1) == y).float().mean())))
    H.eval()
    with torch.no_grad(): P = H(Xt).cpu().numpy(); Ptr = H(X).cpu().numpy()
    last = np.mean(np.array([h[1:] for h in hist[-5:]]), 0)
    r = {'feat_std': fstd, 'teacher_norm': tnorm, 'lr': lr, 'tau_learn': tl, 'tau_end': round(float(logT.exp()), 4), 'bs': bs, 'loss_w': [wc, wn], 'steps': steps,
         'start': [round(x, 4) for x in hist[0][1:]], 'end': [round(float(x), 4) for x in last], 'nce_chance': round(float(np.log(bs)), 3),
         'test_tafc': round(tafc(P), 4), 'train_tafc_fit': None, 'test_cos_mean': round(float((nrm(P) * nrm(Yte_raw)).sum(1).mean()), 4)}
    R[name] = r; print(f'{name}: 처음 cos {r["start"][0]:.3f} nce {r["start"][1]:.3f} → 끝 cos {r["end"][0]:.3f} nce {r["end"][1]:.3f} (우연 {r["nce_chance"]}) acc {r["end"][2]:.3f} · τ {r["tau_end"]} | test 같은 범주 양자택일 {r["test_tafc"]:.3f} · test cos {r["test_cos_mean"]:.3f} | {time.time() - T0:.0f}s', flush=True)
json.dump(R, open(O, 'w'), indent=1, ensure_ascii=False); print('G16C_DONE', flush=True)
