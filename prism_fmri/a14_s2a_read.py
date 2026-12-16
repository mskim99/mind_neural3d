# -*- coding: utf-8 -*-
# A14 S2a (총괄 인계 12-17, 사용자 확인 01:48): S1 모델에 넣을 fMRI 판독 무늬 값 — val 123 물체, 학습 없음 (판독기만 맞춤)
#  ⓐ 피질 판독 s₁ · s₂: 특징 = a22_read.py와 같음(프레임 2 ~ 7, 프레임마다 0 아닌 화소 표준화 후 평균, HCP-MMP 마스크 47,408 화소)
#     판독기 = 코사인 커널 릿지(train 평균 빼고 단위 길이), λ = 맞추는 몫 안 5겹 상관 최고 (a22_read.kr과 같은 격자)
#     맞추는 몫 = 그 피험자 core_train 중 val 123을 뺀 물체 → val 123 예측 (val 물체를 본 적 없음). 정답 = a9 전체 표준화 s₁ · s₂ (오라클 a와 같은 값)
#     척도 맞추기: 맞추는 몫의 5겹 교차검증 예측(OOF)의 평균 · 표준편차로 val 예측을 표준화 (val 정답 안 씀). 원값도 같이 저장
#  ⓑ Appearance 머리 2값 (Base P-10 체크포인트, 피험자 1만, 참고 — val은 Base 인코더가 본 물체): 머리 출력을 맞추는 몫의 머리 출력 평균 · 표준편차로 표준화
#  섞기: 같은 피험자 · 같은 GT 범주 안에서 판독값을 한 칸 돌림(자기 자신 없음, seed 0)
# 출력 <out>/a_<종류>.json {uid: [s₁, s₂]} (종류 = cx<sub>_true · cx<sub>_shuf · cx<sub>_raw · cx<sub>_rawshuf · head1_true · head1_shuf), <out>/read.json (판독 성능)
import os, sys, json, argparse, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'app_npz', 'val', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--subs', default='sub-0001,sub-0006,sub-0008'); p.add_argument('--head_sub', default='sub-0001')
a = p.parse_args(); dev = 'cuda'; os.makedirs(a.out, exist_ok=True)
uid = lambda k: str(k).split('/')[-1]
Z = np.load(a.app_npz); APP = {uid(k): Z['app'][i].astype(np.float64) for i, k in enumerate(Z['keys']) if Z['ok'][i]}
VAL = [l.strip() for l in open(a.val) if l.strip()]
TR = [l.strip() for l in open(os.path.join(a.data_root, 'annotations', 'core_train_list.txt')) if l.strip()]
CAT = {uid(k): k.split('/')[0] for k in TR}
AS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')
lab = torch.as_tensor(np.load(os.path.join(AS, 'mmp_256_regions.npy'))).long().flatten().to(dev); CMASK = lab > 0
FRAMES = list(range(2, 8)); LAMS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
def norm_in(x):
    m = (x != 0).to(x.dtype); n = m.sum((2, 3), keepdim=True).clamp_min(1); mu = (x * m).sum((2, 3), keepdim=True) / n
    sd = (((x - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6; return (x - mu) / sd * m
@torch.no_grad()
def cortex(sub, keys):
    out = []
    for i in range(0, len(keys), 16):
        x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys[i:i + 16]])).to(dev)
        out.append(norm_in(x).mean(1).flatten(1)[:, CMASK].half().cpu())
    return torch.cat(out)
def solve(K, T, lam): return torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(len(K), device=dev, dtype=torch.float64), T)
def kr(Xtr, Xte, y):   # a22_read.kr과 같은 식 (블록 하나)
    xtr = Xtr.float().to(dev); mu = xtr.mean(0, keepdim=True); xtr = F.normalize(xtr - mu, dim=-1); xte = F.normalize(Xte.float().to(dev) - mu, dim=-1)
    Ktr = (xtr @ xtr.t()).double(); Kte = (xte @ xtr.t()).double(); Tt = torch.as_tensor(y, device=dev, dtype=torch.float64)[:, None]
    n = len(Ktr); fold = torch.arange(n, device=dev) % 5; cv, OOF = [], []
    for lam in LAMS:
        P = torch.zeros_like(Tt)
        for f in range(5):
            a_, b_ = fold != f, fold == f; P[b_] = Ktr[b_][:, a_] @ solve(Ktr[a_][:, a_], Tt[a_], lam)
        Pn = P[:, 0].cpu().numpy(); cv.append(np.corrcoef(Pn, y)[0, 1]); OOF.append(Pn)
    b = int(np.argmax(cv)); return (Kte @ solve(Ktr, Tt, LAMS[b]))[:, 0].cpu().numpy(), OOF[b], LAMS[b], float(cv[b])
def rwithin(x, y, c):
    x, y = np.array(x, float), np.array(y, float)
    for q in set(c): m = np.array(c) == q; x[m] -= x[m].mean(); y[m] -= y[m].mean()
    return float(np.corrcoef(x, y)[0, 1])
def shuffle(vals, us, seed=0):   # 같은 범주 안 한 칸 돌림
    rg = np.random.default_rng(seed); out = {}; byc = {}
    for u in us: byc.setdefault(CAT[u], []).append(u)
    for c, l in byc.items():
        q = [l[i] for i in rg.permutation(len(l))]
        for i in range(len(q)): out[q[i]] = vals[q[(i + 1) % len(q)]] if len(q) > 1 else vals[q[i]]
    return out
dump = lambda nm, d: json.dump({u: [float(v[0]), float(v[1])] for u, v in d.items()}, open(f'{a.out}/a_{nm}.json', 'w'))
INFO = {}
for sub in a.subs.split(','):
    sn = sub[-1]; have = lambda k: os.path.exists(os.path.join(a.data_root, sub, 'npy_data', k + '.npy'))
    VK = [k for k in TR if uid(k) in set(VAL) and uid(k) in APP and have(k)]; FK = [k for k in TR if uid(k) not in set(VAL) and uid(k) in APP and have(k)]
    X = cortex(sub, FK + VK); Xf, Xv = X[:len(FK)], X[len(FK):]
    yf = np.array([APP[uid(k)] for k in FK]); vu = [uid(k) for k in VK]; yv = np.array([APP[u] for u in vu]); cv_ = [CAT[u] for u in vu]
    P = np.zeros((len(VK), 2)); PR = np.zeros((len(VK), 2)); info = {'n_fit': len(FK), 'n_val': len(VK)}
    for j in range(2):
        pv, oof, lam, cvr = kr(Xf, Xv, yf[:, j]); PR[:, j] = pv; P[:, j] = (pv - oof.mean()) / oof.std()
        info[f's{j + 1}'] = {'lam': lam, 'cv_r_fit': cvr, 'oof_mean': float(oof.mean()), 'oof_sd': float(oof.std()), 'val_r_all': float(np.corrcoef(pv, yv[:, j])[0, 1]), 'val_r_within': rwithin(pv, yv[:, j], cv_)}
    T = {u: P[i] for i, u in enumerate(vu)}; RW = {u: PR[i] for i, u in enumerate(vu)}
    dump(f'cx{sn}_true', T); dump(f'cx{sn}_shuf', shuffle(T, vu)); dump(f'cx{sn}_raw', RW); dump(f'cx{sn}_rawshuf', shuffle(RW, vu)); INFO[f'cx{sn}'] = info
    print(f'[cx{sn}] 맞춤 {len(FK)} · val {len(VK)} | s1 λ {info["s1"]["lam"]} cv {info["s1"]["cv_r_fit"]:.3f} val r {info["s1"]["val_r_all"]:.3f} (범주 안 {info["s1"]["val_r_within"]:.3f}) | s2 cv {info["s2"]["cv_r_fit"]:.3f} val r {info["s2"]["val_r_all"]:.3f} (범주 안 {info["s2"]["val_r_within"]:.3f})', flush=True)
    if sub == a.head_sub:   # ⓑ 머리 2값 (참고, 오염)
        from prism import build_from_ckpt
        ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); si = ck['subs'].index(sub); model = build_from_ckpt(ck, a.repo).cuda().eval(); H = []
        with torch.no_grad():
            for i in range(0, len(FK + VK), 8):
                ks = (FK + VK)[i:i + 8]; x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in ks])).cuda()
                with torch.autocast('cuda', dtype=torch.bfloat16): o = model(x, torch.tensor(FRAMES).expand(len(x), -1).cuda(), torch.full((len(x),), si, dtype=torch.long, device=dev))
                H.append(o['app'].float().cpu().numpy())
        H = np.concatenate(H); Hf, Hv = H[:len(FK)], H[len(FK):]; Hs = (Hv - Hf.mean(0)) / Hf.std(0)
        TH = {u: Hs[i] for i, u in enumerate(vu)}; dump('head1_true', TH); dump('head1_shuf', shuffle(TH, vu))
        INFO['head1'] = {f's{j + 1}': {'val_r_all': float(np.corrcoef(Hv[:, j], yv[:, j])[0, 1]), 'val_r_within': rwithin(Hv[:, j], yv[:, j], cv_), 'fit_r_all': float(np.corrcoef(Hf[:, j], yf[:, j])[0, 1])} for j in range(2)}
        print('[head1]', json.dumps(INFO['head1']), flush=True)
json.dump(INFO, open(f'{a.out}/read.json', 'w'), indent=1); print('A14_S2A_READ_DONE', flush=True)
