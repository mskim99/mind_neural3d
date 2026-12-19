# -*- coding: utf-8 -*-
# A14 S3 1단계 (총괄 인계 12-18, 사용자 14:59): test 104에 넣을 피질 판독 a — a14_s2a_read.py와 같은 특징 · 판독기 · 표준화, 맞추는 몫만 train 전체(val 포함)
#  판독기 = 코사인 커널 릿지, λ = train 안 5겹 상관 최고. 표준화 = train 5겹 OOF 예측의 평균 · 표준편차 (test 정답 안 씀)
#  섞기 = 같은 피험자 · 같은 예측 범주(Base 문장 prism_s3/s<k>/prompt_text.json) 안에서 한 칸 돌림(seed 0) — test 정답 범주 안 씀
#  test 정답(자극 s₁ · s₂)은 판독 성능 기록(read.json)에만 씀
# 출력 <out>/a_cx<k>_true.json · a_cx<k>_shuf.json {uid: [s₁, s₂]}, <out>/read.json
import os, sys, json, argparse, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
p = argparse.ArgumentParser()
for k in ('data_root', 'app_npz', 'test_list', 'prompt_root', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--subs', default='sub-0001,sub-0006,sub-0008')
a = p.parse_args(); dev = 'cuda'; os.makedirs(a.out, exist_ok=True)
uid = lambda k: str(k).split('/')[-1]
Z = np.load(a.app_npz); APP = {uid(k): Z['app'][i].astype(np.float64) for i, k in enumerate(Z['keys']) if Z['ok'][i]}
TE = [l.strip() for l in open(a.test_list) if l.strip()]
TR = [l.strip() for l in open(os.path.join(a.data_root, 'annotations', 'core_train_list.txt')) if l.strip()]
CAT = {uid(k): k.split('/')[0] for k in TR + TE}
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
def shuffle(vals, us, PC, seed=0):   # 같은 예측 범주 안 한 칸 돌림
    rg = np.random.default_rng(seed); out = {}; byc = {}
    for u in us: byc.setdefault(PC[u], []).append(u)
    for c, l in byc.items():
        q = [l[i] for i in rg.permutation(len(l))]
        for i in range(len(q)): out[q[i]] = vals[q[(i + 1) % len(q)]] if len(q) > 1 else vals[q[i]]
    return out
dump = lambda nm, d: json.dump({u: [float(v[0]), float(v[1])] for u, v in d.items()}, open(f'{a.out}/a_{nm}.json', 'w'))
INFO = {}
for sub in a.subs.split(','):
    sn = sub[-1]; have = lambda k: os.path.exists(os.path.join(a.data_root, sub, 'npy_data', k + '.npy'))
    PC = json.load(open(f'{a.prompt_root}/s{sn}/prompt_text.json', encoding='utf-8'))
    FK = [k for k in TR if uid(k) in APP and have(k)]; TK = [k for k in TE if have(k) and uid(k) in PC]
    X = cortex(sub, FK + TK); Xf, Xt = X[:len(FK)], X[len(FK):]
    yf = np.array([APP[uid(k)] for k in FK]); tu = [uid(k) for k in TK]
    P = np.zeros((len(TK), 2)); info = {'n_fit': len(FK), 'n_test': len(TK)}
    yt = np.array([APP[u] for u in tu]) if all(u in APP for u in tu) else None; ct = [CAT[u] for u in tu]
    for j in range(2):
        pv, oof, lam, cvr = kr(Xf, Xt, yf[:, j]); P[:, j] = (pv - oof.mean()) / oof.std()
        info[f's{j + 1}'] = {'lam': lam, 'cv_r_fit': cvr, 'oof_mean': float(oof.mean()), 'oof_sd': float(oof.std())}
        if yt is not None: info[f's{j + 1}'].update({'test_r_all': float(np.corrcoef(pv, yt[:, j])[0, 1]), 'test_r_within_gt': rwithin(pv, yt[:, j], ct)})
    T = {u: P[i] for i, u in enumerate(tu)}; pc = {u: PC[u] for u in tu}
    dump(f'cx{sn}_true', T); dump(f'cx{sn}_shuf', shuffle(T, tu, pc)); INFO[f'cx{sn}'] = info
    dump(f'cx{sn}_mean', {u: np.zeros(2) for u in tu})   # 12-19 A19 Appearance 끔: train 평균 a = OOF 표준화 기준 train 평균 = 0 (상수)
    print(f'[cx{sn}] 맞춤 {len(FK)} · test {len(TK)} | ' + ' | '.join(f's{j} λ {info[f"s{j}"]["lam"]} cv {info[f"s{j}"]["cv_r_fit"]:.3f} test r {info[f"s{j}"].get("test_r_all", float("nan")):.3f} (GT 범주 안 {info[f"s{j}"].get("test_r_within_gt", float("nan")):.3f})' for j in (1, 2)), flush=True)
json.dump(INFO, open(f'{a.out}/read.json', 'w'), indent=1); print('A14_S3_READ_DONE', flush=True)
