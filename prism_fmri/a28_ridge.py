# -*- coding: utf-8 -*-
# A28 (12-21 21:11 사용자 · 총괄): 생성에 넣을 Appearance 값 a = ViT 다음 토큰(feat_norm 뒤 = Temporal Stem 입력) 릿지 판독
#  4090 A31 · A29와 같은 방식: 입력 프레임 2 ~ 7, 프레임 평균, 토큰 펼침 [257 · 1024], 코사인 커널(train 평균 빼고 단위 길이) 릿지,
#  λ ∈ {0.003 … 3} × 대각 평균 = train 5겹(i % 5) 겹 밖 상관 최고, train 전체로 맞춰 평가 물체에 적용, 겹 밖 예측의 평균 · sd로 표준화
#  (a14_s3_read.kr · A29 a29_read.kr_gram과 같은 식). 정답 = prism_a9/app_target_global.npz app (자극 s₁ · s₂)
#  --eval_sub를 주면(새 피험자, A32): 그 사람 fMRI를 같은 모델(피험자 1 자리)에 넣어 같은 판독기로 예측 → 평가 입력 전체로 평균 0 · sd 1
# 출력 <out>/a_ridge.json {uid: [s₁, s₂]}, <out>/ridge_read.json
import os, sys, json, argparse, numpy as np, torch
import torch.nn.functional as F
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'prism', 'app_npz', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--sub', default='sub-0001'); p.add_argument('--eval_sub', default=''); p.add_argument('--eval_list', default=''); p.add_argument('--fit_exclude', default='')   # A43: 맞춤에서 뺄 uid 목록 (검증 물체의 a를 그 물체 없이 맞춘 판독기로)
p.add_argument('--bs', type=int, default=8); p.add_argument('--name', default='a_ridge')
p.add_argument('--feat', default='vit', choices=['vit', 'mixed'])   # vit = feat_norm 뒤(Temporal Stem 입력) · mixed = SV Encoder 출력 Mixed Features (A36, 사용자 12-22 01:03, 4090 A35 hook과 같은 자리)
a = p.parse_args(); sys.path.insert(0, a.prism); sys.path.insert(0, '.'); dev = 'cuda'; os.makedirs(a.out, exist_ok=True)
from prism import build_from_ckpt
uid = lambda k: str(k).split('/')[-1]
lst = lambda f: [l.strip() for l in open(f) if l.strip()]
Z = np.load(a.app_npz); APP = {uid(k): Z['app'][i].astype(np.float64) for i, k in enumerate(Z['keys']) if Z['ok'][i]}
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); SUBS = ck['subs']; FR = list(range(2, 8)); LAMS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
model = build_from_ckpt(ck, a.repo).cuda().eval(); assert model.feat_norm; si = SUBS.index(a.sub)
CAP = {}; model.temporal.register_forward_pre_hook(lambda m, args: CAP.__setitem__('vit', args[0].detach()))
model.shared.register_forward_hook(lambda m, i, o: CAP.__setitem__('mixed', o.detach()))
@torch.no_grad()
def feats(sub, keys):
    out = []
    for i in range(0, len(keys), a.bs):
        x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FR] for k in keys[i:i + a.bs]])).cuda(); B = len(x)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            model(x, torch.tensor(FR).expand(B, -1).cuda(), torch.full((B,), si, dtype=torch.long, device=dev))
        v = CAP[a.feat].float()
        if v.dim() == 4: v = v.mean(1)                          # [B, T, 257, D] → 프레임 평균
        else: v = v.reshape(B, len(FR), *v.shape[1:]).mean(1)
        out.append(v.flatten(1).half())
    return torch.cat(out)
have = lambda sub, k: os.path.exists(os.path.join(a.data_root, sub, 'npy_data', k + '.npy'))
AN = os.path.join(a.data_root, 'annotations')
TR = [k for k in lst(f'{AN}/core_train_list.txt') if have(a.sub, k) and uid(k) in APP]
if a.fit_exclude: _x = {uid(k) for k in lst(a.fit_exclude)}; TR = [k for k in TR if uid(k) not in _x]
if a.eval_sub: EV = [k for k in lst(a.eval_list) if have(a.eval_sub, k)]; esub = a.eval_sub
else: EV = [k for k in lst(a.eval_list or f'{AN}/core_test_list.txt') if have(a.sub, k)]; esub = a.sub
Xtr = feats(a.sub, TR); Xev = feats(esub, EV)
mu = Xtr.float().mean(0, keepdim=True)
xtr = F.normalize(Xtr.float() - mu, dim=-1); Ktr = (xtr @ xtr.t()).double(); del xtr
xev = F.normalize(Xev.float() - mu, dim=-1); Kev = (xev @ F.normalize(Xtr.float() - mu, dim=-1).t()).double(); del xev
def solve(K, T, lam): return torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(len(K), device=dev, dtype=torch.float64), T)
def rwithin(x, y, c):
    x, y = np.array(x, float), np.array(y, float); c = np.array(c)
    for q in set(c): m = c == q; x[m] -= x[m].mean(); y[m] -= y[m].mean()
    return float(np.corrcoef(x, y)[0, 1])
def sign(x, y, c):
    x, y = np.array(x, float), np.array(y, float); c = np.array(c)
    for q in set(c): m = c == q; x[m] -= x[m].mean(); y[m] -= y[m].mean()
    m = (x != 0) & (y != 0); return float((np.sign(x[m]) == np.sign(y[m])).mean())
yf = np.array([APP[uid(k)] for k in TR]); eu = [uid(k) for k in EV]; ec = [k.split('/')[0] for k in EV]
yt = np.array([APP[u] if u in APP else [np.nan, np.nan] for u in eu]); ok = ~np.isnan(yt[:, 0])
n = len(TR); fold = torch.arange(n, device=dev) % 5; P = np.zeros((len(EV), 2)); info = {'ckpt': a.ckpt, 'sub': a.sub, 'eval_sub': esub, 'n_fit': n, 'fit_exclude': a.fit_exclude, 'n_eval': len(EV), 'frames': FR, 'pool': 'token_flatten', 'feat': a.feat}
for j in range(2):
    Tt = torch.as_tensor(yf[:, j], device=dev, dtype=torch.float64)[:, None]; cv, OOF = [], []
    for lam in LAMS:
        Q = torch.zeros_like(Tt)
        for f in range(5):
            a_, b_ = fold != f, fold == f; Q[b_] = Ktr[b_][:, a_] @ solve(Ktr[a_][:, a_], Tt[a_], lam)
        q = Q[:, 0].cpu().numpy(); cv.append(np.corrcoef(q, yf[:, j])[0, 1]); OOF.append(q)
    b = int(np.argmax(cv)); pv = (Kev @ solve(Ktr, Tt, LAMS[b]))[:, 0].cpu().numpy(); oof = OOF[b]
    P[:, j] = (pv - pv.mean()) / pv.std() if a.eval_sub else (pv - oof.mean()) / oof.std()   # 본인: 겹 밖 예측으로 · 새 피험자: 평가 입력 전체로
    info[f's{j + 1}'] = {'lam': LAMS[b], 'cv_r_fit': float(cv[b]), 'oof_mean': float(oof.mean()), 'oof_sd': float(oof.std()), 'eval_raw_mean': float(pv.mean()), 'eval_raw_sd': float(pv.std())}
    if ok.sum() > 10: info[f's{j + 1}'].update({'r_all': float(np.corrcoef(pv[ok], yt[ok, j])[0, 1]), 'r_within_gt': rwithin(pv[ok], yt[ok, j], np.array(ec)[ok]), 'sign_within_gt': sign(pv[ok], yt[ok, j], np.array(ec)[ok]), 'n_ok': int(ok.sum())})
json.dump({u: [float(P[i, 0]), float(P[i, 1])] for i, u in enumerate(eu)}, open(f'{a.out}/{a.name}.json', 'w'))
json.dump(info, open(f'{a.out}/{a.name}_read.json', 'w'), indent=1)
print(f'A28_RIDGE[{a.feat}] {esub} 맞춤 {n} · 평가 {len(EV)} | ' + ' | '.join(f's{j} λ {info[f"s{j}"]["lam"]} cv {info[f"s{j}"]["cv_r_fit"]:.3f} 범주 안 {info[f"s{j}"].get("r_within_gt", float("nan")):.3f} 방향 {info[f"s{j}"].get("sign_within_gt", float("nan")):.3f}' for j in (1, 2)), flush=True)
