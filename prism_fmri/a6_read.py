# -*- coding: utf-8 -*-
# A-6 (12-03, 사용자 확인 11:00): 닮은 학습 물체 고르기용 저수준 묘사값 ⓑ와 fMRI 선형 읽기 ⓑ′ — 학습 없음 (v9_read.py와 같은 입력 · 커널 릿지 · λ 고르기)
#  묘사값 (자극 영상 10프레임 평균, category 평균을 빼지 않음, 차원마다 train 평균 · 표준편차로 표준화):
#    tex_ob 12 (대역 3 × 방향 4 log 에너지 = 세부의 양 · 저 대 고 band, v9_feat) · hbmap8_avg 64 (고주파 위치 지도, v9_feat2) · mask8_avg 64 (시간 평균 mask, v9_feat)
#    · tex4 48 (높이 칸 4 × 12대역 = 높이 칸별 고주파, A-1 stim.npz)  → 188차원
#  읽기: 입력 enc(최종 Ours 7명 모델 고정 인코더 출력, v9_read.py와 같음) → 차원마다 커널 릿지(λ = train 5겹 상관 최대) → test 예측
#  가중 = 그 λ의 train 5겹 상관 (음수는 0)
# 출력: <out>/a6_desc.npz — keys_tr, keys_te, names(차원 이름), Dtr [1300,188], Dte [104,188] (정답, 표준화), 그리고 피험자마다 pred_<s> [104,188] · w_<s> [188]
import os, sys, json, time, argparse, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'v9', 'v9b', 'a1', 'subs', 'out'): p.add_argument('--' + k, required=True)
a = p.parse_args(); dev = 'cuda'; t0 = time.time(); os.makedirs(a.out, exist_ok=True)
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]
Z9, ZB, ZA = np.load(a.v9), np.load(a.v9b), np.load(a.a1)
KI = [{str(k): i for i, k in enumerate(z['keys'])} for z in (Z9, ZB, ZA)]
ok = set(KI[0]) & set(KI[1]) & set(KI[2]); TR = [k for k in lst('train') if k in ok]; TE = [k for k in lst('test') if k in ok]
def desc(ks):
    g = lambda z, K, n: z[n][[K[k] for k in ks]].reshape(len(ks), -1).astype(np.float64)
    t4 = ZA['tex4'][[KI[2][k] for k in ks]].astype(np.float64); wt = ZA['whole_tex'][[KI[2][k] for k in ks]].astype(np.float64)[:, None]
    t4 = np.where(np.isnan(t4), wt, t4).reshape(len(ks), -1)   # 12-03: 빈 높이 칸(34개 물체)은 NaN → 그 물체 전체 12대역 값으로 채움 (A-1 색 칸과 같은 규칙)
    return np.concatenate([g(Z9, KI[0], 'tex_ob'), g(ZB, KI[1], 'hbmap8_avg'), g(Z9, KI[0], 'mask8_avg'), t4], 1)
NAMES = [f'tex{i}' for i in range(12)] + [f'hb8_{i}' for i in range(64)] + [f'mask8_{i}' for i in range(64)] + [f'tex4_{i // 12}_{i % 12}' for i in range(48)]
Xtr, Xte = desc(TR), desc(TE); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9; Dtr, Dte = (Xtr - mu) / sd, (Xte - mu) / sd
assert Dtr.shape[1] == len(NAMES), (Dtr.shape, len(NAMES))
print(f'train {len(TR)} · test {len(TE)} · 묘사값 {Dtr.shape[1]}차원', flush=True)
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval(); ENC = model.encode_frames
def raw(s, keys): return torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, s, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys]))
@torch.no_grad()
def feats(s, keys, si):
    o = []
    for i in range(0, len(keys), 32):
        x = raw(s, keys[i:i + 32]).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16): o.append(ENC(x, torch.full((len(x),), si, dtype=torch.long, device=dev)).float().mean(1).flatten(1).half())
    return torch.cat(o)
def solve(K, T, lam): return torch.linalg.solve(K.double() + lam * K.diagonal().mean().double() * torch.eye(len(K), device=dev, dtype=torch.float64), T.double())
LAMS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
def colcorr(P, T):
    P = P - P.mean(0); T = T - T.mean(0); return (P * T).sum(0) / (np.sqrt((P ** 2).sum(0) * (T ** 2).sum(0)) + 1e-12)
def fit(Ktr, Kte, T):
    n = len(Ktr); fold = torch.arange(n, device=dev) % 5; Tt = torch.as_tensor(T, device=dev); NF = T.shape[1]; cv = np.zeros((len(LAMS), NF))
    for li, lam in enumerate(LAMS):
        P = torch.zeros_like(Tt, dtype=torch.float64)
        for f in range(5):
            a_, b_ = fold != f, fold == f; P[b_] = Ktr[b_][:, a_].double() @ solve(Ktr[a_][:, a_], Tt[a_], lam)
        cv[li] = colcorr(P.cpu().numpy(), T)
    best = cv.argmax(0); out = np.zeros((len(Kte), NF))
    for li in sorted(set(best)):
        W = solve(Ktr, Tt, LAMS[li]); P = (Kte.double() @ W).cpu().numpy(); out[:, best == li] = P[:, best == li]
    return out, cv.max(0)
SV = dict(keys_tr=np.array(TR), keys_te=np.array(TE), names=np.array(NAMES), Dtr=Dtr.astype(np.float32), Dte=Dte.astype(np.float32)); R = {}
for s in a.subs.split(','):
    si = SUBS.index(s) if s in SUBS else 0; ftr, fte = feats(s, TR, si).float(), feats(s, TE, si).float()
    m = ftr.mean(0, keepdim=True); xtr = F.normalize(ftr - m, dim=-1); xte = F.normalize(fte - m, dim=-1)
    P, cvr = fit(xtr @ xtr.t(), xte @ xtr.t(), Dtr); r = colcorr(P, Dte)
    SV[f'pred_{s}'] = P.astype(np.float32); SV[f'w_{s}'] = np.clip(cvr, 0, None).astype(np.float32)
    R[s] = {'cv_r_mean': round(float(cvr.mean()), 4), 'test_r_mean': round(float(r.mean()), 4), 'by_block_test_r': {b: round(float(r[i:j].mean()), 4) for b, i, j in (('tex', 0, 12), ('hb8', 12, 76), ('mask8', 76, 140), ('tex4', 140, 188))}}
    print(f'[{s}] {time.time() - t0:.0f}s | {R[s]}', flush=True); torch.cuda.empty_cache()
np.savez(f'{a.out}/a6_desc.npz', **SV); json.dump(R, open(f'{a.out}/a6_read.json', 'w'), indent=1)
print('A6_READ_DONE', f'{time.time() - t0:.0f}s', flush=True)
