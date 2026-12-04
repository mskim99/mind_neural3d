# -*- coding: utf-8 -*-
# A-10b (12-04, 사용자 확인 18:47): A-10 ①의 외형 종류를 **피질 원 신호**에서 읽기 — 학습 없음, A-5 · V-9와 같은 입력 전처리 · 커널 릿지 · λ 고르기
#  입력 (V-9 v9_read.py와 같은 전처리: 프레임 2 ~ 7 각각 피질 마스크 안 표준화 → 프레임 평균, mmp_256_regions):
#    cortex = 피질 전체 / v1v4 = V1 · V2 · V3 · V4 (V-9와 같음) / hivis = 그 밖의 시각 영역(Glasser 2016 시각 피질 묶음 중 V1 ~ V4 밖 22개:
#    배측 V3A · V3B · V6 · V6A · V7 · IPS1, 복측 V8 · VVC · PIT · FFC · VMV1 ~ 3, MT+ MT · MST · FST · V3CD · LO1 ~ 3 · V4t · PH, 양반구)
#  정답: 종류 one-hot (category 몫 **안 뺌**, A-10 ①과 같은 기준선으로 비교) — 라벨 세트 L1 · L1s · L2 · L3 · L4 (A-10 a10_labels.npz) + Lmag(L1s 자홍색 대 나머지)
#    + 참고 CAT(category 13종 one-hot: 입력이 category를 얼마나 담는지)
#  머리: 커널 릿지 (코사인 커널, λ ∈ A-5 LAMS를 train 5겹 열별 상관으로 고름) → test 예측 = argmax (raw)
#    보정판 (bal, 참고): train 5겹 밖 예측(고른 λ)으로 종류별 점수의 평균 · 표준편차를 잡아 test 점수를 표준화한 뒤 argmax
# 출력: <out>/pred_<sub>.npz (name_te · <입력>_<세트>_raw / _bal argmax, lam) · <out>/a10b_log.json
import os, sys, json, time, argparse, numpy as np, torch
import torch.nn.functional as F
p = argparse.ArgumentParser()
for k in ('data_root', 'labels', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--subs', default='sub-0001,sub-0002,sub-0003,sub-0005,sub-0006,sub-0007,sub-0008,sub-0004'); p.add_argument('--inputs', default='cortex,v1v4,hivis')
a = p.parse_args(); dev = 'cuda'; t0 = time.time(); os.makedirs(a.out, exist_ok=True)
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]
AS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')
lab = torch.as_tensor(np.load(os.path.join(AS, 'mmp_256_regions.npy'))).long().flatten().to(dev)
NAME = {int(k): v for k, v in json.load(open(os.path.join(AS, 'mmp_256_regions.json'), encoding='utf-8')).items()}
HIV = {'V3A', 'V3B', 'V6', 'V6A', 'V7', 'IPS1', 'V8', 'VVC', 'PIT', 'FFC', 'VMV1', 'VMV2', 'VMV3', 'MT', 'MST', 'FST', 'V3CD', 'LO1', 'LO2', 'LO3', 'V4t', 'PH'}
sel = lambda names: torch.isin(lab, torch.tensor([r for r, n in NAME.items() if n.split('_', 1)[-1] in names], device=dev))
MASK = {'cortex': lab > 0, 'v1v4': sel({'V1', 'V2', 'V3', 'V4'}), 'hivis': sel(HIV)}
print('A10B_MASK', {k: int(v.sum()) for k, v in MASK.items()}, flush=True)
LB = np.load(a.labels); LK = {str(k): i for i, k in enumerate(LB['keys'])}
TR = lst('train'); TE = lst('test'); CATS = sorted({k.split('/')[0] for k in TR})
SETS = {s: np.array([int(LB[s][LK[k]]) for k in TR + TE]) for s in ('L1', 'L1s', 'L2', 'L3', 'L4')}
SETS['Lmag'] = (SETS['L1s'] == 2).astype(int); SETS['CAT'] = np.array([CATS.index(k.split('/')[0]) for k in TR + TE])
def norm_in(x):
    m = (x != 0).to(x.dtype); n = m.sum((2, 3), keepdim=True).clamp_min(1); mu = (x * m).sum((2, 3), keepdim=True) / n
    sd = (((x - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6; return (x - mu) / sd * m
FRAMES = list(range(2, 8))
@torch.no_grad()
def feats(s, keys):
    o = {k: [] for k in a.inputs.split(',')}
    for i in range(0, len(keys), 32):
        x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, s, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys[i:i + 32]])).to(dev)
        r = norm_in(x).mean(1).flatten(1)
        for k in o: o[k].append(r[:, MASK[k]].half())
    return {k: torch.cat(v) for k, v in o.items()}
def solve(K, T, lam): return torch.linalg.solve(K.double() + lam * K.diagonal().mean().double() * torch.eye(len(K), device=dev, dtype=torch.float64), T.double())
LAMS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
def colcorr(P, T):
    P = P - P.mean(0); T = T - T.mean(0); return (P * T).sum(0) / (np.sqrt((P ** 2).sum(0) * (T ** 2).sum(0)) + 1e-12)
def fit(Ktr, Kte, T):   # A-5 fit + 고른 λ의 train 5겹 밖 예측도 돌려줌
    n = len(Ktr); fold = torch.arange(n, device=dev) % 5; Tt = torch.as_tensor(T, device=dev); NF = T.shape[1]; cv = np.zeros((len(LAMS), NF)); OOF = []
    for li, lam in enumerate(LAMS):
        P = torch.zeros_like(Tt, dtype=torch.float64)
        for f in range(5):
            a_, b_ = fold != f, fold == f; P[b_] = Ktr[b_][:, a_].double() @ solve(Ktr[a_][:, a_], Tt[a_], lam)
        Pn = P.cpu().numpy(); cv[li] = colcorr(Pn, T); OOF.append(Pn)
    best = cv.argmax(0); out = np.zeros((len(Kte), NF)); oof = np.zeros((n, NF))
    for li in sorted(set(best)):
        W = solve(Ktr, Tt, LAMS[li]); P = (Kte.double() @ W).cpu().numpy(); out[:, best == li] = P[:, best == li]; oof[:, best == li] = OOF[li][:, best == li]
    return out, oof, [LAMS[i] for i in best]
LOG = {}
for s in a.subs.split(','):
    d = os.path.join(a.data_root, s, 'npy_data')
    trk = [k for k in TR if os.path.exists(os.path.join(d, k + '.npy'))]; tek = [k for k in TE if os.path.exists(os.path.join(d, k + '.npy'))]
    if len(tek) < len(TE): print(f'A10B_SKIP {s} test {len(tek)}/{len(TE)}', flush=True); continue
    fa = feats(s, trk + tek); ntr = len(trk); itr = np.array([TR.index(k) for k in trk]); R = {'name_te': np.array(tek)}; LOG[s] = {'n_train': ntr}
    for kind, X in fa.items():
        xtr = X[:ntr].float(); mu = xtr.mean(0, keepdim=True); xtr = F.normalize(xtr - mu, dim=-1); xte = F.normalize(X[ntr:].float() - mu, dim=-1)
        Ktr, Kte = xtr @ xtr.t(), xte @ xtr.t()
        for st, y in SETS.items():
            ytr = y[:len(TR)][itr]; m = ytr >= 0; K = int(y.max()) + 1
            T = np.eye(K)[np.clip(ytr, 0, None)]; T[~m] = 0
            mi = torch.as_tensor(np.where(m)[0], device=dev)
            P, oof, lams = fit(Ktr[mi][:, mi], Kte[:, mi], T[m])
            mu_, sd_ = oof.mean(0), oof.std(0) + 1e-9
            R[f'{kind}_{st}_raw'] = P.argmax(1); R[f'{kind}_{st}_bal'] = ((P - mu_) / sd_).argmax(1)
            LOG[s][f'{kind}_{st}'] = {'K': K, 'lam': lams, 'train_oof_acc': round(float((oof.argmax(1) == ytr[m]).mean()), 3)}
        del Ktr, Kte; torch.cuda.empty_cache()
    np.savez(f'{a.out}/pred_{s}.npz', **R); del fa; torch.cuda.empty_cache()
    print(f'A10B_SUB {time.strftime("%H:%M:%S")} {s} {time.time() - t0:.0f}s | ' + ' '.join(f'{k}:{v["train_oof_acc"]}' for k, v in LOG[s].items() if k != 'n_train' and k.endswith(('_L3', '_CAT'))), flush=True)
    json.dump(LOG, open(f'{a.out}/a10b_log.json', 'w'), ensure_ascii=False, indent=1)
print('A10B_READ_DONE', f'{time.time() - t0:.0f}s', flush=True)
