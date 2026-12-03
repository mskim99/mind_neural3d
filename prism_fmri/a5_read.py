# -*- coding: utf-8 -*-
# A-5 (12-03, 사용자 확인 10:50): 외형 단어(CLIP 판정)가 category와 별개로 fMRI에서 읽히나 — 학습 없음, v9_read.py와 같은 입력 · 커널 릿지 · λ 고르기
#  정답: 단어 묶음마다 a5_clip.json의 argmax 단어. 남길 단어 · 묶음은 train 물체 수로만 정함(돌리기 전 고정):
#    단어: train 물체 ≥ MIN_TR(30)  /  묶음: 남은 단어 ≥ 2이고, train에서 "자기 category의 최빈 단어와 다른 물체" 비율 ≥ 0.10 (아니면 category와 같은 정보 → 뺌)
#  읽기 (묶음마다 남은 단어의 물체만): one-hot에서 정답 category의 train 평균을 뺀 값(차원마다 train 표준편차로 나눔) → 커널 릿지 (λ = train 5겹)
#    → test 예측 단어 = 예측 벡터의 argmax (category 몫을 뺀 공간) → 균형 정확도(단어별 재현율 평균, 찍기 = 1 / 단어 수)
#    p = test에서 같은 category 안에서만 정답 단어를 섞은 순열 검정 (10,000번, 한쪽)
#  고주파 겹침: hf = 질감 12대역(v9_feat tex_ob)의 category 뺀 PCA PC1(= 세부의 양, v9_read.py와 같은 식). 대조 읽기 "고주파 뺌" = 정답에서 hf의 선형 몫(train으로 맞춤)을 뺀 것
#  입력: enc(최종 Ours 7명 모델 고정 인코더 출력, 4번은 인코더 피험자 자리 0) · cortex(피질 전체 원 신호) — v9_read.py와 같음
# 출력: <out>/read.json, <out>/labels.json (단어 · 묶음 표, hf 상관)
import os, sys, json, time, argparse, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'clip', 'v9', 'subs', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--nperm', type=int, default=10000); p.add_argument('--inputs', default='enc,cortex'); p.add_argument('--min_tr', type=int, default=30)
p.add_argument('--labels_only', type=int, default=0)
a = p.parse_args(); dev = 'cuda'; t0 = time.time(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0)
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]
cat = lambda k: k.split('/')[0]
CJ = json.load(open(a.clip)); WORDS = CJ['words']; OBJ = CJ['obj']
Z9 = np.load(a.v9); K9 = {str(k): i for i, k in enumerate(Z9['keys'])}
TR = [k for k in lst('train') if k in OBJ and k in K9]; TE = [k for k in lst('test') if k in OBJ and k in K9]; CL = sorted({cat(k) for k in TR})
# hf = 질감 PC1 (v9_read.py ①과 같은 식: category 평균 뺀 train으로 PCA, train 표준편차로 나눔)
_t = Z9['tex_ob'].astype(np.float64); _ttr = _t[[K9[k] for k in TR]]
_cm = {c: _ttr[[i for i, k in enumerate(TR) if cat(k) == c]].mean(0) for c in CL}
_rt = _ttr - np.stack([_cm[cat(k)] for k in TR]); _sdt = _rt.std(0); _, _S, _Vt = np.linalg.svd(_rt / _sdt, full_matrices=False)
HF = lambda ks: ((_t[[K9[k] for k in ks]] - np.stack([_cm[cat(k)] for k in ks])) / _sdt) @ _Vt[0]
if float(np.corrcoef(HF(TR), _rt.mean(1))[0, 1]) < 0: _Vt[0] = -_Vt[0]                   # PC1 부호: 대역 에너지가 큰 쪽(세부 많음) = +
print('질감 PC1 설명 분산', round(float(_S[0] ** 2 / (_S ** 2).sum()), 3), flush=True)

# ① 단어 표 (train으로만 거름)
LB = {'n_train': len(TR), 'n_test': len(TE), 'min_tr': a.min_tr, 'groups': {}}; GR = {}
for g, W in WORDS.items():
    lab = {k: W[int(np.argmax(OBJ[k][g]))] for k in TR + TE}
    ntr = {w: sum(lab[k] == w for k in TR) for w in W}; nte = {w: sum(lab[k] == w for k in TE) for w in W}
    keep = [w for w in W if ntr[w] >= a.min_tr]
    trk = [k for k in TR if lab[k] in keep]; tek = [k for k in TE if lab[k] in keep]
    percat = {}; off = 0
    for c in CL:
        ks = [k for k in trk if cat(k) == c]
        if not ks: continue
        cnt = {w: sum(lab[k] == w for k in ks) for w in keep}; mx = max(cnt.values()); off += len(ks) - mx; percat[c] = cnt
    split = off / max(len(trk), 1)
    ok = len(keep) >= 2 and split >= 0.10
    # 고주파와 겹침 (train + test, 남은 물체): 단어 one-hot(category 뺀 값) ↔ hf 상관
    allk = trk + tek; h = HF(allk); hfr = {}
    for w in keep:
        y = np.array([lab[k] == w for k in allk], float); cmw = {c: y[[i for i, k in enumerate(allk) if cat(k) == c]].mean() for c in CL if any(cat(k) == c for k in allk)}
        yr = y - np.array([cmw[cat(k)] for k in allk]); hfr[w] = round(float(np.corrcoef(yr, h)[0, 1]), 4) if yr.std() > 0 else None
    LB['groups'][g] = {'n_train': ntr, 'n_test': nte, 'keep': keep, 'within_split': round(split, 4), 'used': bool(ok), 'per_cat_train': percat,
                       'n_train_used': len(trk), 'n_test_used': len(tek), 'r_word_hf': hfr}
    if ok: GR[g] = dict(keep=keep, trk=trk, tek=tek, lab=lab)
    print(f'묶음 {g}: train {ntr} · test {nte} → 남김 {keep} · category 안 갈림 {split:.3f} · {"사용" if ok else "뺌"} · 단어↔hf {hfr}', flush=True)
json.dump(LB, open(f'{a.out}/labels.json', 'w'), ensure_ascii=False, indent=1)
if a.labels_only: print('A5_LABELS_DONE', flush=True); sys.exit()

# ② 읽기 — v9_read.py와 같은 특징 · 커널 · λ 고르기
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval(); ENC = model.encode_frames
lab_ = torch.as_tensor(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'mmp_256_regions.npy'))).long().flatten().to(dev); MC = lab_ > 0
def norm_in(x):
    m = (x != 0).to(x.dtype); n = m.sum((2, 3), keepdim=True).clamp_min(1); mu = (x * m).sum((2, 3), keepdim=True) / n
    sd = (((x - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6; return (x - mu) / sd * m
def raw(s, keys): return torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, s, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys]))
INP = a.inputs.split(',')
@torch.no_grad()
def feats(s, keys, si):
    o = {k: [] for k in INP}
    for i in range(0, len(keys), 32):
        x = raw(s, keys[i:i + 32]).to(dev)
        if 'enc' in o:
            with torch.autocast('cuda', dtype=torch.bfloat16): o['enc'].append(ENC(x, torch.full((len(x),), si, dtype=torch.long, device=dev)).float().mean(1).flatten(1).half())
        if 'cortex' in o: o['cortex'].append(norm_in(x).mean(1).flatten(1)[:, MC].half())
    return {k: torch.cat(v) for k, v in o.items()}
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
    return out
def balacc(pred, y, K): return float(np.mean([(pred[y == j] == j).mean() for j in range(K) if (y == j).any()]))
PREP = {}
for g, d in GR.items():
    K = len(d['keep']); Ytr = np.eye(K)[[d['keep'].index(d['lab'][k]) for k in d['trk']]]; yte = np.array([d['keep'].index(d['lab'][k]) for k in d['tek']])
    cm = {c: Ytr[[i for i, k in enumerate(d['trk']) if cat(k) == c]].mean(0) for c in CL if any(cat(k) == c for k in d['trk'])}
    Rtr = Ytr - np.stack([cm[cat(k)] for k in d['trk']]); sd = Rtr.std(0) + 1e-9
    h = HF(d['trk'])[:, None]; hm = h.mean(); b = ((Rtr - Rtr.mean(0)) * (h - hm)).sum(0) / ((h - hm) ** 2).sum()          # 정답의 hf 선형 몫 (train)
    cats = np.array([cat(k) for k in d['tek']]); grp = [np.where(cats == c)[0] for c in sorted(set(cats))]
    perm = np.tile(yte, (a.nperm, 1))
    for gi in grp:
        if len(gi) > 1: perm[:, gi] = yte[gi][np.argsort(rng.random((a.nperm, len(gi))), 1)]
    PREP[g] = dict(K=K, T={'raw': Rtr / sd, 'nohf': (Rtr - (h - hm) * b) / sd}, yte=yte, perm=perm, trk=d['trk'], tek=d['tek'])
R = {'labels': LB, 'subs': {}}
for s in a.subs.split(','):
    si = SUBS.index(s) if s in SUBS else 0; allk = sorted(set(k for v in PREP.values() for k in v['trk'] + v['tek'])); ix = {k: i for i, k in enumerate(allk)}
    fa = feats(s, allk, si); r = {}
    for kind in INP:
        r[kind] = {}
        for g, v in PREP.items():
            itr = torch.tensor([ix[k] for k in v['trk']], device=dev); ite = torch.tensor([ix[k] for k in v['tek']], device=dev)
            xtr = fa[kind][itr].float(); mu = xtr.mean(0, keepdim=True); xtr = F.normalize(xtr - mu, dim=-1); xte = F.normalize(fa[kind][ite].float() - mu, dim=-1)
            Ktr, Kte = xtr @ xtr.t(), xte @ xtr.t(); r[kind][g] = {}
            for tn, T in v['T'].items():
                P = fit(Ktr, Kte, T); pred = P.argmax(1); ba = balacc(pred, v['yte'], v['K'])
                null = np.array([balacc(pred, pp, v['K']) for pp in v['perm']])
                r[kind][g][tn] = {'balacc': round(ba, 4), 'chance': round(1 / v['K'], 4), 'p': round(float(((null >= ba - 1e-12).sum() + 1) / (a.nperm + 1)), 5),
                                  'null_mean': round(float(null.mean()), 4), 'n_test': len(v['yte'])}
            del Ktr, Kte
    R['subs'][s] = r; del fa; torch.cuda.empty_cache()
    print(f'[{s}] {time.time() - t0:.0f}s | ' + ' | '.join(f'{k} {g} ' + ' '.join(f'{tn} {x["balacc"]:.3f}(p {x["p"]:.4f})' for tn, x in r[k][g].items()) for k in r for g in r[k]), flush=True)
    json.dump(R, open(f'{a.out}/read.json', 'w'), ensure_ascii=False, indent=1)
print('A5_READ_DONE', a.out, f'{time.time() - t0:.0f}s', flush=True)
