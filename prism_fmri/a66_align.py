# -*- coding: utf-8 -*-
# A66 (총괄 인계 12-24, 사용자 확인 12:08): 새 피험자를 학습 피험자 k 각각에 맞춘 뒤(a54_align.py P2와 같은 식, 대상만 k) 조건 토큰을 평균
#   k마다: 원천 = k를 뺀 나머지 학습 피험자(+ 1명 모델이면 --srcs), λ = 물체 5겹 겹 밖 cos 최고, 프레임 평균만 바꿈 → k의 feat_norm · Semantic → 공유 Decoder
#   생성 입력 = k별 조건 토큰의 단순 평균. category = k별 sem_clip · prototypes 점수 평균의 argmax
#   ViT(얼림)는 학습 피험자가 모두 같은 가중치라 피험자별 특징은 한 번만 뽑음 (아래 assert)
#  --mode own: 피험자 1 본인 토큰(보정 없음, 저장본 대조용) / dump: 단위마다 평균 토큰 + components + 점수
import os, sys, json, argparse, time, numpy as np, torch
import torch.nn.functional as F
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'prism', 'out', 'enc'): p.add_argument('--' + k, required=True)
p.add_argument('--mode', choices=['own', 'dump'], required=True); p.add_argument('--targets', default='')   # 비면 체크포인트의 학습 피험자 전부
p.add_argument('--srcs', default='sub-0001,sub-0002,sub-0003,sub-0005,sub-0006,sub-0007,sub-0008'); p.add_argument('--units', default=''); p.add_argument('--bs', type=int, default=8)
a = p.parse_args(); sys.path.insert(0, a.prism); sys.path.insert(0, '.'); dev = 'cuda'; os.makedirs(a.out, exist_ok=True); t0 = time.time()
from prism import build_from_ckpt
torch.manual_seed(0); uid = lambda k: str(k).split('/')[-1]; cat = lambda k: k.split('/')[0]; lst = lambda f: [l.strip() for l in open(f) if l.strip()]
AN = os.path.join(a.data_root, 'annotations'); FR = list(range(2, 8))
def log(s): print(f'[{time.time() - t0:6.0f}s] {s}', flush=True)
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); SUBS = ck['subs']; SYN = [str(c) for c in ck['classes']]; AR = ck['args']
assert AR['front'] == 'none' and int(AR['holdout'] or 0) == 0 and len(set(ck['enc_paths'])) == 1 and os.path.basename(ck['enc_paths'][0]) == os.path.basename(a.enc) and not any(k.startswith('encoders') for k in ck['model'])
ck['enc_paths'] = [a.enc] * len(ck['enc_paths']); model = build_from_ckpt(ck, a.repo).cuda().eval(); assert model.feat_norm and model.front == 'none'
TG = a.targets.split(',') if a.targets else list(SUBS); SRC = a.srcs.split(','); assert set(TG) <= set(SUBS) and set(TG) <= set(SRC); log(f'ckpt {a.ckpt} step {ck.get("step")} | 대상 {TG} | 자료 {SRC}')
HOOK = {'fn': None}; ENC0 = model.encode_frames
def enc_hk(x, sb):
    o = ENC0(x, sb)
    return HOOK['fn'](o.float()).to(o.dtype) if HOOK['fn'] is not None else o
model.encode_frames = enc_hk
have = lambda sub, k: os.path.exists(os.path.join(a.data_root, sub, 'npy_data', k + '.npy'))
load = lambda sub, ks: torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FR] for k in ks])).cuda()
sid = lambda B, i: torch.full((B,), i, dtype=torch.long, device=dev)
@torch.no_grad()
def feats(sub, keys):   # ViT 출력의 프레임 평균 [n, 257·D] half, 평균 [T, 257, D]
    fl, acc = [], None
    for i in range(0, len(keys), a.bs):
        x = load(sub, keys[i:i + a.bs])
        with torch.autocast('cuda', dtype=torch.bfloat16): L_ = ENC0(x, sid(len(x), 0))
        L_ = L_.float(); fl.append(L_.mean(1).flatten(1).half()); acc = L_.sum(0) if acc is None else acc + L_.sum(0)
    return torch.cat(fl), acc / len(keys)
@torch.no_grad()
def tokens(sub, keys, si, fn=None):
    HOOK['fn'] = fn; T, S = [], []
    for i in range(0, len(keys), a.bs):
        ks = keys[i:i + a.bs]; x = load(sub, ks); B = len(ks)
        with torch.autocast('cuda', dtype=torch.bfloat16): out = model(x, torch.tensor(FR).expand(B, -1).cuda(), sid(B, si))
        T.append(out['cond_tokens'].float().cpu()); S.append((out['sem_clip'].float() @ model.prototypes.float().t()).cpu())
    HOOK['fn'] = None; return torch.cat(T), torch.cat(S)
def save(od, ks, T, S, **kw):
    os.makedirs(f'{od}/tokens', exist_ok=True)
    for j, k in enumerate(ks): np.save(f'{od}/tokens/{uid(k)}.npy', T[j].half().numpy())
    np.savez(f'{od}/components.npz', name=np.array(ks), cls=np.array([SYN.index(cat(k)) if cat(k) in SYN else -1 for k in ks]), cls_pred=S.argmax(-1).numpy(), classes=np.array(SYN), score=S.numpy(), **kw)

if a.mode == 'own':
    ks = [k for k in lst(f'{AN}/core_test_list.txt') if have('sub-0001', k)]; T, S = tokens('sub-0001', ks, SUBS.index('sub-0001')); save(f'{a.out}/own', ks, T, S); log(f'OWN {len(ks)}'); print('A66_OWN_DONE', flush=True); sys.exit(0)

TR = lst(f'{AN}/core_train_list.txt'); n = len(TR); assert all(have(s, k) for s in SRC for k in TR); FT = {}
for s in SRC: f, m = feats(s, TR); FT[s] = (f.cpu(), m); log(f'특징 {s} {n}')
def mm(A_, B_, c=256):
    o = torch.empty(len(A_), len(B_), device=dev)
    for i in range(0, len(A_), c):
        for j in range(0, len(B_), c): o[i:i + c, j:j + c] = A_[i:i + c].float() @ B_[j:j + c].float().t()
    return o
LAM2 = (0.01, 0.1, 1.0, 10.0)
UN = []
for u in a.units.split(','):
    nm, s, ls = u.split(':'); assert s not in SRC and s not in SUBS; ks = [k for k in lst(f'{AN}/{ls}.txt') if have(s, k)]; UN.append([nm, s, ks, feats(s, ks)[1], None, [], []]); log(f'새 피험자 {nm} {s} {len(ks)}')
INFO = {}
for t in TG:
    src = [s for s in SRC if s != t]; M1 = FT[t][1]; Y = FT[t][0].cuda().float() - M1.mean(0).flatten(); Kyy = (Y @ Y.t()).double(); Yh = Y.half(); del Y
    XS = torch.cat([(FT[s][0].cuda().float() - FT[s][1].mean(0).flatten()).half() for s in src]); OI = torch.arange(n, device=dev).repeat(len(src))
    KS = mm(XS, XS).double(); KS = (KS + KS.t()) / 2
    def fac(idx, lam): return torch.linalg.cholesky(KS[idx][:, idx] + lam * KS.diagonal()[idx].mean() * torch.eye(len(idx), device=dev, dtype=torch.float64))
    def weights(ch, idx, kx): b = torch.cholesky_solve(kx.t().double(), ch); o = torch.zeros(n, b.shape[1], device=dev, dtype=torch.float64); o.index_add_(0, OI[idx], b); return o.t()
    idx = torch.arange(len(XS), device=dev); of = OI % 5; cv = []
    for lam in LAM2:
        sc = []
        for f in range(5):
            tr, te = idx[of != f], idx[of == f]; W = weights(fac(tr, lam), tr, KS[te][:, tr]); q = OI[te]
            sc.append((W * Kyy[q]).sum(1) / ((W @ Kyy) * W).sum(1).clamp_min(1e-12).sqrt() / Kyy.diagonal()[q].sqrt())
        cv.append(float(torch.cat(sc).mean()))
    lam = LAM2[int(np.argmax(cv))]; ch = fac(idx, lam); INFO[t] = {'lam': lam, 'cv_cos': dict(zip(map(str, LAM2), cv)), 'src': src}; log(f'대상 {t} λ {lam} | 겹 밖 cos {np.round(cv, 4).tolist()}')
    for U in UN:
        em = U[3]
        def fn(o):
            ob = o - em + M1; fb = ob.mean(1); W = weights(ch, idx, mm((fb - M1.mean(0)).flatten(1), XS)).float()
            return ob - fb[:, None] + (M1.mean(0) + (W @ Yh.float()).view_as(fb))[:, None]
        T, S = tokens(U[1], U[2], SUBS.index(t), fn); U[4] = T.double() if U[4] is None else U[4] + T; U[5].append(S); U[6].append(F.normalize(T.mean(1), dim=-1))
    del XS, KS, Yh, Kyy, ch; torch.cuda.empty_cache()
for nm, s, ks, _, T, S, V in UN:
    S = torch.stack(S); save(f'{a.out}/{nm}_on7', ks, (T / len(TG)).float(), S.mean(0), score_each=S.numpy(), targets=np.array(TG)); V = torch.stack(V); g = torch.einsum('ind,jnd->ij', V, V) / len(ks)
    INFO[f'unit_{nm}'] = {'n': len(ks), 'pred_each': S.argmax(-1).tolist(), 'tokmean_cos': g.tolist()}; log(f'DUMP {nm} 토큰 {len(ks)} → {a.out}/{nm}_on7')
json.dump({'ckpt': a.ckpt, 'targets': TG, 'srcs': SRC, 'n_obj': n, 'info': INFO}, open(f'{a.out}/dump.json', 'w'), indent=1); print('A66_DUMP_DONE', flush=True)
