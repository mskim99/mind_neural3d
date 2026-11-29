# -*- coding: utf-8 -*-
# 11-29 V-13: head 입력 두 가지(① Variational 384 = Mixed Features [384:768] 프레임 평균 · ② 고정 ViT 토큰 1024 프레임 평균)로
#  V-12와 같은 선형 읽기 · 표준화 → 조향 α (입력마다 한 벌). v12_read.py를 입력만 바꿔 복사 (V-12 코드는 그대로 둠)
#  출력: <out>/read_<s>.json ({입력: λ CV · test · μ σ · α 통계}), read_<s>.npz, steer_<입력>_<s>.json (α = k × clip(z, ±2))
# ---- 아래는 V-12 머리말 (식 설명)
# 11-29 V-12: 피험자별 세부의 양 선형 읽기 + 예측값 표준화 → 조향 α 두 벌
#  입력 · 정답 = v10_head.py와 같음 (고정 인코더 출력 [257, 1024] 프레임 평균 · 질감 PC1, 범주 평균 뺀 값 / train σ)
#  읽기   = 선형만 (v10_head.py ridge와 같은 커널 릿지), λ는 train 1,300 안 5겹 교차검증(범주마다 고르게 나눔)의 out-of-fold PC1 상관으로 고름
#  표준화 = train out-of-fold 예측(고른 λ)의 평균 μ · 표준편차 σ로 test 예측을 z = (ŝ − μ) / σ — test 104개는 고르는 데 쓰지 않음
#  출력   = <out>/read_<s>.json (λ별 CV 상관 · 고른 λ · test 상관 · μ σ · α 통계), read_<s>.npz (uid, pred, z, true),
#           steer_lin_<s>.json (② α = k × clip(ŝ, ±2), 표준화 전) · steer_z_<s>.json (③ α = k × clip(z, ±2)) — V-10 steer 형식, 쌍1 문장
# 사용 (실행 위치 $W/run): python v12_read.py --repo $W/MinD-3D --data_root $DR --ckpt …/model_final.pt --v9 v9_feat.npz --v5 v5_feat.npz --sub sub-0006 --base_prompt …/prompt_text.json --out …
import os, sys, json, time, argparse, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'v9', 'v5', 'sub', 'base_prompt', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--k', type=float, default=0.5); p.add_argument('--nperm', type=int, default=10000); p.add_argument('--folds', type=int, default=5)
p.add_argument('--plus', default='{an} with fine surface details and patterns'); p.add_argument('--minus', default='{an} with a smooth plain surface')
a = p.parse_args()
dev = 'cuda'; t0 = time.time(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0); torch.manual_seed(0)
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval()
for q in model.parameters(): q.requires_grad_(False)
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]
cat = lambda k: k.split('/')[0]; uid = lambda k: k.split('/')[-1]
Z9 = np.load(a.v9); Z5 = np.load(a.v5); K9 = {str(k): i for i, k in enumerate(Z9['keys'])}; K5 = {str(k): i for i, k in enumerate(Z5['keys'])}
ok = set(K9) & set(K5); TR = [k for k in lst('train') if k in ok]; TE = [k for k in lst('test') if k in ok]; CL = sorted({cat(k) for k in TR})
# ---- 정답 (v10_head.py와 같은 식)
T_all = Z9['tex_ob'].astype(np.float64); ttr = T_all[[K9[k] for k in TR]]
cmt = {c: ttr[[i for i, k in enumerate(TR) if cat(k) == c]].mean(0) for c in CL}
rt = ttr - np.stack([cmt[cat(k)] for k in TR]); sdt = rt.std(0); _, St, Vt = np.linalg.svd(rt / sdt, full_matrices=False)
BH = Z5['feat'][:, list(Z5['names']).index('band_hi')].astype(np.float64)
pc_raw = lambda ks: (T_all[[K9[k] for k in ks]] / sdt) @ Vt[:2].T
ptr = pc_raw(TR); cmp_ = {c: ptr[[i for i, k in enumerate(TR) if cat(k) == c]].mean(0) for c in CL}
def resid(ks, P): return P - np.stack([cmp_[cat(k)] for k in ks])
rtr = resid(TR, ptr); sdp = rtr.std(0)
bh_tr = np.array([BH[K5[k]] for k in TR]); bh_tr = bh_tr - np.array([np.mean([BH[K5[j]] for j in TR if cat(j) == cat(k)]) for k in TR])
sgn = np.sign(np.corrcoef(rtr[:, 0], bh_tr)[0, 1]); Vt[0] *= sgn; ptr[:, 0] *= sgn; cmp_ = {c: v * np.array([sgn, 1]) for c, v in cmp_.items()}; rtr[:, 0] *= sgn
Ytr = rtr / sdp; Yte = resid(TE, pc_raw(TE)) / sdp
# ---- 5겹 (범주마다 고르게)
fold = np.zeros(len(TR), int)
for c in CL:
    ii = np.array([i for i, k in enumerate(TR) if cat(k) == c]); ii = ii[rng.permutation(len(ii))]; fold[ii] = np.arange(len(ii)) % a.folds
# ---- 고정 인코더 출력 (v10_head.py와 같음)
raw = lambda s, keys: torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, s, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys]))
si = SUBS.index(a.sub); SPL = list(model.splits); assert sum(SPL) == 1024 and not getattr(model, 'comp_sel', False); b = np.cumsum([0] + SPL)
CAP = {}
class _Stop(Exception): pass
def _hook(m, i, o): CAP['mixed'] = o; raise _Stop
hk = model.shared.register_forward_hook(_hook)
@torch.no_grad()
def feats(keys):   # v11_input.py feats와 같음
    mx, vt = [], []
    for i in range(0, len(keys), 16):
        x = raw(a.sub, keys[i:i + 16]).to(dev); sj = torch.full((len(x),), si, dtype=torch.long, device=dev); fi = torch.tensor(FRAMES, device=dev).expand(len(x), -1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            vt.append(model.encode_frames(x, sj).float().mean(1).half())
            try: model(x, fi, sj)
            except _Stop: pass
        mx.append(CAP.pop('mixed').float().mean(1).half())
    return torch.cat(mx), torch.cat(vt)
Mtr, Vtr = feats(TR); Mte, Vte = feats(TE); hk.remove(); del model; torch.cuda.empty_cache()
FEAT = {'v384': (Mtr[..., b[1]:b[2]].contiguous(), Mte[..., b[1]:b[2]].contiguous()), 'vit': (Vtr, Vte)}
print(f'{a.sub} Mixed {tuple(Mtr.shape)} → V {b[1]}:{b[2]} · ViT {tuple(Vtr.shape)} · train {len(TR)} · test {len(TE)} · {time.time() - t0:.0f}s', flush=True)
def colcorr(P, T):
    P = P - P.mean(0); T = T - T.mean(0); return (P * T).sum(0) / (np.sqrt((P ** 2).sum(0) * (T ** 2).sum(0)) + 1e-12)
def ridge(rows, lam, Xq):   # v10_head.py ridge와 같은 식 (학습 행 통계로 중심화 · 학습 행 공간 좌표)
    f = Xtr[rows].float().flatten(1); mf = f.mean(0, keepdim=True); f -= mf
    q = Xq.float().flatten(1) - mf; K = f @ f.t(); Kq = q @ f.t(); del f, q
    y = torch.as_tensor(Ytr[rows], dtype=torch.float64, device=dev)
    W = torch.linalg.solve(K.double() + lam * K.diagonal().mean().double() * torch.eye(len(K), device=dev, dtype=torch.float64), y)
    return (Kq.double() @ W).cpu().numpy()
def oof(lam):
    P = np.zeros_like(Ytr)
    for f_ in range(a.folds): tr_ = np.where(fold != f_)[0]; te_ = np.where(fold == f_)[0]; P[te_] = ridge(tr_, lam, Xtr[te_])
    return P
PERM = np.stack([rng.permutation(len(TE)) for _ in range(a.nperm)])
def test_score(P):
    r = colcorr(P, Yte); out = {}
    for d, nm in enumerate(('PC1', 'PC2')):
        nul = np.array([np.corrcoef(P[pp, d], Yte[:, d])[0, 1] for pp in PERM]); out[nm] = [round(float(r[d]), 4), round(float(((nul >= r[d]).sum() + 1) / (a.nperm + 1)), 5)]
    return out
R = {'sub': a.sub, 'folds': a.folds, 'splits': SPL, 'inputs': {}}; s = a.sub.replace('sub-000', 's0'); NPZ = {}
BASE = json.load(open(a.base_prompt, encoding='utf-8'))
for nm_in, (Xtr, Xte) in FEAT.items():
    E = {'cv': {}}; OOF = {}
    for lam in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0):
        OOF[lam] = oof(lam); r = colcorr(OOF[lam], Ytr); E['cv'][f'{lam:g}'] = {'cv_PC1': round(float(r[0]), 4), 'cv_PC2': round(float(r[1]), 4)}
        print(f'{nm_in} λ {lam:g}: 5겹 out-of-fold PC1 {r[0]:.3f} · PC2 {r[1]:.3f} · {time.time() - t0:.0f}s', flush=True)
    lam = max(OOF, key=lambda l: E['cv'][f'{l:g}']['cv_PC1']); E['lam'] = lam
    P = ridge(np.arange(len(TR)), lam, Xte); E['test'] = test_score(P)
    mu, sd = float(OOF[lam][:, 0].mean()), float(OOF[lam][:, 0].std()); Z = (P[:, 0] - mu) / sd
    E.update({'oof_mu': round(mu, 4), 'oof_sd': round(sd, 4), 'test_pred_sd': round(float(P[:, 0].std()), 4), 'test_z_sd': round(float(Z.std()), 4), 'target_test_sd': round(float(Yte[:, 0].std()), 4)})
    print(f'{nm_in} 고른 λ {lam:g} → test PC1 {E["test"]["PC1"]} · PC2 {E["test"]["PC2"]} | OOF μ {mu:.3f} σ {sd:.3f} → 표준화 뒤 test σ {Z.std():.3f}', flush=True)
    NPZ[f'pred_{nm_in}'] = P; NPZ[f'z_{nm_in}'] = Z; NPZ[f'oof_{nm_in}'] = OOF[lam]
    out = {}
    for k, v in zip(TE, Z):
        u = uid(k); out[u] = {'plus': a.plus.format(an=BASE[u]), 'minus': a.minus.format(an=BASE[u]), 'alpha': round(a.k * float(np.clip(v, -2, 2)), 4), 'z': round(float(v), 4)}
    json.dump(out, open(f'{a.out}/steer_{nm_in}_{s}.json', 'w'), indent=1)
    al = np.array([v['alpha'] for v in out.values()])
    E['alpha'] = {'range': [round(float(al.min()), 3), round(float(al.max()), 3)], 'mean_abs': round(float(np.abs(al).mean()), 4), 'n_over0.3': int((np.abs(al) > 0.3).sum()), 'n_clip': int((np.abs(al) >= a.k * 2 - 1e-9).sum())}
    print(f'α {nm_in}: 범위 {E["alpha"]["range"]} · 평균 |α| {E["alpha"]["mean_abs"]} · |α| > 0.3 {E["alpha"]["n_over0.3"]}개 · 끝에 걸림 {E["alpha"]["n_clip"]}개', flush=True)
    R['inputs'][nm_in] = E
np.savez(f'{a.out}/read_{s}.npz', uid=np.array([uid(k) for k in TE]), key=np.array(TE), true=Yte, fold=fold, **NPZ)
json.dump(R, open(f'{a.out}/read_{s}.json', 'w'), ensure_ascii=False, indent=1)
print(f'V13_READ_DONE {s} · {time.time() - t0:.0f}s', flush=True)
