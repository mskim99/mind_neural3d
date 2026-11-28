# -*- coding: utf-8 -*-
# 11-29 V-11: Variational head 입력 비교 — 갈래 구간(S 384 · V 384 · P 256) 대 Mixed Features 전체 1024 (읽기만, 생성 없음)
#  고정 모델: 기존 Ours 7명(prism_full/ausvp/model_final.pt). 새 학습 없음.
#  특징 : Mixed Features = model.shared 출력(prism.py forward의 mixed, 채널 자르기 바로 앞)의 fMRI 프레임 평균 [257, 1024]
#         구간은 model.splits 그대로(S 0:384 · V 384:768 · P 768:1024). 참고로 V-10 head 입력(고정 ViT 토큰 프레임 평균 1024)도 같이 잼
#         (11-29 사용자: 인계의 "V-10 입력을 자름"은 자르기가 ViT 토큰이 아니라 Mixed Features에 걸려서 Mixed Features로 바꿈)
#  정답 : V-10(v10_head.py)과 같은 식 — 질감 통계 12개 train PCA PC1 · PC2, 범주 train 평균 뺀 값 / train 표준편차, PC1 부호 = band_hi 양의 상관
#  ① 선형 읽기: 커널 릿지(V-9 · V-10과 같은 꼴), λ는 train 1,300 안 5겹 교차검증(범주마다 나눔)으로 고름 → train 전체로 다시 맞춤
#  ② head   : V-10과 같은 후보(선형+MLP wd 0.01 · 0.1 · 1, MLP만 wd 0.1) · 같은 검증 고르기(train 범주마다 15 %) → train 전체로 다시 학습
#  test 104개는 고르는 데 쓰지 않음. 출력 <out>/v11_<sub>.json
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'v9', 'v5', 'sub', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--nperm', type=int, default=5000); p.add_argument('--val_frac', type=float, default=0.15)
a = p.parse_args()
dev = 'cuda'; t0 = time.time(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0); torch.manual_seed(0)
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval()
for q in model.parameters(): q.requires_grad_(False)
SPL = list(model.splits); assert sum(SPL) == 1024 and not getattr(model, 'comp_sel', False)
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
CTR = np.array([cat(k) for k in TR])
val = np.zeros(len(TR), bool); fold = np.zeros(len(TR), int)
for c in CL:
    ii = np.array([i for i, k in enumerate(TR) if cat(k) == c]); val[rng.choice(ii, max(1, int(round(len(ii) * a.val_frac))), replace=False)] = True
    fold[rng.permutation(ii)] = np.arange(len(ii)) % 5
fit_i, val_i = np.where(~val)[0], np.where(val)[0]
print(f'{a.sub}: train {len(TR)} (학습 {len(fit_i)} · 검증 {len(val_i)}) · test {len(TE)} · 구간 {SPL}', flush=True)
# ---- 특징: Mixed Features (model.shared 출력) + ViT 토큰
raw = lambda keys: torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, a.sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys]))
si = SUBS.index(a.sub); CAP = {}
class _Stop(Exception): pass
def _hook(m, i, o): CAP['mixed'] = o; raise _Stop
hk = model.shared.register_forward_hook(_hook)
@torch.no_grad()
def feats(keys):
    mx, vt = [], []
    for i in range(0, len(keys), 16):
        x = raw(keys[i:i + 16]).to(dev); sj = torch.full((len(x),), si, dtype=torch.long, device=dev); fi = torch.tensor(FRAMES, device=dev).expand(len(x), -1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            vt.append(model.encode_frames(x, sj).float().mean(1).half().cpu())
            try: model(x, fi, sj)
            except _Stop: pass
        mx.append(CAP.pop('mixed').float().mean(1).half())
    return torch.cat(mx), torch.cat(vt)
Mtr, Vtr = feats(TR); Mte, Vte = feats(TE); hk.remove(); del model; torch.cuda.empty_cache()
print(f'Mixed {tuple(Mtr.shape)} · ViT {tuple(Vtr.shape)} · {time.time() - t0:.0f}s', flush=True)
b = np.cumsum([0] + SPL)
INPUTS = {'S384': ('mixed', b[0], b[1]), 'V384': ('mixed', b[1], b[2]), 'P256': ('mixed', b[2], b[3]), 'all1024': ('mixed', 0, 1024), 'vit1024(V-10 입력, 참고)': ('vit', 0, 1024)}
def colcorr(P, T):
    P = P - P.mean(0); T = T - T.mean(0); return (P * T).sum(0) / (np.sqrt((P ** 2).sum(0) * (T ** 2).sum(0)) + 1e-12)
PERM = np.stack([rng.permutation(len(TE)) for _ in range(a.nperm)])
def test_score(P):
    r = colcorr(P, Yte); out = {}
    for d, nm in enumerate(('PC1', 'PC2')):
        y = (Yte[:, d] - Yte[:, d].mean()) / Yte[:, d].std(); q = P[:, d]; q = (q - q.mean()) / (q.std() + 1e-12)
        nul = (q[PERM] * y).mean(1); out[nm] = [round(float(r[d]), 4), round(float(((nul >= r[d]).sum() + 1) / (a.nperm + 1)), 5)]
    return out
class Head(nn.Module):   # v10_head.py와 같은 꼴, MLP 입력 폭만 구간 폭
    def __init__(self, D, d, h=256, lin=True, mlp=True):
        super().__init__(); self.lin = nn.Linear(D, 2) if lin else None
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.LayerNorm(h), nn.Linear(h, 2)) if mlp else None
        if self.lin is not None: nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)
    def forward(self, xf, xt):
        o = 0
        if self.lin is not None: o = o + self.lin(xf.float())
        if self.mlp is not None: o = o + self.mlp(xt)
        return o
CFGS = {f'head_wd{wd:g}': dict(lin=True, mlp=True, lr=3e-4, wd=wd) for wd in (0.01, 0.1, 1.0)}; CFGS['mlp_wd0.1'] = dict(lin=False, mlp=True, lr=3e-4, wd=0.1)
LAMS = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
R = {'sub': a.sub, 'splits': SPL, 'slices': {k: [v[0], int(v[1]), int(v[2])] for k, v in INPUTS.items()}, 'n_fit': len(fit_i), 'n_val': len(val_i), 'inputs': {}}
for name, (src, lo, hi) in INPUTS.items():
    Xtr = (Mtr if src == 'mixed' else Vtr.to(dev))[..., lo:hi].contiguous(); Xte = (Mte if src == 'mixed' else Vte.to(dev))[..., lo:hi].contiguous(); D_ = hi - lo
    def prep(rows):   # v10_head.py prep과 같음 (정규화 통계는 학습 행으로만)
        f = Xtr[rows].float().flatten(1); mf = f.mean(0, keepdim=True); f -= mf
        ev, U = torch.linalg.eigh((f @ f.t()).double()); keep = ev > ev.max() * 1e-8; U, ev = U[:, keep].float(), ev[keep].float()
        B = (f.t() @ U) / ev.sqrt(); z = f @ B; sz = z.std(); del f
        t = Xtr[rows].float().mean(1); mt = t.mean(0, keepdim=True); st = t.std(0, keepdim=True) + 1e-4
        return lambda X: ((X.float().flatten(1) - mf) @ B / sz, ((X.float().mean(1) - mt) / st))
    def ridge(rows, lam, Xq):
        tf = prep(rows); xf, _ = tf(Xtr[rows]); q, _ = tf(Xq); K = (xf @ xf.t()).double(); Kq = (q @ xf.t()).double()
        y = torch.as_tensor(Ytr[rows], dtype=torch.float64, device=dev)
        W = torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(len(K), device=dev, dtype=torch.float64), y); return (Kq @ W).cpu().numpy()
    def train_head(rows, cfg, steps=None, evalX=None, evalY=None):
        tf = prep(rows); xf, xt = tf(Xtr[rows]); y = torch.as_tensor(Ytr[rows], dtype=torch.float32, device=dev); ex = tf(evalX) if evalX is not None else None
        torch.manual_seed(0); net = Head(xf.shape[1], D_, lin=cfg['lin'], mlp=cfg['mlp']).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg['lr'], weight_decay=cfg['wd']); n = len(rows); bs = 128
        best, best_s, best_state, MAX, PAT, step = -9, 0, None, steps or 3000, 400, 0
        while step < MAX:
            perm = torch.randperm(n, device=dev)
            for bb in range(0, n, bs):
                j = perm[bb:bb + bs]; loss = ((net(xf[j], xt[j]) - y[j]) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step(); step += 1
                if ex is not None and step % 25 == 0:
                    with torch.no_grad(): r = colcorr(net(*ex).cpu().numpy(), evalY)
                    if r[0] > best: best, best_s, best_state = float(r[0]), step, {k: v.clone() for k, v in net.state_dict().items()}
                if step >= MAX or (steps is None and step - best_s > PAT and step > 500): break
            if steps is None and step - best_s > PAT and step > 500: break
        if best_state is not None and steps is None: net.load_state_dict(best_state)
        return net, tf, best_s
    pred = lambda net, tf, X: net(*tf(X)).detach().cpu().numpy()
    E = {'width': int(D_)}
    # ① 선형 읽기: λ 5겹 CV (train 1,300 안)
    cv = {}
    for lam in LAMS:
        P = np.zeros_like(Ytr)
        for f_ in range(5):
            tr_i, va_i = np.where(fold != f_)[0], np.where(fold == f_)[0]; P[va_i] = ridge(tr_i, lam, Xtr[va_i])
        rr = []
        for f_ in range(5):
            va_i = np.where(fold == f_)[0]; rr.append(colcorr(P[va_i], Ytr[va_i])[0])
        cv[f'{lam:g}'] = round(float(np.mean(rr)), 4)
    lam = float(max(cv, key=cv.get)); E['ridge'] = {'cv_PC1': cv, 'lam': lam, 'test': test_score(ridge(np.arange(len(TR)), lam, Xte))}
    print(f'  {name} ① 릿지 λ {lam:g} (CV {cv}) → test {E["ridge"]["test"]} · {time.time() - t0:.0f}s', flush=True)
    # ② head: 15 % 검증으로 설정 고르기
    hv = {}
    for cn, cfg in CFGS.items():
        net, tf, bs_ = train_head(fit_i, cfg, evalX=Xtr[val_i], evalY=Ytr[val_i]); rv = colcorr(pred(net, tf, Xtr[val_i]), Ytr[val_i])
        hv[cn] = {'val_PC1': round(float(rv[0]), 4), 'val_PC2': round(float(rv[1]), 4), 'best_step': bs_}
    cb = max(hv, key=lambda n: hv[n]['val_PC1']); st = max(100, int(hv[cb]['best_step'] * len(TR) / len(fit_i)))
    net, tf, _ = train_head(np.arange(len(TR)), CFGS[cb], steps=st); E['head'] = {'configs': hv, 'chosen': cb, 'final_steps': st, 'test': test_score(pred(net, tf, Xte))}
    print(f'  {name} ② head {cb} (검증 PC1 {hv[cb]["val_PC1"]}, {st} 스텝) → test {E["head"]["test"]} · {time.time() - t0:.0f}s', flush=True)
    R['inputs'][name] = E; del Xtr, Xte; torch.cuda.empty_cache()
s = a.sub.replace('sub-000', 's0'); json.dump(R, open(f'{a.out}/v11_{s}.json', 'w'), ensure_ascii=False, indent=1)
print(f'V11_DONE {s} · {time.time() - t0:.0f}s', flush=True)
