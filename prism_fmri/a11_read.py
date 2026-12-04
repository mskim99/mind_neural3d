# -*- coding: utf-8 -*-
# A-11 ① (12-04, 사용자 확인 19:13): 세밀함 정답(A-9 전체 표준화 2차원, app_target_global.npz)을 입력 4 × 머리 2로 읽기 — 7명, 생성 없음
#  입력: br = S-3 Appearance 갈래 384 (Detail Regressor 입력, 프레임 평균 [257, 384], A-9 · A-10과 같은 forward_pre_hook)
#        v1v4 · cortex = 피질 원 신호 (A-10b와 같은 전처리 · 마스크) / enc = S-3의 고정 UKB 인코더(ViT-L) 출력 토큰 프레임 평균 [257, 1024] (갈래로 갈라지기 전)
#  머리: kr = 커널 릿지 (A-5 · A-10b 틀, 코사인 커널, λ = train 5겹 열별 상관) / dr = A-9 Detail Regressor(prism.AppHead) 새로 학습 (a9_app.py ③과 같은 절차, 마스크 MSE)
#        dr은 토큰 형태가 있는 br(d 384) · enc(d 1024)만
#  train 예측: kr = 5겹 밖 예측 / dr = 1번(생성 피험자)만 5겹 밖 예측도 따로(τ용), 나머지는 train 안 예측(참고)
# 출력 <out>/pred_<sub>.npz : name_tr · name_te · <입력>_<머리>_te [104, 2] · _tr [n, 2] (+ _troof) · app_tr · app_te · ok_tr · ok_te   + a11_log.json
import os, sys, json, math, time, argparse, numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt, AppHead
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'tgt', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--subs', default='sub-0001,sub-0002,sub-0003,sub-0005,sub-0006,sub-0007,sub-0008'); p.add_argument('--oof_sub', default='sub-0001')
p.add_argument('--steps', type=int, default=2857); p.add_argument('--warmup', type=int, default=71); p.add_argument('--bs', type=int, default=8)
p.add_argument('--lr', type=float, default=1e-4); p.add_argument('--wd', type=float, default=0.01); p.add_argument('--seed', type=int, default=0)
a = p.parse_args(); dev = 'cuda'; t0 = time.time(); os.makedirs(a.out, exist_ok=True)
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]
uid = lambda k: str(k).split('/')[-1]
TG = np.load(a.tgt); TGD = {uid(k): (TG['app'][i].astype(np.float64), bool(TG['ok'][i])) for i, k in enumerate(TG['keys'])}
AS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')
lab = torch.as_tensor(np.load(os.path.join(AS, 'mmp_256_regions.npy'))).long().flatten().to(dev)
NAME = {int(k): v for k, v in json.load(open(os.path.join(AS, 'mmp_256_regions.json'), encoding='utf-8')).items()}
MASK = {'cortex': lab > 0, 'v1v4': torch.isin(lab, torch.tensor([r for r, n in NAME.items() if n.split('_', 1)[-1] in {'V1', 'V2', 'V3', 'V4'}], device=dev))}
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); SUBS = ck['subs']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval(); assert model.app_head and model.app_in == 'v'
def norm_in(x):
    m = (x != 0).to(x.dtype); n = m.sum((2, 3), keepdim=True).clamp_min(1); mu = (x * m).sum((2, 3), keepdim=True) / n
    sd = (((x - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6; return (x - mu) / sd * m
@torch.no_grad()
def feats(sub, si, keys):
    CAP = {}; h = model.app[si].register_forward_pre_hook(lambda m, inp: CAP.__setitem__('x', inp[0].detach().float().cpu()))
    o = {'br': [], 'enc': [], 'v1v4': [], 'cortex': []}
    for i in range(0, len(keys), 8):
        x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys[i:i + 8]])).cuda()
        sv = torch.full((len(x),), si, dtype=torch.long, device=dev)
        model(x, torch.tensor(FRAMES).expand(len(x), -1).cuda(), sv); o['br'].append(CAP['x'].half())
        o['enc'].append(model.encode_frames(x, sv).float().mean(1).half().cpu())
        r = norm_in(x).mean(1).flatten(1)
        for k in ('v1v4', 'cortex'): o[k].append(r[:, MASK[k]].half().cpu())
    h.remove(); return {k: torch.cat(v) for k, v in o.items()}
def solve(K, T, lam): return torch.linalg.solve(K.double() + lam * K.diagonal().mean().double() * torch.eye(len(K), device=dev, dtype=torch.float64), T.double())
LAMS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
def colcorr(P, T):
    P = P - P.mean(0); T = T - T.mean(0); return (P * T).sum(0) / (np.sqrt((P ** 2).sum(0) * (T ** 2).sum(0)) + 1e-12)
def kr(Xtr, Xte, T):
    xtr = Xtr.flatten(1).float().to(dev); mu = xtr.mean(0, keepdim=True); xtr = F.normalize(xtr - mu, dim=-1); xte = F.normalize(Xte.flatten(1).float().to(dev) - mu, dim=-1)
    Ktr, Kte = xtr @ xtr.t(), xte @ xtr.t(); del xtr, xte
    n = len(Ktr); fold = torch.arange(n, device=dev) % 5; Tt = torch.as_tensor(T, device=dev); cv = np.zeros((len(LAMS), T.shape[1])); OOF = []
    for li, lam in enumerate(LAMS):
        P = torch.zeros_like(Tt, dtype=torch.float64)
        for f in range(5):
            a_, b_ = fold != f, fold == f; P[b_] = Ktr[b_][:, a_].double() @ solve(Ktr[a_][:, a_], Tt[a_], lam)
        Pn = P.cpu().numpy(); cv[li] = colcorr(Pn, T); OOF.append(Pn)
    best = cv.argmax(0); out = np.zeros((len(Kte), T.shape[1])); oof = np.zeros_like(T)
    for li in sorted(set(best)):
        W = solve(Ktr, Tt, LAMS[li]); out[:, best == li] = (Kte.double() @ W).cpu().numpy()[:, best == li]; oof[:, best == li] = OOF[li][:, best == li]
    return out, oof, [LAMS[i] for i in best]
def dr(Xtr, y, m, Xte_list):   # a9_app.py ③ 그대로 (AppHead, 출력층 0 초기화, AdamW · warmup → cosine)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    hd = AppHead(Xtr.shape[-1], n_tok=Xtr.shape[1]).cuda().train()
    opt = torch.optim.AdamW(hd.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    Xg = Xtr.float().cuda(); yg = torch.tensor(y, dtype=torch.float32).cuda(); mg = torch.tensor(m, dtype=torch.float32).cuda(); perm = []
    for s in range(a.steps):
        if len(perm) < a.bs: perm += rng.permutation(len(Xg)).tolist()
        b = perm[:a.bs]; perm = perm[a.bs:]
        o = hd(Xg[b]); mm = mg[b][:, None]; loss = ((o - yg[b]) ** 2 * mm).sum() / (mm.sum() * 2).clamp_min(1)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    hd.eval(); out = []
    with torch.no_grad():
        for X in Xte_list: out.append(torch.cat([hd(X[i:i + 64].float().cuda()).cpu() for i in range(0, len(X), 64)]).numpy())
    del Xg, hd; torch.cuda.empty_cache(); return out
LOG = {}
for sub in a.subs.split(','):
    si = SUBS.index(sub); trk = [k for k in lst('train') if os.path.exists(os.path.join(a.data_root, sub, 'npy_data', k + '.npy'))]; tek = lst('test')
    Fs = feats(sub, si, trk + tek); ntr = len(trk)
    ytr = np.array([TGD.get(uid(k), (np.zeros(2), False))[0] for k in trk]); mtr = np.array([TGD.get(uid(k), (None, False))[1] for k in trk])
    yte = np.array([TGD.get(uid(k), (np.zeros(2), False))[0] for k in tek]); mte = np.array([TGD.get(uid(k), (None, False))[1] for k in tek])
    R = {'name_tr': np.array(trk), 'name_te': np.array(tek), 'app_tr': ytr, 'app_te': yte, 'ok_tr': mtr, 'ok_te': mte}; LOG[sub] = {}
    print(f'A11_FEAT {time.strftime("%H:%M:%S")} {sub} ' + ' '.join(f'{k} {tuple(v.shape)}' for k, v in Fs.items()), flush=True)
    for inp, X in Fs.items():
        Xtr, Xte = X[:ntr], X[ntr:]; mi = np.where(mtr)[0]
        P, oof, lams = kr(Xtr[mi], Xte, ytr[mi]); full = np.zeros_like(ytr); full[mi] = oof
        R[f'{inp}_kr_te'] = P; R[f'{inp}_kr_tr'] = full; LOG[sub][f'{inp}_kr'] = {'lam': lams}
        if inp in ('br', 'enc'):
            pte, ptr = dr(Xtr, ytr, mtr, [Xte, Xtr]); R[f'{inp}_dr_te'] = pte; R[f'{inp}_dr_tr'] = ptr
            if sub == a.oof_sub:   # τ용 5겹 밖 예측 (생성 피험자만)
                fold = np.arange(ntr) % 5; oo = np.zeros_like(ytr)
                for f in range(5):
                    tr_ = fold != f; oo[fold == f] = dr(Xtr[tr_], ytr[tr_], mtr[tr_], [Xtr[fold == f]])[0]
                R[f'{inp}_dr_troof'] = oo
        print(f'A11_HEAD {time.strftime("%H:%M:%S")} {sub} {inp} ' + ' '.join(f'{h} r1 {np.corrcoef(R[f"{inp}_{h}_te"][mte, 0], yte[mte, 0])[0, 1]:.3f}' for h in ('kr', 'dr') if f'{inp}_{h}_te' in R), flush=True)
    np.savez(f'{a.out}/pred_{sub}.npz', **R); del Fs; torch.cuda.empty_cache()
    json.dump(LOG, open(f'{a.out}/a11_log.json', 'w'), ensure_ascii=False, indent=1)
print('A11_READ_DONE', f'{time.time() - t0:.0f}s', flush=True)
