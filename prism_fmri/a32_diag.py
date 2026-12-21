# -*- coding: utf-8 -*-
# A32 (총괄 인계 12-21, 사용자 확인 21:11 · 바탕 모델 사용자 12-22 01:03 = A28 vit_7000 1명 모델, 외형 값 = Mixed 릿지): 생성 없는 진단
#  본체(피험자 1만 학습) 고정, 새 피험자 fMRI를 피험자 1 자리로 넣고 아래 보정을 켬 · 끔. 새 피험자 정답 · 짝 자료는 안 씀 (평가 입력 통계만 = transductive)
#   off   : 그대로 (fMRI 입력 표준화 = 피험자 1 train 통계)
#   P1a   : 입력 표준화(feat_norm)를 새 피험자 자기 평가 입력 전체의 평균 · sd로 (infer_prism --own_stats list와 같은 식)
#   P1b   : Mixed Features(SV Encoder 출력)에서 새 피험자 평가 입력 평균을 빼고 피험자 1 train 평균을 더함 (프레임 · 토큰 · 차원마다)
#   P2    : P1b 뒤 정렬 사상 — 다른 학습 피험자(2 · 3 · 5 · 6 · 7 · 8, 평가하는 사람은 뺌)의 train 1,300 물체 Mixed(프레임 평균, 자기 train 평균 뺌)
#           → 같은 물체의 피험자 1 Mixed(프레임 평균, 평균 뺌) 커널 릿지(선형 커널, 닫힌 형태, λ = 물체 5겹 i % 5 겹 밖 cos 최고).
#           적용은 프레임 평균에만: Mixed[t] ← Mixed_P1b[t] − 프레임 평균 + (피험자 1 평균 + 사상 출력). 각 사람의 평균 Mixed = 원형(Bank)
#   P1a_P2: P1a 입력 표준화 + P2
#   P3(교환): 피험자 k를 볼 때 P1a · P1b · P2에 다른 사람 j의 통계(입력 통계 · 평가 평균)를 넣음 → j 평균 − 자기 것
#  지표(물체마다): Semantic 범주 맞힘(sem_clip · prototypes), 조건 토큰 1 − cos(정답 = shape_targets/dino, a28_enc_check와 같은 식),
#   외형 값 = Mixed 릿지(a28_ridge --feat mixed와 같은 판독기, 피험자 1 train 맞춤)를 보정된 Mixed에 적용 → 무늬 양 s₁ · s₂ 범주 안 상관
# 사용: python a32_diag.py --repo .. --data_root .. --ckpt .. --prism .. --app_npz .. --tgt .. --out <dir>
import os, sys, json, argparse, time, numpy as np, torch
import torch.nn.functional as F
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'prism', 'app_npz', 'tgt', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--srcs', default='sub-0002,sub-0003,sub-0005,sub-0006,sub-0007,sub-0008')
p.add_argument('--units', default='ap:sub-0009:core_test_list,apac:sub-0011:apac_sub0011_list,s2:sub-0002:core_test_list,s3:sub-0003:core_test_list,s5:sub-0005:core_test_list,s6:sub-0006:core_test_list,s7:sub-0007:core_test_list,s8:sub-0008:core_test_list')
p.add_argument('--level', default='mixed', choices=['mixed', 'vit'])   # 12-22 06:2x: 보정을 거는 자리. mixed = SV Encoder 출력(인계 정의), vit = ViT 인코더 출력(feat_norm 앞) — 이 모델은 Semantic이 ViT 토큰 선형 경로(vit_lin 32)로 주로 가서 Mixed 보정이 범주 · 토큰에 거의 안 닿음
p.add_argument('--dump', default='')   # 12-22 관문 통과 후보 생성 재료: 변형 이름(예: P2) → 단위마다 조건 토큰 · components.npz(예측 범주) · 외형 값 a(평가 입력 전체로 표준화), 교환 · 정리 안 함
p.add_argument('--bs', type=int, default=8); p.add_argument('--nboot', type=int, default=5000); p.add_argument('--swap', type=int, default=1)
a = p.parse_args(); sys.path.insert(0, a.prism); sys.path.insert(0, '.'); dev = 'cuda'; os.makedirs(a.out, exist_ok=True); t0 = time.time()
from prism import build_from_ckpt
torch.manual_seed(0); rng = np.random.default_rng(0)
uid = lambda k: str(k).split('/')[-1]
lst = lambda f: [l.strip() for l in open(f) if l.strip()]
AN = os.path.join(a.data_root, 'annotations'); FR = list(range(2, 8)); T_ = len(FR)
Z = np.load(a.app_npz); APP = {uid(k): Z['app'][i].astype(np.float64) for i, k in enumerate(Z['keys']) if Z['ok'][i]}
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); SUBS = ck['subs']; SYN = [str(c) for c in ck['classes']]
model = build_from_ckpt(ck, a.repo).cuda().eval(); assert model.feat_norm; si = SUBS.index('sub-0001')
MU0, SD0 = model.feat_mu[si].clone(), model.feat_sd[si].clone()
HOOK = {'fn': None}; CAP = {}
def hk(m, i, o):
    if a.level == 'mixed' and HOOK['fn'] is not None: o = HOOK['fn'](o.float()).to(o.dtype)
    CAP['m'] = o.detach(); return o
model.shared.register_forward_hook(hk)
ENC0 = model.encode_frames
def enc_hk(x, sb):   # level vit: ViT 인코더 출력 [B, T, 257, D] (feat_norm 앞)
    o = ENC0(x, sb)
    if a.level == 'vit' and HOOK['fn'] is not None: o = HOOK['fn'](o.float()).to(o.dtype)
    CAP['v'] = o.detach(); return o
model.encode_frames = enc_hk
have = lambda sub, k: os.path.exists(os.path.join(a.data_root, sub, 'npy_data', k + '.npy'))
load = lambda sub, ks: torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FR] for k in ks])).cuda()
def log(s): print(f'[{time.time() - t0:6.0f}s] {s}', flush=True)

@torch.no_grad()
def run(sub, keys, fn=None, full=False, metr=True, save=None):
    """보정 fn을 Mixed에 걸고 전 모델 통과 → 물체별 맞힘 · 1 − cos, 프레임 평균 Mixed [N, 257 · D] (fp16), full이면 Mixed 평균 [T, 257, D]"""
    HOOK['fn'] = fn; hit, cos, fm, fl = [], [], [], []; acc = None
    for i in range(0, len(keys), a.bs):
        ks = keys[i:i + a.bs]; x = load(sub, ks); B = len(ks)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x, torch.tensor(FR).expand(B, -1).cuda(), torch.full((B,), si, dtype=torch.long, device=dev))
        m = CAP['m'].float(); fm.append(m.mean(1).flatten(1).half())
        L_ = m if a.level == 'mixed' else CAP['v'].float(); fl.append(L_.mean(1).flatten(1).half())
        if full: acc = L_.sum(0) if acc is None else acc + L_.sum(0)
        if save:
            os.makedirs(f'{save}/tokens', exist_ok=True); SV_.setdefault('pred', [])
            SV_['pred'] += (out['sem_clip'].float() @ model.prototypes.float().t()).argmax(-1).cpu().tolist()
            for j, k in enumerate(ks): np.save(f'{save}/tokens/{uid(k)}.npy', out['cond_tokens'][j].float().half().cpu().numpy())
        if metr:
            pr = (out['sem_clip'].float() @ model.prototypes.float().t()).argmax(-1).cpu().numpy()
            for j, k in enumerate(ks):
                c = k.split('/')[0]; hit.append(float(pr[j] == SYN.index(c)) if c in SYN else np.nan)
                f = os.path.join(a.tgt, 'dino', uid(k) + '.npy')
                cos.append(float((1 - F.cosine_similarity(out['cond_tokens'][j].float(), torch.from_numpy(np.load(f)).cuda().float(), dim=-1)).mean()) if os.path.exists(f) else np.nan)
    HOOK['fn'] = None
    return {'hit': np.array(hit), 'cos': np.array(cos), 'fm': torch.cat(fm), 'fl': torch.cat(fl), 'mean': acc / len(keys) if full else None}

SV_ = {}
@torch.no_grad()
def own_stats(sub, keys):   # infer_prism.py --own_stats와 같은 식 (프레임 2 ~ 7 각각이 표본)
    n_ = 0; s1 = torch.zeros(257, 1024, device=dev, dtype=torch.float64); s2 = torch.zeros_like(s1)
    for i in range(0, len(keys), 16):
        x = load(sub, keys[i:i + 16])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            t = ENC0(x, torch.full((len(x),), si, dtype=torch.long, device=dev)).float().flatten(0, 1).double()
        s1 += t.sum(0); s2 += (t * t).sum(0); n_ += len(t)
    mu = s1 / n_; return mu.float(), ((s2 / n_ - mu * mu).clamp_min(0).sqrt() + 1e-6).float()
def set_norm(st):
    model.feat_mu[si] = (MU0 if st is None else st[0]); model.feat_sd[si] = (SD0 if st is None else st[1])

# ── 피험자 1 train: 평균 · 외형 판독기 (a28_ridge --feat mixed와 같은 식)
TR = [k for k in lst(f'{AN}/core_train_list.txt') if have('sub-0001', k)]
r1 = run('sub-0001', TR, full=True, metr=False); X1 = r1['fm']; XL1 = r1['fl']; M1 = r1['mean']; M1fm = M1.mean(0).flatten()   # [T, 257, D] · [257 · D]
log(f'피험자 1 train {len(TR)} Mixed')
TRa = [i for i, k in enumerate(TR) if uid(k) in APP]; yf = np.array([APP[uid(TR[i])] for i in TRa])
Xa = X1[TRa]; mu_r = Xa.float().mean(0, keepdim=True); xn = F.normalize(Xa.float() - mu_r, dim=-1); Kr = (xn @ xn.t()).double(); xn = xn.half(); del Xa, X1; torch.cuda.empty_cache()
LAMS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0); fold = torch.arange(len(TRa), device=dev) % 5; ALPHA = []; RINFO = {}
def solve(K, T, lam): return torch.linalg.solve(K + lam * K.diagonal().mean() * torch.eye(len(K), device=dev, dtype=torch.float64), T)
for j in range(2):
    Tt = torch.as_tensor(yf[:, j], device=dev, dtype=torch.float64)[:, None]; cv = []
    for lam in LAMS:
        Q = torch.zeros_like(Tt)
        for f in range(5): a_, b_ = fold != f, fold == f; Q[b_] = Kr[b_][:, a_] @ solve(Kr[a_][:, a_], Tt[a_], lam)
        cv.append(np.corrcoef(Q[:, 0].cpu().numpy(), yf[:, j])[0, 1])
    b = int(np.argmax(cv)); ALPHA.append(solve(Kr, Tt, LAMS[b])); RINFO[f's{j + 1}'] = {'lam': LAMS[b], 'cv_r': float(cv[b])}
log(f'외형 판독기 {RINFO}')
def read_app(fm):
    k = F.normalize(fm.float() - mu_r, dim=-1) @ xn.float().t(); return np.stack([(k.double() @ ALPHA[j])[:, 0].cpu().numpy() for j in range(2)], 1)

# ── P2 정렬 사상: 다른 학습 피험자 train Mixed(자기 평균 뺌) → 피험자 1 Mixed(평균 뺌)
SRC = a.srcs.split(','); XS, OI, SI, PROTO = [], [], [], {}
for s in SRC:
    ks = [i for i, k in enumerate(TR) if have(s, k)]; r = run(s, [TR[i] for i in ks], full=True, metr=False)
    PROTO[s] = r['mean'].cpu(); c = (r['fl'].float() - r['mean'].mean(0).flatten()).half().cpu(); XS.append(c); del r; OI += ks; SI += [s] * len(ks)
    log(f'P2 원천 {s} {len(ks)}')
XS = torch.cat(XS).pin_memory(); OI = torch.tensor(OI, device=dev); SIa = np.array(SI); Y1c = (XL1.float() - M1fm).half().cpu().pin_memory(); del XL1, r1; torch.cuda.empty_cache()   # 12-22 총괄 05:43: 생성과 같이 → 큰 행렬은 CPU에 두고 조각만 GPU로
def mm(A_, B_, ca=256, cb=256):   # 큰 fp16 행렬끼리 곱을 조각으로 (fp32)
    o = torch.empty(len(A_), len(B_), device=dev)
    for i in range(0, len(A_), ca):
        Ai = A_[i:i + ca].to(dev, non_blocking=True).float()
        for j in range(0, len(B_), cb): o[i:i + ca, j:j + cb] = Ai @ B_[j:j + cb].to(dev, non_blocking=True).float().t()
    return o
KS = mm(XS, XS).double(); KS = (KS + KS.t()) / 2
dmean = float(KS.diagonal().mean())
def agg(beta, idx):   # beta [n, B] (표본별) → 물체별 [1300, B]
    o = torch.zeros(len(TR), beta.shape[1], device=dev, dtype=torch.float64); o.index_add_(0, OI[idx], beta); return o
def predict(chol, idx, kx):   # kx [B, n] → 사상 출력 [B, 257 · D] (평균 뺀 공간)
    beta = torch.cholesky_solve(kx.t().double(), chol); Bo = agg(beta, idx).float().t()
    o = torch.zeros(Bo.shape[0], Y1c.shape[1], device=dev)
    for i in range(0, Y1c.shape[0], 256): o += Bo[:, i:i + 256] @ Y1c[i:i + 256].to(dev, non_blocking=True).float()
    return o
LAM2 = (0.01, 0.1, 1.0, 10.0); objf = OI % 5; cv2 = []
for lam in LAM2:
    sc = []
    for f in range(5):
        tr = torch.where(objf != f)[0]; te = torch.where(objf == f)[0]
        ch = torch.linalg.cholesky(KS[tr][:, tr] + lam * dmean * torch.eye(len(tr), device=dev, dtype=torch.float64))
        for i in range(0, len(te), 256):
            tt = te[i:i + 256]; pr = predict(ch, tr, KS[tt][:, tr].float())
            sc.append(F.cosine_similarity(pr, Y1c[OI[tt].cpu()].to(dev).float(), dim=-1).cpu())
    cv2.append(float(torch.cat(sc).mean())); log(f'P2 λ {lam} 겹 밖 cos {cv2[-1]:.4f}')
LAMP2 = LAM2[int(np.argmax(cv2))]; CH = {}
def chol_excl(sub):
    if sub not in CH:
        idx = torch.from_numpy(np.where(SIa != sub)[0]).to(dev)
        CH[sub] = (torch.linalg.cholesky(KS[idx][:, idx] + LAMP2 * dmean * torch.eye(len(idx), device=dev, dtype=torch.float64)).cpu(), idx)
    return CH[sub][0].to(dev), CH[sub][1]
def fn_p1b(em): return lambda o: o - em + M1
def fn_p2(em, sub):
    ch, idx = chol_excl(sub)
    def f(o):
        ob = o - em + M1; fb = ob.mean(1); xc = (fb - M1.mean(0)).flatten(1)
        pr = predict(ch, idx, mm(xc, XS)[:, idx]).view_as(fb)
        return ob - fb[:, None] + (M1.mean(0) + pr)[:, None]
    return f

# ── 평가 단위마다
UN = [u.split(':') for u in a.units.split(',')]; R = {}; STAT = {}
for nm, s, ls in UN:
    ks = [k for k in lst(f'{AN}/{ls}.txt') if have(s, k)]; R[nm] = {'sub': s, 'keys': ks}
    set_norm(None); r0 = run(s, ks, full=True); STAT[nm] = {'in': own_stats(s, ks), 'em': r0['mean']}
    set_norm(STAT[nm]['in']); STAT[nm]['em_a'] = run(s, ks, full=True, metr=False)['mean']; set_norm(None)
    V = {'off': r0}
    V['P1b'] = run(s, ks, fn_p1b(STAT[nm]['em']))
    V['P2'] = run(s, ks, fn_p2(STAT[nm]['em'], s))
    set_norm(STAT[nm]['in']); V['P1a'] = run(s, ks); V['P1a_P2'] = run(s, ks, fn_p2(STAT[nm]['em_a'], s)); set_norm(None)
    R[nm]['V'] = {v: {'hit': d['hit'], 'cos': d['cos'], 'app': read_app(d['fm'])} for v, d in V.items()}
    log(f'{nm} {s} {len(ks)} | ' + ' · '.join(f'{v} 범주 {np.nanmean(d["hit"]):.3f} 1−cos {np.nanmean(d["cos"]):.4f}' for v, d in V.items()))
    if a.dump:
        assert a.dump in ('P1b', 'P2', 'P1a_P2'), a.dump; od = f'{a.out}/dump_{a.dump}/{nm}'; SV_.clear()
        if a.dump == 'P1a_P2': set_norm(STAT[nm]['in'])
        d = run(s, ks, fn_p1b(STAT[nm]['em']) if a.dump == 'P1b' else fn_p2(STAT[nm]['em_a' if a.dump == 'P1a_P2' else 'em'], s), save=od); set_norm(None)
        cl = [SYN.index(k.split('/')[0]) if k.split('/')[0] in SYN else -1 for k in ks]
        np.savez(f'{od}/components.npz', name=np.array(ks), cls=np.array(cl), cls_pred=np.array(SV_['pred']), classes=np.array(SYN))
        pv = read_app(d['fm']); pv = (pv - pv.mean(0)) / pv.std(0)   # 새 피험자: 평가 입력 전체로 평균 0 · sd 1 (A20 규칙, a28_ridge --eval_sub와 같음)
        json.dump({uid(k): [float(pv[i, 0]), float(pv[i, 1])] for i, k in enumerate(ks)}, open(f'{od}/a.json', 'w'))
        kn = np.array(cl) >= 0; log(f'DUMP {a.dump} {nm} 토큰 {len(ks)} · 범주 정확도 {float((np.array(SV_["pred"])[kn] == np.array(cl)[kn]).mean()):.3f} → {od}')
if a.dump: print('A32_DUMP_DONE', flush=True); sys.exit(0)
# P3 교환: 다른 사람 j의 통계
if a.swap:
    for nm, s, ls in UN:
        ks = R[nm]['keys']; SW = {'P1a': [], 'P1b': [], 'P2': []}
        for nj, sj, _ in UN:
            if nj == nm or sj == s: continue
            set_norm(STAT[nj]['in']); SW['P1a'].append(run(s, ks)); set_norm(None)
            SW['P1b'].append(run(s, ks, fn_p1b(STAT[nj]['em']))); SW['P2'].append(run(s, ks, fn_p2(STAT[nj]['em'], s)))
        R[nm]['SW'] = {v: {'hit': np.nanmean([d['hit'] for d in L], 0), 'cos': np.nanmean([d['cos'] for d in L], 0), 'n_swap': len(L)} for v, L in SW.items()}
        log(f'P3 {nm} | ' + ' · '.join(f'{v} 교환 범주 {np.nanmean(d["hit"]):.3f} 1−cos {np.nanmean(d["cos"]):.4f}' for v, d in R[nm]['SW'].items()))

# ── 정리: 사람마다 켬 − 끔 짝 차 [95 %], 묶음(사람 평균의 평균, 사람 안 물체 재표집)
def rwithin(x, y, c):
    x, y = np.array(x, float).copy(), np.array(y, float).copy(); c = np.array(c)
    for q in set(c): m = c == q; x[m] -= x[m].mean(); y[m] -= y[m].mean()
    return float(np.corrcoef(x, y)[0, 1])
def boot_mean(d, B):
    d = d[~np.isnan(d)]; idx = rng.integers(0, len(d), (B, len(d))); return float(d.mean()), d[idx].mean(1)
OUT = {'ckpt': a.ckpt, 'level': a.level, 'srcs': SRC, 'read': RINFO, 'p2_lam': LAMP2, 'p2_cv_cos': dict(zip(map(str, LAM2), cv2)), 'units': {}}
VS = ['P1a', 'P1b', 'P2', 'P1a_P2']
pool = {v: {'hit': [], 'cos': []} for v in VS}
for nm, s, ls in UN:
    ks = R[nm]['keys']; V = R[nm]['V']; cat = [k.split('/')[0] for k in ks]; okA = np.array([uid(k) in APP for k in ks])
    yt = np.array([APP[uid(k)] if uid(k) in APP else [np.nan, np.nan] for k in ks]); U = {'sub': s, 'n': len(ks), 'off': {}, 'on': {}}
    for v in ['off'] + VS:
        e = U['off'] if v == 'off' else U['on'].setdefault(v, {})
        e.update({'acc': float(np.nanmean(V[v]['hit'])) if np.isfinite(V[v]['hit']).any() else None, 'n_acc': int(np.isfinite(V[v]['hit']).sum()),
                  '1mcos': float(np.nanmean(V[v]['cos'])) if np.isfinite(V[v]['cos']).any() else None, 'n_cos': int(np.isfinite(V[v]['cos']).sum())})
        if okA.sum() > 10: e.update({f'r_s{j + 1}': rwithin(V[v]['app'][okA, j], yt[okA, j], np.array(cat)[okA]) for j in range(2)})
    for v in VS:
        for m, sg in (('hit', 1), ('cos', -1)):   # 좋아지는 방향 = +
            d = sg * (V[v][m] - V['off'][m])
            if np.isfinite(d).sum() < 5: continue
            mu, bs = boot_mean(d, a.nboot); U['on'][v][f'd_{m}'] = [mu, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]; pool[v][m].append(bs)
    if 'SW' in R[nm]:   # 교환 − 자기 것 (+ = 교환이 더 나쁨 = 보정이 피험자 정보를 담음)
        U['swap'] = {}
        for v in ('P1a', 'P1b', 'P2'):
            sw = R[nm]['SW'][v]; U['swap'][v] = {}
            for m, sg in (('hit', 1), ('cos', -1)):
                d = sg * (V[v][m] - sw[m])
                if np.isfinite(d).sum() < 5: continue
                mu, bs = boot_mean(d, a.nboot); U['swap'][v][m] = [mu, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    OUT['units'][nm] = U
OUT['pooled'] = {}
for v in VS:
    OUT['pooled'][v] = {}
    for m in ('hit', 'cos'):
        L = pool[v][m]; bs = np.mean(L, 0); won = sum(OUT['units'][nm]['on'][v].get(f'd_{m}', [0])[0] > 0 for nm, _, _ in UN if f'd_{m}' in OUT['units'][nm]['on'][v])
        OUT['pooled'][v][m] = {'mean': float(bs.mean()), 'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], 'n_units': len(L), 'n_better': int(won),
                               'pass': bool(won >= 6 and np.percentile(bs, 2.5) > 0)}
json.dump(OUT, open(f'{a.out}/a32_diag.json', 'w'), indent=1, ensure_ascii=False)
for v in VS: log(f'묶음 {v} | ' + ' · '.join(f'{m} {OUT["pooled"][v][m]["mean"]:+.4f} [{OUT["pooled"][v][m]["ci"][0]:+.4f}, {OUT["pooled"][v][m]["ci"][1]:+.4f}] 좋아진 사람 {OUT["pooled"][v][m]["n_better"]} / {OUT["pooled"][v][m]["n_units"]} 문턱 {"통과" if OUT["pooled"][v][m]["pass"] else "못 넘음"}' for m in ('hit', 'cos')))
print('A32_DIAG_DONE', flush=True)
