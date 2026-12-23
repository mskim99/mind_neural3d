# -*- coding: utf-8 -*-
# A54 (총괄 인계 12-23, 사용자 확인 10:40): 새 앞단(front=none) 1명 모델(피험자 1)에서 새 사람 보정 — a32_diag.py --level vit 와 같은 식
#   off / P1a(입력 표준화를 자기 평가 입력 통계로) / P1b(ViT 인코더 출력 평균을 피험자 1 train 평균으로) / P2(P1b 뒤 정렬 사상) / P1a_P2
#  a32_diag와 다른 것: ① front=none은 shared를 안 거침 → Mixed · 외형 판독 · 교환 뺌 ② --holdout n이면 범주마다 목록 끝 n개(train_prism과 같은 규칙)를 Bank · 정렬 · 통계에서 빼고 그 물체로 평가
#   ③ λ도 평가하는 사람을 뺀 자료로만 고름(사람마다) ④ 묶음 구간 = 여섯 사람이 같은 물체를 봤으므로 물체를 함께 재표집
#  --mode pick: 여섯 명을 한 명씩 새 사람으로 → 표 · 고르는 규칙 / own: 피험자 1 본인 토큰 저장(저장본 대조용) / dump: 단위마다 off · --variant 토큰 + components (정확도 안 찍음)
import os, sys, csv, json, argparse, time, numpy as np, torch
import torch.nn.functional as F
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'prism', 'tgt', 'out', 'enc'): p.add_argument('--' + k, required=True)   # enc = 이 서버의 ukb_encoder.pt (체크포인트에는 4090 경로가 적혀 있음)
p.add_argument('--mode', choices=['pick', 'own', 'dump'], required=True); p.add_argument('--holdout', type=int, default=0)
p.add_argument('--srcs', default='sub-0002,sub-0003,sub-0005,sub-0006,sub-0007,sub-0008')
p.add_argument('--units', default=''); p.add_argument('--variant', default=''); p.add_argument('--hold_csv', default='')
p.add_argument('--bs', type=int, default=8); p.add_argument('--nboot', type=int, default=20000)
a = p.parse_args(); sys.path.insert(0, a.prism); sys.path.insert(0, '.'); dev = 'cuda'; os.makedirs(a.out, exist_ok=True); t0 = time.time()
from prism import build_from_ckpt
torch.manual_seed(0); rng = np.random.default_rng(0)
uid = lambda k: str(k).split('/')[-1]; cat = lambda k: k.split('/')[0]
lst = lambda f: [l.strip() for l in open(f) if l.strip()]
AN = os.path.join(a.data_root, 'annotations'); FR = list(range(2, 8))
def log(s): print(f'[{time.time() - t0:6.0f}s] {s}', flush=True)
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); SUBS = ck['subs']; SYN = [str(c) for c in ck['classes']]; AR = ck['args']
assert SUBS == ['sub-0001'] and AR['front'] == 'none' and int(AR['holdout'] or 0) == a.holdout, (SUBS, AR.get('front'), AR.get('holdout'))
if a.mode == 'pick': assert a.holdout > 0
assert all(os.path.basename(q) == os.path.basename(a.enc) for q in ck['enc_paths']); ck['enc_paths'] = [a.enc] * len(ck['enc_paths'])
model = build_from_ckpt(ck, a.repo).cuda().eval(); assert model.feat_norm and model.front == 'none'; si = 0
log(f'ckpt {a.ckpt} step {ck.get("step")} front {model.front} holdout {AR["holdout"]}')
MU0, SD0 = model.feat_mu[si].clone(), model.feat_sd[si].clone(); HOOK = {'fn': None}; CAP = {}; ENC0 = model.encode_frames
def enc_hk(x, sb):   # ViT 인코더 출력 [B, T, 257, D] (feat_norm 앞)
    o = ENC0(x, sb)
    if HOOK['fn'] is not None: o = HOOK['fn'](o.float()).to(o.dtype)
    CAP['v'] = o.detach(); return o
model.encode_frames = enc_hk
have = lambda sub, k: os.path.exists(os.path.join(a.data_root, sub, 'npy_data', k + '.npy'))
load = lambda sub, ks: torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FR] for k in ks])).cuda()
def set_norm(st): model.feat_mu[si], model.feat_sd[si] = (MU0, SD0) if st is None else st

@torch.no_grad()
def run(sub, keys, fn=None, metr=False, save=None):
    HOOK['fn'] = fn; hit, cos, fl, pred = [], [], [], []; acc = None
    if save: os.makedirs(f'{save}/tokens', exist_ok=True)
    for i in range(0, len(keys), a.bs):
        ks = keys[i:i + a.bs]; x = load(sub, ks); B = len(ks)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x, torch.tensor(FR).expand(B, -1).cuda(), torch.full((B,), si, dtype=torch.long, device=dev))
        L_ = CAP['v'].float(); fl.append(L_.mean(1).flatten(1).half()); acc = L_.sum(0) if acc is None else acc + L_.sum(0)
        pr = (out['sem_clip'].float() @ model.prototypes.float().t()).argmax(-1).cpu().tolist(); pred += pr
        for j, k in enumerate(ks):
            if save: np.save(f'{save}/tokens/{uid(k)}.npy', out['cond_tokens'][j].float().half().cpu().numpy())
            if metr:
                hit.append(float(pr[j] == SYN.index(cat(k))))
                t = torch.from_numpy(np.load(os.path.join(a.tgt, 'dino', uid(k) + '.npy'))).cuda().float(); cos.append(float((1 - F.cosine_similarity(out['cond_tokens'][j].float(), t, dim=-1)).mean()))
    HOOK['fn'] = None
    return {'hit': np.array(hit), 'cos': np.array(cos), 'fl': torch.cat(fl), 'mean': acc / len(keys), 'pred': pred}
@torch.no_grad()
def own_stats(sub, keys):   # infer_prism.py --own_stats와 같은 식 (프레임 2 ~ 7 각각이 표본)
    n_ = 0; s1 = torch.zeros(257, 1024, device=dev, dtype=torch.float64); s2 = torch.zeros_like(s1)
    for i in range(0, len(keys), 16):
        x = load(sub, keys[i:i + 16])
        with torch.autocast('cuda', dtype=torch.bfloat16): t = ENC0(x, torch.full((len(x),), si, dtype=torch.long, device=dev)).float().flatten(0, 1).double()
        s1 += t.sum(0); s2 += (t * t).sum(0); n_ += len(t)
    mu = s1 / n_; return mu.float(), ((s2 / n_ - mu * mu).clamp_min(0).sqrt() + 1e-6).float()
def comp(od, ks, pred):
    cl = [SYN.index(cat(k)) if cat(k) in SYN else -1 for k in ks]
    np.savez(f'{od}/components.npz', name=np.array(ks), cls=np.array(cl), cls_pred=np.array(pred), classes=np.array(SYN))

if a.mode == 'own':
    ks = [k for k in lst(f'{AN}/core_test_list.txt') if have('sub-0001', k)]; r = run('sub-0001', ks, save=f'{a.out}/own', metr=True); comp(f'{a.out}/own', ks, r['pred'])
    json.dump({'n': len(ks), 'tok_1mcos': float(r['cos'].mean()), 'sem_acc': float(r['hit'].mean())}, open(f'{a.out}/own.json', 'w')); log(f'OWN {open(f"{a.out}/own.json").read()}'); print('A54_OWN_DONE', flush=True); sys.exit(0)

ALL = lst(f'{AN}/core_train_list.txt'); HOLD = []
if a.holdout:
    by = {}
    for k in ALL: by.setdefault(cat(k), []).append(k)
    H = {k for v in by.values() for k in v[-a.holdout:]}; HOLD = [k for k in ALL if k in H]
TR = [k for k in ALL if k not in set(HOLD)]; SRC = a.srcs.split(',')
assert all(have(s, k) for s in ['sub-0001'] + SRC for k in ALL); log(f'학습 물체 {len(TR)} · 검증 {len(HOLD)}')
if a.hold_csv:   # 학습 때 적힌 검증 물체 목록 · 본인 맞힘과 대조
    R_ = list({r['key']: r for r in csv.DictReader(open(a.hold_csv)) if r['step'] == '10000'}.values()); assert {r['key'] for r in R_} == set(HOLD)   # 마지막 step은 두 번 적혀 있음 (정기 + 끝)
    d = run('sub-0001', HOLD, metr=True); log(f'검증 목록 같음 | 피험자 1 본인 범주 {d["hit"].mean():.4f} (학습 기록 {np.mean([float(r["hit"]) for r in R_]):.4f}) · 1−cos {d["cos"].mean():.4f} (기록 {np.mean([float(r["tok_cos"]) for r in R_]):.4f})')
r1 = run('sub-0001', TR); M1 = r1['mean']; Y = r1['fl'].float() - M1.mean(0).flatten(); Kyy = (Y @ Y.t()).double(); Yh = Y.half(); del Y, r1
XS, SI = [], []
for s in SRC: r = run(s, TR); XS.append((r['fl'].float() - r['mean'].mean(0).flatten()).half()); SI += [s] * len(TR); del r; log(f'원천 {s} {len(TR)}')
XS = torch.cat(XS); SIa = np.array(SI); OI = torch.arange(len(TR), device=dev).repeat(len(SRC)); n = len(TR)
def mm(A_, B_, c=256):
    o = torch.empty(len(A_), len(B_), device=dev)
    for i in range(0, len(A_), c):
        for j in range(0, len(B_), c): o[i:i + c, j:j + c] = A_[i:i + c].float() @ B_[j:j + c].float().t()
    return o
KS = mm(XS, XS).double(); KS = (KS + KS.t()) / 2
def fac(idx, lam): K = KS[idx][:, idx]; return torch.linalg.cholesky(K + lam * dm(idx) * torch.eye(len(idx), device=dev, dtype=torch.float64))
def dm(idx): return KS.diagonal()[idx].mean()
def weights(ch, idx, kx):   # kx [B, |idx|] → 피험자 1 물체 가중 [B, n]
    b = torch.cholesky_solve(kx.t().double(), ch); o = torch.zeros(n, b.shape[1], device=dev, dtype=torch.float64); o.index_add_(0, OI[idx], b); return o.t()
LAM2 = (0.01, 0.1, 1.0, 10.0); LAMI = {}
def fit(excl):   # excl: 뺄 사람('' = 없음). λ = 물체 5겹(i % 5) 겹 밖 cos 최고, 그 사람을 뺀 자료로만
    idx = torch.from_numpy(np.where(SIa != excl)[0]).to(dev); of = OI[idx] % 5; cv = []
    for lam in LAM2:
        sc = []
        for f in range(5):
            tr, te = idx[of != f], idx[of == f]; W = weights(fac(tr, lam), tr, KS[te][:, tr]); q = OI[te]
            sc.append((W * Kyy[q]).sum(1) / ((W @ Kyy) * W).sum(1).clamp_min(1e-12).sqrt() / Kyy.diagonal()[q].sqrt())
        cv.append(float(torch.cat(sc).mean()))
    lam = LAM2[int(np.argmax(cv))]; LAMI[excl or 'none'] = {'lam': lam, 'cv_cos': dict(zip(map(str, LAM2), cv)), 'n_src': int(len(idx)), 'src': sorted(set(SIa[idx.cpu().numpy()]))}
    return fac(idx, lam), idx
def fn_p1b(em): return lambda o: o - em + M1
def fn_p2(em, F_):
    ch, idx = F_
    def f(o):
        ob = o - em + M1; fb = ob.mean(1); W = weights(ch, idx, mm((fb - M1.mean(0)).flatten(1), XS)[:, idx]).float()
        return ob - fb[:, None] + (M1.mean(0) + (W @ Yh.float()).view_as(fb))[:, None]
    return f
VS = ['P1a', 'P1b', 'P2', 'P1a_P2']
def variant(v, s, ks, em, st, F_, **kw):
    if v in ('P1a', 'P1a_P2'): set_norm(st)
    r = run(s, ks, {'P1a': None, 'off': None, 'P1b': fn_p1b(em)}.get(v, fn_p2(em, F_) if 'P2' in v else None), **kw); set_norm(None); return r

if a.mode == 'dump':
    assert a.variant in VS and a.units; F_ = fit('')
    for u in a.units.split(','):
        nm, s, ls = u.split(':'); assert s not in SRC; ks = [k for k in lst(f'{AN}/{ls}.txt') if have(s, k)]
        for v in ('off', a.variant):
            od = f'{a.out}/{nm}_{"off" if v == "off" else "on"}'
            if v == 'off': r = run(s, ks, save=od); em = r['mean']; st = own_stats(s, ks)
            else: r = variant(v, s, ks, em, st, F_, save=od)
            comp(od, ks, r['pred']); log(f'DUMP {nm} {v} 토큰 {len(ks)} → {od}')
    json.dump({'ckpt': a.ckpt, 'variant': a.variant, 'lam': LAMI, 'srcs': SRC, 'n_obj': n}, open(f'{a.out}/dump.json', 'w'), indent=1); print('A54_DUMP_DONE', flush=True); sys.exit(0)

# ── pick
R = {}; OB = {'hold': HOLD}
for s in SRC:
    F_ = fit(s); assert s not in LAMI[s]['src']; r0 = run(s, HOLD, metr=True); st = own_stats(s, HOLD); V = {'off': r0}
    for v in VS: V[v] = variant(v, s, HOLD, r0['mean'], st, F_, metr=True)
    R[s] = V; log(f'{s} λ {LAMI[s]["lam"]} | ' + ' · '.join(f'{v} 범주 {d["hit"].mean():.3f} 1−cos {d["cos"].mean():.4f}' for v, d in V.items()))
OUT = {'ckpt': a.ckpt, 'n_train': n, 'n_hold': len(HOLD), 'lam': LAMI, 'units': {s: {v: {'acc': float(d['hit'].mean()), '1mcos': float(d['cos'].mean())} for v, d in V.items()} for s, V in R.items()}, 'pooled': {}}
bo = rng.integers(0, len(HOLD), (a.nboot, len(HOLD))); bs_ = rng.integers(0, len(SRC), (a.nboot, len(SRC)))
for v in VS:
    e = OUT['pooled'][v] = {'acc': float(np.mean([R[s][v]['hit'].mean() for s in SRC])), '1mcos': float(np.mean([R[s][v]['cos'].mean() for s in SRC]))}
    for m, sg in (('hit', 1), ('cos', -1)):   # + = 좋아짐
        D = sg * np.stack([R[s][v][m] - R[s]['off'][m] for s in SRC]); b1 = D.mean(0)[bo].mean(1)
        b2 = np.concatenate([D[bs_[i:i + 500]].mean(1)[np.arange(len(bs_[i:i + 500]))[:, None], bo[i:i + 500]].mean(1) for i in range(0, a.nboot, 500)])
        q = lambda b: [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
        e[f'd_{m}'] = {'mean': float(D.mean()), 'ci_obj': q(b1), 'ci_sub_obj': q(b2), 'n_better': int((D.mean(1) > 0).sum()), 'per_sub': dict(zip(SRC, D.mean(1).tolist()))}
OUT['pooled']['off'] = {'acc': float(np.mean([R[s]['off']['hit'].mean() for s in SRC])), '1mcos': float(np.mean([R[s]['off']['cos'].mean() for s in SRC]))}
top = max(OUT['pooled'][v]['acc'] for v in VS); near = [v for v in VS if OUT['pooled'][v]['acc'] >= top - 0.01 - 1e-9]   # 규칙: 1등과 0.01 안쪽이면 조건 토큰 개선이 큰 쪽
pick = max(near, key=lambda v: OUT['pooled'][v]['d_cos']['mean']); OUT['near'] = near; OUT['pick'] = pick; OUT['go'] = bool(OUT['pooled'][pick]['acc'] > OUT['pooled']['off']['acc'])
np.savez(f'{a.out}/pick_perobj.npz', keys=np.array(HOLD), subs=np.array(SRC), **{f'{v}_{m}': np.stack([R[s][v][m] for s in SRC]) for v in ['off'] + VS for m in ('hit', 'cos')})
json.dump(OUT, open(f'{a.out}/pick.json', 'w'), indent=1, ensure_ascii=False)
for v in VS: e = OUT['pooled'][v]; log(f'묶음 {v} 범주 {e["acc"]:.4f} | ' + ' · '.join(f'{m} {e["d_" + m]["mean"]:+.4f} 물체 {np.round(e["d_" + m]["ci_obj"], 4).tolist()} 사람+물체 {np.round(e["d_" + m]["ci_sub_obj"], 4).tolist()} 오른 사람 {e["d_" + m]["n_better"]}/6' for m in ('hit', 'cos')))
log(f'끔 범주 {OUT["pooled"]["off"]["acc"]:.4f} 1−cos {OUT["pooled"]["off"]["1mcos"]:.4f} | 0.01 안쪽 {near} → 고름 {pick} · 끔보다 높음 {OUT["go"]}'); print('A54_PICK_DONE', flush=True)
