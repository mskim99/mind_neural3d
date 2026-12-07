# P-6 (12-07 총괄 인계, 사용자 확인 13:25): Perceptive가 제대로 들어가 작동하는지 — 최종 인코더(S-3 7명 체크포인트)로 추론만 해서 잼. 학습 · 생성 · 모델 값 고치기 없음
#  A1 Bank 채움 · NaN/0 행 / A2 매칭 점수 r 분포 / A3 r 1등 · 5등 안 기준 물체의 category 일치(우연 = 기준 물체 category 비율) / A4 추론 때만 온도 τ (눈금용)
#  A5 train 물체의 자기 기준 물체 r 순위 (낡은 Bank인가) / A6 Peer Contrast 크기 / A7 p · z_B로 피험자 맞히기 (가장 가까운 중심, 하나 빼고) / A8 FiLM γ · β 크기
#  B 조건 토큰 변화: ㉮ FiLM 끔 ㉯ z_B = 그 피험자 평균 ㉰ z_B = 다른 피험자 평균 (+ 같은 조건 다시 돌리기 = 잡음 바닥), 눈금 = 같은 피험자 · 같은 category · 다른 물체 / 같은 물체 · 다른 피험자 토큰 거리
#  모델의 _bank · subj_proj를 이 스크립트 안에서만 감싸서 바꿈 (prism.py 기본 동작 그대로). 감싼 _bank가 원래 _bank와 같은 값을 내는지 첫 배치에서 확인
# 실행 위치 $W/MinD-3D (src 필요). 사용: python p6_perceptive_diag.py --ckpt <model_final_4090.pt> --out <폴더>
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True); p.add_argument('--out', required=True); p.add_argument('--n_train', type=int, default=200); p.add_argument('--bs', type=int, default=8)
p.add_argument('--taus', default='0.1,0.05,0.02,0.01')
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); T0 = time.time()
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); AR = ck['args']; SUBS = ck['subs']; SYN = ck['classes']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, AR['repo']).cuda().eval(); DR = AR['data_root']; TGT = AR['tgt']; S = len(SUBS)
assert model.bank_K and model.use_film and model.mem == 'branch', 'Bank · FiLM · branch 모델만'
train_ids = [k for k in (l.strip() for l in open(f'{DR}/annotations/core_train_list.txt')) if k and os.path.exists(f'{TGT}/dino/{k.split("/")[1]}.npy')]
assert len(train_ids) == model.bank_K, f'Bank 순서 재현 실패 {len(train_ids)} vs {model.bank_K}'   # train_prism.py: OBJ = 이 순서
test_ids = [l.strip() for l in open(f'{DR}/annotations/core_test_list.txt') if l.strip()]
bank_cat = np.array([SYN.index(k.split('/')[0]) for k in train_ids]); test_cat = np.array([SYN.index(k.split('/')[0]) for k in test_ids])
tr_sel = sorted(train_ids)[:a.n_train]; tr_idx = np.array([train_ids.index(k) for k in tr_sel]); tr_cat = bank_cat[tr_idx]
print(f'[P-6] 피험자 {SUBS} · 범주 {len(SYN)} · Bank {tuple(model.bank_h.shape)} · test {len(test_ids)} · train {len(tr_sel)}', flush=True)
R = {'subs': SUBS}

# ── A1 Bank 채움
bh = model.bank_h.float()
R['A1'] = {'fill': model.bank_ok.float().mean(1).tolist(), 'nan_rows': torch.isnan(bh).any(-1).sum(1).tolist(), 'zero_rows': (bh.abs().sum(-1) == 0).sum(1).tolist(),
           'row_norm_mean': bh.norm(dim=-1).mean(1).tolist()}
print('A1', R['A1'], flush=True)

# ── 감싸기: _bank (온도 · 기록), subj_proj (z_B 바꿔 끼우기), film (γ · β 기록)
CTX = {'tau': None, 'rec': None, 'check': True}
orig_bank = model._bank
def bank_wrap(pp, subj, bank_idx, sm=None):   # 12-07 P-10: sm = 고르기 Bank 입력(Semantic 출력)이면 r만 그 공간에서
    cn = lambda x: F.normalize(x - x.mean(-1, keepdim=True), dim=-1)
    hc = model.bank_cur(pp, subj)   # 12-07 P-9: 'sv' 입력은 피험자 통계가 필요
    with torch.autocast('cuda', enabled=False):
        q = cn(hc); U = cn(model.bank_h.float()); S_, K, D = U.shape; B = q.shape[0]
        if sm is None: r = (q @ U.reshape(S_ * K, D).t()).view(B, S_, K)[torch.arange(B, device=q.device), subj]
        else: qm = cn(model.match_cur(sm, subj)); Um = cn(model.match_h.float()); r = (qm @ Um.reshape(S_ * K, -1).t()).view(B, S_, K)[torch.arange(B, device=q.device), subj]
        t0_ = model.bank_t.exp().clamp(0.01, 1.0) if hasattr(model, 'bank_t') else None; tt_ = CTX['tau'] or t0_   # P-9: 학습된 온도가 있으면 그것이 기본
        w = torch.softmax(r / tt_ if tt_ is not None else r, -1)
        A_ = torch.einsum('bk,skd->bsd', w, U); Sv = torch.einsum('bsd,skd->bsk', A_, U)
        mine = Sv[torch.arange(B, device=q.device), subj]; pv = mine - (Sv.sum(1) - mine) / (S_ - 1)
        ent = -(w * torch.log(w.clamp_min(1e-30))).sum(-1)
    if CTX['check']:
        pv0 = orig_bank(pp, subj, bank_idx, sm)[0]; err = float((pv - pv0).abs().max() / pv0.abs().max())
        print(f'[check] 감싼 _bank vs 원래 _bank 최대 상대 차 {err:.2e}', flush=True); assert err < 1e-5; CTX['check'] = False
    if CTX['rec'] is not None: CTX['rec'].append({'r': r.cpu(), 'w': w.cpu(), 'mine': mine.cpu(), 'pv': pv.cpu()})
    return pv, {'bank_w_ent_b': ent, 'bank_w_max_b': w.max(-1).values}
model._bank = bank_wrap
class ZOver(nn.Module):
    def __init__(s, base): super().__init__(); s.base = base; s.z = None
    def forward(s, x): h = s.base(x); return h if s.z is None else s.z.to(device=h.device, dtype=h.dtype)
model.subj_proj = ZOver(model.subj_proj)
FILM = []
model.film.register_forward_hook(lambda m, i, o: FILM.append(o.detach().float().cpu()))

def load(sub, ks): return torch.from_numpy(np.stack([np.load(f'{DR}/{sub}/npy_data/{k}.npy').astype(np.float32)[FRAMES] for k in ks])).cuda()
def run(ids, si, zfun=None, film=True, tau=None, keep=False, ref=None):
    """ids를 피험자 si로 통과. 돌려줌: zb [N,256], cls [N], film [N,2dc], rec(r · w · mine · pv), tok(keep이면 fp16 CPU), dl(ref와 토큰 거리 · 상대 · 코사인)"""
    CTX['tau'] = tau; CTX['rec'] = []; FILM.clear(); model.use_film = film; o = {'zb': [], 'cls': [], 'tok': [], 'd': [], 'rel': [], 'cos': []}
    for i in range(0, len(ids), a.bs):
        ks = ids[i:i + a.bs]; x = load(SUBS[si], ks); fi = torch.tensor(FRAMES).expand(len(ks), -1).cuda()
        model.subj_proj.z = zfun(i, len(ks)) if zfun else None
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x, fi, torch.full((len(ks),), si, dtype=torch.long, device='cuda'))
        t = out['cond_tokens'].float()
        o['zb'].append(out['z_B'].float().cpu()); o['cls'].append((out['sem_clip'].float() @ model.prototypes.t()).argmax(-1).cpu())
        if keep: o['tok'].append(t.half().cpu())
        if ref is not None:
            t0 = ref[i:i + len(ks)].cuda().float(); dd = (t - t0).flatten(1).norm(dim=-1)
            o['d'].append(dd.cpu()); o['rel'].append((dd / t0.flatten(1).norm(dim=-1)).cpu()); o['cos'].append(F.cosine_similarity(t.flatten(1), t0.flatten(1), dim=-1).cpu())
    model.subj_proj.z = None; model.use_film = True
    res = {k: torch.cat(v) for k, v in o.items() if v}
    rec = CTX['rec']; CTX['rec'] = None
    if rec: res.update({k: torch.cat([r_[k] for r_ in rec]) for k in rec[0]})
    if FILM: res['film'] = torch.cat(FILM)
    return res

# ── 원래 그대로: test 7명 (토큰 보관) · train 200 (r만)
base = [run(test_ids, si, keep=True) for si in range(S)]
print(f'[base] test 끝 {time.time() - T0:.0f}s', flush=True)
trn = [run(tr_sel, si) for si in range(S)]
print(f'[base] train 끝 {time.time() - T0:.0f}s', flush=True)
acc = [float((b['cls'].numpy() == test_cat).mean()) for b in base]; R['sem_acc'] = acc
TL = []   # 12-07 P-9: 조건 토큰 vs 정답 DINO 토큰 (학습 손실과 같은 MSE · 1 − cos, 토큰마다)
for si, b in enumerate(base):
    y = torch.from_numpy(np.stack([np.load(f'{TGT}/dino/{k.split("/")[1]}.npy') for k in test_ids])).float(); x = b['tok'].float()
    TL.append({'mse': float(((x - y) ** 2).mean()), 'one_minus_cos': float((1 - F.cosine_similarity(x, y, dim=-1)).mean())})
R['tok_loss'] = TL; R['tau_trained'] = float(model.bank_t.exp().clamp(0.01, 1.0)) if hasattr(model, 'bank_t') else None
W0 = torch.stack([b['w'] for b in base]); R['w_actual'] = {'w_ent': float(-(W0 * W0.clamp_min(1e-30).log()).sum(-1).mean()), 'w_max': float(W0.max(-1).values.mean()),
    'w_cat': [float((b['w'] * torch.from_numpy(bank_cat[None] == test_cat[:, None]).float()).sum(-1).mean()) for b in base]}
print('TOKLOSS', TL, 'tau', R['tau_trained'], 'w', {k: (v if not isinstance(v, list) else round(float(np.mean(v)), 4)) for k, v in R['w_actual'].items()}, flush=True)

# ── A2 r 분포 · A3 category 일치
def rstats(r):
    return {'mean': float(r.mean(1).mean()), 'std': float(r.std(1).mean()), 'max_minus_median': float((r.max(1).values - r.median(1).values).mean()), 'max': float(r.max(1).values.mean())}
R['A2'] = {'test': [rstats(b['r']) for b in base], 'train': [rstats(t['r']) for t in trn]}
A3 = []
for b in base:
    top = b['r'].topk(5, dim=1).indices.numpy(); m1 = (bank_cat[top[:, 0]] == test_cat).mean(); m5 = (bank_cat[top] == test_cat[:, None]).mean()
    chance = np.mean([(bank_cat == c).mean() for c in test_cat]); A3.append({'top1': float(m1), 'top5': float(m5), 'chance': float(chance), 'top1_over_chance': float(m1 / chance)})
R['A3'] = A3; print('A3', A3, flush=True)

# ── A5 train 물체: 자기 기준 물체의 r 순위 (1 = 가장 높음, K = 1300)
A5 = []
for t in trn:
    r = t['r']; ro = r[torch.arange(len(tr_idx)), torch.from_numpy(tr_idx)]; rank = (r > ro[:, None]).sum(1) + 1
    oth = r.clone(); oth[torch.arange(len(tr_idx)), torch.from_numpy(tr_idx)] = -9
    A5.append({'rank_median': float(rank.float().median()), 'rank_mean': float(rank.float().mean()), 'top1_frac': float((rank == 1).float().mean()), 'top1pct_frac': float((rank <= 13).float().mean()),
               'r_own_mean': float(ro.mean()), 'r_other_max_mean': float(oth.max(1).values.mean()), 'r_other_median_mean': float(r.median(1).values.mean())})
R['A5'] = A5; print('A5', A5, flush=True)

# ── A6 Peer Contrast 크기 · p 분산
P = torch.stack([b['pv'] for b in base]); M = torch.stack([b['mine'] for b in base])          # [S, 104, K]
R['A6'] = {'dS_over_S': [float((P[s].norm(dim=-1) / M[s].norm(dim=-1)).mean()) for s in range(S)], 'p_norm': [float(P[s].norm(dim=-1).mean()) for s in range(S)],
           'p_between_obj_var': [float(P[s].var(0).sum()) for s in range(S)], 'p_subj_mean_sq': [float(P[s].mean(0).pow(2).sum()) for s in range(S)]}
allp = P.flatten(0, 1); tot = float(allp.var(0).sum()); within = float(sum(P[s].var(0, unbiased=False).sum() for s in range(S)) / S)
R['A6']['within_subj_var_frac'] = within / float(allp.var(0, unbiased=False).sum())

# ── A7 피험자 맞히기: 가장 가까운 피험자 중심 (자기 물체는 자기 중심에서 뺌)
def loo_nc(X):   # X [S, N, d]
    Sn, N, _ = X.shape; c = X.mean(1); hit = 0
    for s in range(Sn):
        for n in range(N):
            cs = c.clone(); cs[s] = (c[s] * N - X[s, n]) / (N - 1); hit += int((cs - X[s, n]).norm(dim=-1).argmin() == s)
    return hit / (Sn * N)
ZB = torch.stack([b['zb'] for b in base])
R['A7'] = {'p_acc': loo_nc(P), 'zB_acc': loo_nc(ZB), 'chance': 1 / S}; print('A7', R['A7'], flush=True)

# ── A8 FiLM 크기
FL = torch.cat([b['film'] for b in base]); g, bt = FL.chunk(2, -1)
R['A8'] = {'gamma_absmean': float(g.abs().mean()), 'beta_absmean': float(bt.abs().mean()), 'gamma_absmean_subj': [float(b['film'].chunk(2, -1)[0].abs().mean()) for b in base],
           'beta_absmean_subj': [float(b['film'].chunk(2, -1)[1].abs().mean()) for b in base],
           'film_w_absmean': float(model.film.weight.abs().mean()), 'film_w_fro': float(model.film.weight.norm()), 'film_b_absmean': float(model.film.bias.abs().mean()),
           'zB_absmean': float(ZB.abs().mean())}
print('A8', R['A8'], flush=True)

# ── 눈금: 같은 피험자 · 같은 category · 다른 물체 / 같은 물체 · 다른 피험자 (원래 토큰끼리)
sc_cat, sc_sub = [], []
for s in range(S):
    X = base[s]['tok'].cuda().float().flatten(1); dd = torch.cdist(X, X).cpu().numpy(); same = (test_cat[:, None] == test_cat[None]) & ~np.eye(len(test_ids), dtype=bool)
    sc_cat.append(float(dd[np.triu(same)].mean())); del X
for n in range(len(test_ids)):
    X = torch.stack([base[s]['tok'][n] for s in range(S)]).cuda().float().flatten(1); dd = torch.cdist(X, X).cpu().numpy(); sc_sub.append(dd[np.triu_indices(S, 1)].mean())
tnorm = float(np.mean([base[s]['tok'].float().flatten(1).norm(dim=-1).mean() for s in range(S)]))
R['scale'] = {'same_subj_same_cat_diff_obj': sc_cat, 'same_obj_diff_subj': float(np.mean(sc_sub)), 'token_norm_mean': tnorm}
print('scale', R['scale'], flush=True)

# ── B 조건 + 잡음 바닥 · A4 온도
zmean = ZB.mean(1)                                                              # [S, 256] 피험자 평균 z_B
num = [int(s[-2:]) for s in SUBS]; other = {si: (num.index(8) if num[si] == 1 else num.index(1) if num[si] == 8 else si + 1) for si in range(S)}
R['B_other_map'] = {SUBS[k]: SUBS[v] for k, v in other.items()}
conds = {'repeat': dict(), 'film_off': dict(film=False), 'zB_subj_mean': dict(zfun='own'), 'zB_other_subj': dict(zfun='other')}
conds.update({f'tau_{t}': dict(tau=float(t)) for t in a.taus.split(',')})
B = {}
for cn_, kw in conds.items():
    rows = []
    for si in range(S):
        kw2 = dict(kw); z = kw2.pop('zfun', None)
        zf = (lambda i, n, si=si: zmean[si].expand(n, -1)) if z == 'own' else (lambda i, n, si=si: zmean[other[si]].expand(n, -1)) if z == 'other' else None
        o = run(test_ids, si, zfun=zf, ref=base[si]['tok'], **kw2)
        row = {'d_mean': float(o['d'].mean()), 'rel_mean': float(o['rel'].mean()), 'cos_mean': float(o['cos'].mean()), 'ratio_to_same_cat': float(o['d'].mean() / sc_cat[si]),
               'ratio_to_same_obj': float(o['d'].mean() / np.mean(sc_sub)), 'cls_changed': int((o['cls'] != base[si]['cls']).sum()),
               'zB_rel': float(((o['zb'] - base[si]['zb']).norm(dim=-1) / base[si]['zb'].norm(dim=-1)).mean())}
        if 'w' in o and kw2.get('tau'):
            w = o['w']; row.update({'w_ent': float(-(w * w.clamp_min(1e-30).log()).sum(-1).mean()), 'w_max': float(w.max(-1).values.mean()),
                                    'w_cat_match': float((w * torch.from_numpy(bank_cat[None] == test_cat[:, None]).float()).sum(-1).mean())})
        rows.append(row)
    B[cn_] = rows; print(f'[B] {cn_} {time.time() - T0:.0f}s | 같은 category 눈금 대비 {np.mean([r_["ratio_to_same_cat"] for r_ in rows]):.4f} | rel {np.mean([r_["rel_mean"] for r_ in rows]):.5f}', flush=True)
w0 = torch.stack([b['w'] for b in base])
R['A4_tau1'] = {'w_ent': float(-(w0 * w0.clamp_min(1e-30).log()).sum(-1).mean()), 'w_max': float(w0.max(-1).values.mean()),
                'w_cat_match': float(np.mean([(b['w'] * torch.from_numpy(bank_cat[None] == test_cat[:, None]).float()).sum(-1).mean() for b in base])), 'uniform_ent': float(np.log(model.bank_K))}
R['B'] = B
json.dump(R, open(f'{a.out}/p6_results.json', 'w'), indent=1, ensure_ascii=False)
np.savez(f'{a.out}/p6_arrays.npz', zb=ZB.numpy(), p=P.numpy(), r_test=torch.stack([b['r'] for b in base]).numpy(), r_train=torch.stack([t['r'] for t in trn]).numpy(),
         film=FL.numpy(), test_cat=test_cat, bank_cat=bank_cat, tr_idx=tr_idx, tr_cat=tr_cat, cls_base=torch.stack([b['cls'] for b in base]).numpy(), subs=np.array(SUBS), classes=np.array(SYN))
print(f'P6_DONE {time.time() - T0:.0f}s', flush=True)
