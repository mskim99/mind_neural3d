# G-20 1단계 ③: 학습형 호환도 점수 s(fMRI, 후보) — 같은 UID 안 후보들의 GT IoU 순서를 쌍별 순위 손실로 배움. 기존 P-10 조건부 개발 결과
#  입력: 고정 몸통 x(G-13 trunk, 피험자 1, 학습 UID로 표준화) + 후보 특징(점유 규칙 Uni3D 1,024 + 16³ 축소 점유 4,096 → Linear 128). 작은 MLP → 점수 1
#  ⓙ fMRI + 후보 · ⓗ 후보만(x = 0) · ⓘ ⓙ에 같은 예측 category 다른 물체 x(순환) 넣기
#  5겹(UID 단위, category 층화) 바깥 OOF로 train 1,196 품질 → 전체 1,196으로 다시 학습한 머리(ⓙ · ⓗ)를 train 검증 104의 G-18 후보(K 4 · 8)에 적용
# 사용 (MinD-3D++ venv, GPU): python g20_score.py <train feat npz> <val feat npz(G-18 후보 8)> <g13 feat sub-0001.npz> <components train(P-10, 1,196)> <components val(104)> <G-20 stage0.json> <G-19f score_raw.json> <out json>
import sys, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
TRF, VAF, XF, CT, CV, S0, G19, O = sys.argv[1:9]; dev = 'cuda'; torch.manual_seed(0); rng = np.random.default_rng(0)
T = np.load(TRF); V = np.load(VAF); Xz = np.load(XF); xn = {str(k).split('/')[1]: i for i, k in enumerate(Xz['name_tr'])}
def pcat(path):
    c = np.load(path, allow_pickle=True); cl = [str(x) for x in c['classes']]; return {str(n).split('/')[-1]: cl[int(p)] for n, p in zip(c['name'], c['cls_pred'])}
PCt, PCv = pcat(CT), pcat(CV); gcat = {str(k).split('/')[1]: str(k).split('/')[0] for k in Xz['name_tr']}
Ut, Uv = [str(u) for u in T['uid']], [str(u) for u in V['uid']]
Xt = Xz['trunk_tr'][[xn[u] for u in Ut]].astype(np.float32); Xv = Xz['trunk_tr'][[xn[u] for u in Uv]].astype(np.float32)
def swap_idx(U, pc):
    s = {}
    for c in set(pc[u] for u in U):
        g = sorted(i for i, u in enumerate(U) if pc[u] == c)
        for j, i in enumerate(g): s[i] = g[(j + 1) % len(g)]
    return np.array([s[i] for i in range(len(U))])
class Head(nn.Module):
    def __init__(s, use_x=True):
        super().__init__(); s.use_x = use_x; s.ox = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 256)); s.oe = nn.Linear(1024, 256); s.oo = nn.Linear(4096, 128)
        s.mlp = nn.Sequential(nn.GELU(), nn.Dropout(0.2), nn.Linear(256 + 256 + 128 + 256, 256), nn.GELU(), nn.Linear(256, 1))
    def forward(s, x, e, o):   # x [B, 1024], e [B, K, 1024], o [B, K, 4096]
        K = e.shape[1]; hx = s.ox(x) if s.use_x else torch.zeros(len(x), 256, device=x.device); he = s.oe(e); ho = s.oo(o)
        hxe = hx[:, None].expand(-1, K, -1); return s.mlp(torch.cat([hxe, he, ho, hxe * he], -1)).squeeze(-1)   # [B, K]
def train(idx, Xs, E, OC, Y, use_x, epochs=40):
    h = Head(use_x).to(dev); opt = torch.optim.AdamW(h.parameters(), lr=1e-3, weight_decay=0.05)
    x_, e_, o_, y_ = (torch.from_numpy(a).float().to(dev) for a in (Xs, E, OC, Y))
    for ep in range(epochs):
        p = rng.permutation(idx)
        for b in range(0, len(p), 64):
            j = torch.from_numpy(p[b:b + 64]).to(dev); s = h(x_[j], e_[j], o_[j]); y = y_[j]
            d = (y[:, :, None] - y[:, None, :]); m = (d > 0.005).float(); L = (F.softplus(s[:, None, :] - s[:, :, None]) * m * d.abs()).sum() / m.sum().clamp_min(1)
            opt.zero_grad(); L.backward(); opt.step()
    h.eval(); return h
def apply(h, Xs, E, OC):
    with torch.no_grad(): return h(*(torch.from_numpy(a).float().to(dev) for a in (Xs, E, OC))).cpu().numpy()
E_t = T['emb'].astype(np.float32); E_t /= np.linalg.norm(E_t, axis=2, keepdims=True) + 1e-9; O_t = T['occ16'].astype(np.float32); Y_t = T['iou'].astype(np.float32)
E_v = V['emb'].astype(np.float32); E_v /= np.linalg.norm(E_v, axis=2, keepdims=True) + 1e-9; O_v = V['occ16'].astype(np.float32); Y_v = V['iou'].astype(np.float32)
cats = np.array([gcat[u] for u in Ut]); folds = np.zeros(len(Ut), int)
for c in set(cats):
    ii = rng.permutation(np.where(cats == c)[0]); folds[ii] = np.arange(len(ii)) % 5
sw_t = swap_idx(Ut, PCt); oof = {k: np.zeros_like(Y_t) for k in ('j', 'h', 'i')}
for f in range(5):
    tr, te = np.where(folds != f)[0], np.where(folds == f)[0]; m, sd = Xt[tr].mean(0), Xt[tr].std(0) + 1e-6; Xs = (Xt - m) / sd
    hj = train(tr, Xs, E_t, O_t, Y_t, True); hh = train(tr, Xs, E_t, O_t, Y_t, False)
    oof['j'][te] = apply(hj, Xs[te], E_t[te], O_t[te]); oof['h'][te] = apply(hh, Xs[te], E_t[te], O_t[te]); oof['i'][te] = apply(hj, Xs[sw_t[te]], E_t[te], O_t[te])
    print(f'fold {f} 끝', flush=True)
ii = np.arange(len(Ut)); R = {'train_oof': {'random': round(float(Y_t.mean()), 4), 'seed42': round(float(Y_t[:, 0].mean()), 4), 'oracle': round(float(Y_t.max(1).mean()), 4)}}
for k in ('j', 'h', 'i'): R['train_oof'][k] = round(float(Y_t[ii, oof[k].argmax(1)].mean()), 4)
print('train OOF', R['train_oof'], flush=True)
m, sd = Xt.mean(0), Xt.std(0) + 1e-6; Xs_t = (Xt - m) / sd; Xs_v = (Xv - m) / sd; hj = train(np.arange(len(Ut)), Xs_t, E_t, O_t, Y_t, True); hh = train(np.arange(len(Ut)), Xs_t, E_t, O_t, Y_t, False)
sw_v = swap_idx(Uv, PCv); S0j = json.load(open(S0)); G19s = json.load(open(G19))['per']; assert S0j['uid'] == Uv
gv = np.array([G19s['cmean002'][u]['iou'] for u in Uv]); catok = np.array([gcat[u] == PCv[u] for u in Uv]); jj = np.arange(len(Uv))
def ci(d):
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]; return [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
for K in (4, 8):
    sj = apply(hj, Xs_v, E_v[:, :K], O_v[:, :K]); sh = apply(hh, Xs_v, E_v[:, :K], O_v[:, :K]); si = apply(hj, Xs_v[sw_v], E_v[:, :K], O_v[:, :K])
    pj, ph, pi_ = Y_v[jj, sj.argmax(1)], Y_v[jj, sh.argmax(1)], Y_v[jj, si.argmax(1)]; rnd = Y_v[:, :K].mean(1)
    r = {'j_fmri_learned': round(float(pj.mean()), 4), 'h_cand_only': round(float(ph.mean()), 4), 'i_swap': round(float(pi_.mean()), 4), 'b_random': round(float(rnd.mean()), 4), 'g_catguide': round(float(gv.mean()), 4),
         'oracle': round(float(Y_v[:, :K].max(1).mean()), 4), 'pick_not42': round(float((sj.argmax(1) != 0).mean()), 3)}
    for k, ref in (('j_minus_g', gv), ('j_minus_b', rnd), ('j_minus_h', ph), ('j_minus_i', pi_)):
        d = pj - ref; r[k] = {'mean': round(float(d.mean()), 4), 'ci95': ci(d), 'catok_mean': round(float(d[catok].mean()), 4)}
    R[f'val_K{K}'] = r; R[f'val_K{K}_pick'] = sj.argmax(1).tolist(); print(f'K={K}', json.dumps(r, ensure_ascii=False), flush=True)
json.dump(R, open(O, 'w'), indent=0); print('G20_SCORE_DONE', flush=True)
