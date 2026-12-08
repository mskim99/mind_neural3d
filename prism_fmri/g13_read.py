# G-13 (12-08 총괄 인계, 사용자 확인 11:23): 인코더 특징에서 GT 구조 잠재(TRELLIS 형상 VAE 16³×8)가 범주 평균보다 더 읽히나 (학습 없음)
#  meshgen venv, GPU 하나. 입력 = g13_feat.py 출력 <feat>/<sub>.npz + GT 구조 잠재 <zgt>/<uid>.npy (v4_train.py encz) + GT 64³ 점유 <tgt>/voxels
#  정답: 잠재 32,768차원 → train 물체로만 PCA, 계수 k개(64 · 256)
#  읽기: 특징(train 평균 · 표준편차로 표준화, 이어 붙일 때는 묶음마다 1/√차원) → 선형 커널 릿지, λ는 train 안 5겹 교차검증(계수 MSE)으로만
#        → test 계수 예측 → 잠재 복원 → 얼린 형상 VAE 디코더 > 0 → 64³ 점유 → GT 점유(encz와 같은 축 바꿈)와 IoU (+ 위축 둘레 90° 회전 4개 중 최대)
#  기준선: ⓐ 같은 범주 train 잠재 평균 ⓑ 전체 train 평균 잠재 ⓒ PCA 상한(GT 잠재를 k개로 줄였다 되살림) ⓓ GT 잠재 그대로 디코딩(확인용)
#  나머지 상관: test에서 정답 · 예측 계수 모두 범주 평균을 빼고, 상위 m개 계수의 물체 방향 상관 평균. p = 범주 안에서 물체를 섞은 순열 1,000번
#  → <out>/g13.json, <out>/occ5/<sub>_<what>_k<k>_<uid8>.npy (다섯 물체 점유, packbits)
import os, sys, glob, json, time, argparse, numpy as np
p = argparse.ArgumentParser()
for k in ('feat', 'zgt', 'tgt', 'out', 'trellis_repo', 'five'): p.add_argument('--' + k, required=True)
p.add_argument('--subs', default='sub-0001,sub-0006'); p.add_argument('--ks', default='64,256'); p.add_argument('--top', type=int, default=10)
p.add_argument('--nperm', type=int, default=1000); p.add_argument('--seed', type=int, default=0)
a = p.parse_args(); os.makedirs(f'{a.out}/occ5', exist_ok=True); T0 = time.time(); rng = np.random.default_rng(a.seed)
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers')
import torch
sys.path.insert(0, a.trellis_repo)
from trellis import models as TM
snaps = sorted(glob.glob(os.path.join(os.environ.get('HF_HOME', ''), 'hub', 'models--microsoft--TRELLIS-image-large', 'snapshots', '*', 'pipeline.json')))
assert snaps, 'HF 캐시에 TRELLIS-image-large 없음'
dec = TM.from_pretrained(os.path.join(os.path.dirname(snaps[-1]), 'ckpts', 'ss_dec_conv3d_16l8_fp16')).cuda().eval()
dev = 'cuda'; KS = [int(k) for k in a.ks.split(',')]; FEATS = ['trunk', 'sem', 'var', 'cat', 'ctx']
LAMS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
FIVE = [l.split()[0] for l in open(a.five) if l.strip()]

def gt_occ(u):   # noqa
    g = np.unpackbits(np.load(f'{a.tgt}/voxels/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
    return np.flip(g.transpose(0, 2, 1), axis=1)            # (x, y, z) → (x, −z, y) = encz와 같음
NTOP = None   # 12-08 고침: 평균 쪽으로 줄어든 잠재(릿지 예측 · 범주 평균)는 디코더 > 0이면 거의 비어 IoU가 0이 됨
               # → 모든 행에 같은 규칙: 로짓 상위 NTOP개 칸 = 점유 (NTOP = 피험자 train GT 점유 칸 수 중앙값, test 정보 안 씀). > 0 결과도 같이 남김
@torch.no_grad()
def decode(Z, top=True):   # Z [n, 32768] → 점유 [n, 64, 64, 64] bool
    out = []
    for i in range(0, len(Z), 16):
        z = torch.as_tensor(Z[i:i + 16], dtype=torch.float32, device=dev).view(-1, 8, 16, 16, 16); lg = dec(z)[:, 0].float().flatten(1)
        if top: o = torch.zeros_like(lg, dtype=torch.bool); o.scatter_(1, lg.topk(NTOP, dim=1).indices, True)
        else: o = lg > 0
        out.append(o.view(-1, 64, 64, 64).cpu().numpy())
    return np.concatenate(out)
def iou(A, B): return np.array([(x & y).sum() / max((x | y).sum(), 1) for x, y in zip(A, B)])
def iou_rot(O, G): return np.array([max((g & np.rot90(o, k, axes=(0, 1))).sum() / max((g | np.rot90(o, k, axes=(0, 1))).sum(), 1) for k in range(4)) for o, g in zip(O, G)])
def summ(O, G): i, r = iou(O, G), iou_rot(O, G); return {'iou': round(float(i.mean()), 4), 'iou_rot': round(float(r.mean()), 4), 'per': i.round(4).tolist()}

def krr(Xtr, Xte, Y):   # 선형 커널 릿지, λ = 5겹 CV (MSE). Xtr/Xte 표준화된 numpy
    Xt = torch.as_tensor(Xtr, device=dev, dtype=torch.float64); Xe = torch.as_tensor(Xte, device=dev, dtype=torch.float64); Yt = torch.as_tensor(Y, device=dev, dtype=torch.float64)
    K = Xt @ Xt.T / Xt.shape[1]; Ke = Xe @ Xt.T / Xt.shape[1]; n = len(K); sc = K.diagonal().mean(); fold = torch.arange(n, device=dev) % 5
    perm = torch.as_tensor(np.random.default_rng(0).permutation(n), device=dev); fold = fold[perm.argsort()]
    def solve(KK, YY, lam):
        my = YY.mean(0); return torch.linalg.solve(KK + lam * sc * torch.eye(len(KK), device=dev, dtype=torch.float64), YY - my), my
    cv = []
    for lam in LAMS:
        e = 0.0
        for f in range(5):
            tr, va = fold != f, fold == f; W, my = solve(K[tr][:, tr], Yt[tr], lam); e += float(((K[va][:, tr] @ W + my - Yt[va]) ** 2).sum())
        cv.append(e)
    lam = LAMS[int(np.argmin(cv))]; W, my = solve(K, Yt, lam); return (Ke @ W + my).cpu().numpy(), lam

Zall = {os.path.basename(f)[:-4]: f for f in glob.glob(f'{a.zgt}/*.npy')}
R = {'ks': KS, 'feats': FEATS, 'subs': {}, 'lams': LAMS}
for sub in a.subs.split(','):
    global_ntop = None
    F = np.load(f'{a.feat}/{sub}.npz'); ntr = [str(x) for x in F['name_tr']]; nte = [str(x) for x in F['name_te']]
    mtr = np.array([k.split('/')[1] in Zall for k in ntr]); mte = np.array([k.split('/')[1] in Zall for k in nte])
    ntr = [k for k, m in zip(ntr, mtr) if m]; nte = [k for k, m in zip(nte, mte) if m]
    ctr = np.array([k.split('/')[0] for k in ntr]); cte = np.array([k.split('/')[0] for k in nte])
    Ytr = np.stack([np.load(Zall[k.split('/')[1]]).ravel() for k in ntr]).astype(np.float64); Yte = np.stack([np.load(Zall[k.split('/')[1]]).ravel() for k in nte]).astype(np.float64)
    mu = Ytr.mean(0); U, S, Vt = np.linalg.svd(Ytr - mu, full_matrices=False); ev = S ** 2 / (S ** 2).sum()
    G = np.stack([gt_occ(k.split('/')[1]) for k in nte]); NTOP = int(np.median([gt_occ(k.split('/')[1]).sum() for k in ntr]))
    r = {'ntop': NTOP, 'n_train': len(ntr), 'n_test': len(nte), 'drop_train': int((~mtr).sum()), 'drop_test': int((~mte).sum()),
        'pca_ev': {k: round(float(ev[:k].sum()), 4) for k in KS}, 'base': {}, 'feat': {}, 'resid': {}}
    i5 = {u: next((i for i, k in enumerate(nte) if k.split('/')[1].startswith(u)), None) for u in FIVE}
    def keep5(what, k, O):
        for u, i in i5.items():
            if i is not None: np.save(f'{a.out}/occ5/{sub}_{what}_k{k}_{u}.npy', np.packbits(O[i]))
    cm = {c: Ytr[ctr == c].mean(0) for c in set(ctr)}
    Za = np.stack([cm[c] for c in cte]); Oa = decode(Za); Ob = decode(np.repeat(mu[None], len(nte), 0)); Od = decode(Yte, top=False)
    r['base']['a_cat_mean'] = summ(Oa, G); r['base']['b_global_mean'] = summ(Ob, G); r['base']['d_gt_latent'] = summ(Od, G)
    r['base']['a_cat_mean_gt0'] = summ(decode(Za, top=False), G); r['base']['d_gt_latent_top'] = summ(decode(Yte), G)
    # 12-08 추가: 잠재 공간 자체에서 (디코더 거치지 않음) — 전체 평균(ⓑ) 대비 오차 감소 비율 1 − MSE / MSE_ⓑ
    mse_b = float(((Yte - mu) ** 2).mean()); r['latent_skill'] = {'a_cat_mean': round(1 - float(((Yte - Za) ** 2).mean()) / mse_b, 4)}
    keep5('gt', 0, G); keep5('a', 0, Oa)
    print(f'{sub}: train {len(ntr)} (빠짐 {int((~mtr).sum())}) · test {len(nte)} | PCA 설명 분산 ' + ' · '.join(f'k{k} {ev[:k].sum():.3f}' for k in KS)
          + f' | 상위 {NTOP}칸 | ⓐ {r["base"]["a_cat_mean"]["iou"]} ⓑ {r["base"]["b_global_mean"]["iou"]} ⓓ {r["base"]["d_gt_latent"]["iou"]} | {time.time() - T0:.0f}s', flush=True)
    def zs(x, m, s): return (x - m) / s
    X = {}
    for f in ('trunk', 'sem', 'var', 'ctx'):
        xtr = F[f + '_tr'][mtr].astype(np.float64); xte = F[f + '_te'][mte].astype(np.float64); m, s = xtr.mean(0), xtr.std(0) + 1e-6
        X[f] = (zs(xtr, m, s), zs(xte, m, s))
    X['cat'] = tuple(np.concatenate([X[f][j] / np.sqrt(X[f][j].shape[1]) for f in ('trunk', 'sem', 'var')], 1) * np.sqrt(3 * 1) for j in (0, 1))
    for k in KS:
        V = Vt[:k]; Ctr = (Ytr - mu) @ V.T; Cte = (Yte - mu) @ V.T
        Oc = decode(mu + Cte @ V); r['base'][f'c_pca_k{k}'] = summ(Oc, G); r['base'][f'c_pca_k{k}_gt0'] = summ(decode(mu + Cte @ V, top=False), G)
        r['feat'][f'k{k}'] = {}; r['resid'][f'k{k}'] = {}
        # 나머지 상관용: test 범주 평균 빼기
        def resid(C): C = C.copy(); [C.__setitem__(cte == c, C[cte == c] - C[cte == c].mean(0)) for c in set(cte)]; return C
        Tr = resid(Cte)[:, :a.top]; grp = [np.where(cte == c)[0] for c in sorted(set(cte))]
        for f in FEATS:
            P, lam = krr(X[f][0], X[f][1], Ctr); O = decode(mu + P @ V); s = summ(O, G); s['lam'] = lam; s['iou_gt0'] = summ(decode(mu + P @ V, top=False), G)['iou']; r['feat'][f'k{k}'][f] = s
            r['latent_skill'][f'k{k}_{f}'] = round(1 - float(((Yte - mu - P @ V) ** 2).mean()) / mse_b, 4)
            Zap = Za + (P @ V - np.stack([(P @ V)[cte == c].mean(0) for c in cte]))   # ⓐ + 예측의 범주 안 나머지 (범주 안 정보가 ⓐ를 낫게 하나)
            r['latent_skill'][f'k{k}_{f}_a_plus_resid'] = round(1 - float(((Yte - Zap) ** 2).mean()) / mse_b, 4)
            if f in ('cat', 'ctx'): keep5(f, k, O)
            Pr = resid(P)[:, :a.top]
            def cc(A, B): A = A - A.mean(0); B = B - B.mean(0); return float(np.mean((A * B).sum(0) / (np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0)) + 1e-12)))
            obs = cc(Pr, Tr); null = np.zeros(a.nperm)
            for t in range(a.nperm):
                idx = np.arange(len(nte))
                for g in grp: idx[g] = rng.permutation(g)
                null[t] = cc(Pr[idx], Tr)
            r['resid'][f'k{k}'][f] = {'r': round(obs, 4), 'p': round(float((1 + (null >= obs - 1e-12).sum()) / (1 + a.nperm)), 4)}
            print(f'  k{k} {f}: IoU {s["iou"]} (회전 {s["iou_rot"]}) λ {lam} | 나머지 상관 {obs:.3f} p {r["resid"][f"k{k}"][f]["p"]} | {time.time() - T0:.0f}s', flush=True)
        r['latent_skill'][f'k{k}_c_pca'] = round(1 - float(((Yte - mu - Cte @ V) ** 2).mean()) / mse_b, 4)
        print(f'  k{k} ⓒ PCA 상한 IoU {r["base"][f"c_pca_k{k}"]["iou"]} | 잠재 오차 감소 ' + json.dumps({kk: v for kk, v in r['latent_skill'].items() if kk.startswith(f'k{k}') or kk.startswith('a_')}, ensure_ascii=False), flush=True)
    r['names'] = nte; R['subs'][sub] = r
json.dump(R, open(f'{a.out}/g13.json', 'w'), ensure_ascii=False)
print('G13_DONE', round(time.time() - T0), 's', flush=True)
