# FPD 점검 (총괄 인계 12-21, 사용자 16:32): w/o Semantic 23 ~ 28 · APAC 8.7이 계산 오류인지 — 평가 기준 fpd.py와 같은 점 · 분류기 · 배율(×0.1)
#  1 분해: 평균 항 ‖μ₁ − μ₂‖² · tr(Σ_GT) · tr(Σ_생성) · −2 tr(√(Σ_GT Σ_생성)), sqrtm eps 경로 · 허수 크기 표시 (seed 0 ~ 4 평균)
#  2 바닥값: GT seed s 대 GT seed (s+1) % 5 (core test 104 · APAC 220)
#  3 복제 대조: GT 물체 하나(탁자) · w/o Semantic 생성물 하나를 N번 복제 대 GT 집합
#  4 생성물끼리 CD (무작위 200쌍, seed 0 점, 공식 compute_trimesh_chamfer × 100 = 기준 CD와 같은 배율)
#  5 APAC 범주 안 52 / 밖 168 + 52개 무작위 20번, AP도 52개 무작위 20번
#  6 APAC 축: ShapeNet 원본 메시(5090 shapenet_b에 있는 범주 안 물체 5개) → 같은 경로(형식 축 +x,+y,+z → pc_norm) 대 GT 점 CD
#  7 분류기 예측 범주 분포 (APAC 범주 밖 GT 대 생성물)
import os, sys, json, argparse, numpy as np, torch, trimesh
from scipy.linalg import sqrtm
ap = argparse.ArgumentParser(); ap.add_argument('--root', default='/home/oem/jhj/fair_eval/fair_eval'); ap.add_argument('--out', required=True); a = ap.parse_args()
R = a.root; W = '/home/oem/jhj/MinD-3D++'
sys.path.insert(0, f'{R}/fpd'); from pointnet import PointNetCls
sys.path.insert(0, f'{R}/scripts'); from official_pc import pc_norm, compute_trimesh_chamfer; from frame_util import parse
torch.set_num_threads(int(os.environ.get('FE_THREADS', 6)))
model = PointNetCls(k=13); model.load_state_dict(torch.load(f'{R}/fpd/pointnet_fpd.pth', map_location='cpu', weights_only=True)['model_state_dict'], strict=True); model.eval()
CORE = sorted({l.split('/')[0] for l in open(f'{W}/data/fMRI-Shape/annotations/core_test_list.txt') if l.strip()})
ACC = {l.strip().split('/')[1][:30]: l.strip().split('/')[0] for l in open(f'{W}/data/fMRI-Shape/annotations/apac_sub0011_list.txt') if l.strip()}
rng = np.random.default_rng(0); OUT = {}
def fpd_parts(s1, s2):   # s = (μ, Σ) — 1 = 생성, 2 = GT (fpd.py와 같은 순서)
    m1, c1 = s1; m2, c2 = s2; cm, _ = sqrtm(c1.dot(c2), disp=False); eps = False
    if not np.isfinite(cm).all(): eps = True; off = np.eye(c1.shape[0]) * 1e-4; cm = sqrtm((c1 + off).dot(c2 + off))
    im = float(np.abs(cm.imag).max()) if np.iscomplexobj(cm) else 0.0; cm = cm.real
    d = m1 - m2; P = {'mean': float(d.dot(d)), 'tr_gen': float(np.trace(c1)), 'tr_gt': float(np.trace(c2)), 'cross': float(-2 * np.trace(cm))}
    P = {k: v * 0.1 for k, v in P.items()}; P['FPD'] = sum(P.values()); P['eps'] = eps; P['imag_max'] = im; return P
@torch.no_grad()
def act(pcs): return model(torch.from_numpy(np.stack(pcs).astype(np.float32)).permute(0, 2, 1))[2].numpy()
@torch.no_grad()
def pred(pcs): return model(torch.from_numpy(np.stack(pcs).astype(np.float32)).permute(0, 2, 1))[0].argmax(-1).numpy()
st = lambda A: (A.mean(0), np.cov(A, rowvar=False))
def avg(L): return {k: (float(np.mean([x[k] for x in L])) if not isinstance(L[0][k], bool) else any(x[k] for x in L)) for k in L[0]}
CACHE = {}
def load_set(n):   # → uids, gen 점 [5][N] , GT 점 [5][N]
    if n in CACHE: return CACHE[n]
    rows = [l.rstrip('\n').split('\t') for l in open(f'{R}/out/{n}/pairs.tsv') if l.strip()]; rows = [r for r in rows if os.path.exists(r[1])]
    Q = parse(open(f'{R}/out/{n}/frame.txt').read().strip()); ms = [trimesh.load(r[1], force='mesh') for r in rows]
    G = [[pc_norm(trimesh.sample.sample_surface(m, 2048, seed=s)[0]) @ Q for m in ms] for s in range(5)]
    T = [np.load(f'{R}/gt_pc/P2/{r[0]}.npy') for r in rows]; T = [[t[s] for t in T] for s in range(5)]
    CACHE[n] = ([r[0] for r in rows], G, T); return CACHE[n]
def fpd_idx(G, T, idx=None):
    L = []
    for s in range(5):
        g = np.array(G[s]) if idx is None else np.array(G[s])[idx]; t = np.array(T[s]) if idx is None else np.array(T[s])[idx]
        L.append(fpd_parts(st(act(list(g))), st(act(list(t)))))
    return avg(L)
# 1 분해 (+ 4 생성물끼리 CD)
SETS = ['a12_Rnb', 'A14S3_a14_s1', 'A19_noS_s1', 'A21_ap_full', 'A22_ap_offS', 'A21_apac_full', 'A22_apac_offS']
OUT['decomp'] = {}; OUT['gen_cd'] = {}
for n in SETS:
    U, G, T = load_set(n); OUT['decomp'][n] = fpd_idx(G, T) | {'n': len(U)}
    ij = [tuple(rng.choice(len(U), 2, replace=False)) for _ in range(200)]
    OUT['gen_cd'][n] = {'gen_gen': float(np.mean([100 * compute_trimesh_chamfer(G[0][i], G[0][j]) for i, j in ij])), 'gt_gt': float(np.mean([100 * compute_trimesh_chamfer(T[0][i], T[0][j]) for i, j in ij]))}
    print('[분해]', n, json.dumps(OUT['decomp'][n]), '| 생성끼리 CD', OUT['gen_cd'][n], flush=True)
# 2 바닥값
OUT['floor'] = {}
for n, lab in (('a12_Rnb', 'core104'), ('A21_apac_full', 'apac220')):
    U, G, T = load_set(n); L = [fpd_parts(st(act(T[s])), st(act(T[(s + 1) % 5]))) for s in range(5)]; OUT['floor'][lab] = avg(L)
    print('[바닥]', lab, json.dumps(OUT['floor'][lab]), flush=True)
# 3 복제 대조
OUT['dup'] = {}
for n, lab in (('a12_Rnb', 'core'), ('A21_apac_full', 'apac')):
    U, G, T = load_set(n); N = len(U)
    tab = [i for i, u in enumerate(U) if (ACC.get(u[:30]) if lab == 'apac' else None) == '04379243'] if lab == 'apac' else \
          [i for i, u in enumerate(U) if any(l.startswith('04379243/' + u[:30]) for l in open(f'{W}/data/fMRI-Shape/annotations/core_test_list.txt'))]
    i0 = tab[0]; L = [fpd_parts(st(act([T[s][i0]] * N)), st(act(T[s]))) for s in range(5)]; OUT['dup'][f'{lab}_GT탁자1개×{N}'] = avg(L) | {'uid': U[i0]}
    sn = 'A19_noS_s1' if lab == 'core' else 'A22_apac_offS'; Us, Gs, _ = load_set(sn)
    L = [fpd_parts(st(act([Gs[s][0]] * N)), st(act(T[s]))) for s in range(5)]; OUT['dup'][f'{lab}_woS생성1개×{N}'] = avg(L) | {'uid': Us[0]}
    for k, v in OUT['dup'].items(): print('[복제]', k, json.dumps(v), flush=True)
# 5 APAC 나눠 재기 + AP 52개
OUT['split'] = {}
for n in ('A21_apac_full', 'A22_apac_offS'):
    U, G, T = load_set(n); inn = np.array([i for i, u in enumerate(U) if ACC[u[:30]] in CORE]); out = np.array([i for i, u in enumerate(U) if ACC[u[:30]] not in CORE])
    r_in = fpd_idx(G, T, inn); r_out = fpd_idx(G, T, out)
    sub = [fpd_idx(G, T, rng.choice(out, len(inn), replace=False))['FPD'] for _ in range(20)]
    OUT['split'][n] = {'in': r_in | {'n': len(inn)}, 'out': r_out | {'n': len(out)}, 'out_52x20': {'mean': float(np.mean(sub)), 'sd': float(np.std(sub))}}
    print('[APAC 나눔]', n, '안', round(r_in['FPD'], 3), '밖', round(r_out['FPD'], 3), '밖 52개×20', round(np.mean(sub), 3), flush=True)
for n in ('A21_ap_full', 'A22_ap_offS', 'A14S3_a14_s1'):
    U, G, T = load_set(n); sub = [fpd_idx(G, T, rng.choice(len(U), 52, replace=False))['FPD'] for _ in range(20)]
    OUT['split'][n] = {'52x20': {'mean': float(np.mean(sub)), 'sd': float(np.std(sub))}}; print('[52개×20]', n, round(np.mean(sub), 3), flush=True)
# 6 APAC 축 확인 (5090에 원본 메시가 있는 범주 안 물체 5개)
B = f'{W}/data/shapenet_b'; OUT['axis'] = []
U, _, _ = load_set('A21_apac_full')
for u in [u for u in U if ACC[u[:30]] in CORE][:5]:
    c = ACC[u[:30]]; d = [x for x in os.listdir(f'{B}/{c}') if x.startswith(u[:30])] if os.path.isdir(f'{B}/{c}') else []
    if not d: OUT['axis'].append({'uid': u, 'cd': None}); continue
    m = trimesh.load(f'{B}/{c}/{d[0]}/models/model_normalized.obj', force='mesh'); g = np.load(f'{R}/gt_pc/P2/{u}.npy')
    cd = [100 * compute_trimesh_chamfer(g[s], pc_norm(trimesh.sample.sample_surface(m, 2048, seed=s)[0])) for s in range(5)]
    OUT['axis'].append({'uid': u, 'cat': c, 'cd_raw': float(np.mean(cd))}); print('[축]', u, c, float(np.mean(cd)), flush=True)
# 7 분류기 예측 분포 (APAC 범주 밖)
U, G, T = load_set('A21_apac_full'); out = [i for i, u in enumerate(U) if ACC[u[:30]] not in CORE]
pg = pred([G[0][i] for i in out]); pt = pred([T[0][i] for i in out])
OUT['cls'] = {'gen': np.bincount(pg, minlength=13).tolist(), 'gt': np.bincount(pt, minlength=13).tolist(), 'classes_order': 'PointNet 13 출력 순서', 'agree': float((pg == pt).mean())}
print('[분류]', OUT['cls'], flush=True)
json.dump(OUT, open(a.out, 'w'), indent=1, ensure_ascii=False); print('FPDCHK_DONE', flush=True)
