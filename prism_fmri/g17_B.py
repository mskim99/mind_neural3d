# G-17 B (CPU): train 검증 104개 — ⓐ 무보정 · ⓑ GT 비율로 보정(상한) · ⓒ 예측 category의 train 평균 비율로 보정 [· ⓓ 예측 비율(C 단계에서 r_pred.json이 있으면)]
#  보정 = 방향 보정 뒤 메시(ⓐ의 yawsel 그대로)의 중심 기준 세로축만 k = exp(목표 r − 현재 r)배, k는 [0.67, 1.5]로 자름(밖이었던 수 기록)
#  CD · EMD = 평가 번들과 같은 식(공식 compute_trimesh_chamfer · compute_emd, 2,048점 · pc_norm · seed 0 ~ 4 평균 × 10²)
#  GT 점구름 = train GT 메시(data/shapenet_b)에서 seed마다 2,048점 → pc_norm (test 번들 P2와 같은 규칙, y-up 그대로)
#  ⓒ의 category 평균 = 이 104개를 뺀 train GT 물체들의 r 평균 (예측 category = P-10 Semantic cls_pred)
# 사용: python g17_B.py --dir /home/oem/jhj/MinD-3D++/prism_g17 [--rpred r_pred.json]
import os, sys, json, argparse, numpy as np, trimesh
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, '/home/oem/jhj/fair_eval/fair_eval/scripts')
from g17_ratio import points, ratio, scale_y
from official_pc import compute_trimesh_chamfer, compute_emd, pc_norm
from multiprocessing import Pool
p = argparse.ArgumentParser(); p.add_argument('--dir', required=True); p.add_argument('--rpred', default=''); p.add_argument('--workers', type=int, default=6); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; T = a.dir; KLO, KHI = 0.67, 1.5
L = [l.strip() for l in open(f'{T}/train104.txt') if l.strip()]   # cat/uid
CAT = {k.split('/')[1]: k.split('/')[0] for k in L}; U = list(CAT)
gtp = lambda c, u: f'{W}/data/shapenet_b/{c}/{u}/models/model_normalized.obj'
# train GT r (전체 train, 캐시)
RC = f'{T}/r_train_gt.json'
if not os.path.exists(RC):
    allk = [l.strip() for l in open(f'{W}/data/fMRI-Shape/annotations/core_train_list.txt') if l.strip()]
    def rgt(k):
        c, u = k.split('/'); f = gtp(c, u)
        return (u, c, ratio(points(f))[0]) if os.path.exists(f) else (u, c, None)
    with Pool(a.workers) as pl: R = pl.map(rgt, allk)
    json.dump({u: {'cat': c, 'r': r} for u, c, r in R}, open(RC, 'w'), indent=0)
RG = json.load(open(RC))
comp = np.load(f'{T}/infer_train/sub-0001_keep/components.npz', allow_pickle=True); cls = [str(c) for c in comp['classes']]
PRED = {str(n).split('/')[-1]: cls[int(cp)] for n, cp in zip(comp['name'], comp['cls_pred'])}
CMEAN = {c: float(np.mean([v['r'] for u2, v in RG.items() if v['cat'] == c and v['r'] is not None and u2 not in CAT])) for c in sorted({v['cat'] for v in RG.values()})}
RP = json.load(open(a.rpred)) if a.rpred and os.path.exists(a.rpred) else {}
def work(u):
    c = CAT[u]; src = f'{T}/yawg_a/{u}/{u}.glb'; m0 = trimesh.load(src, force='mesh'); r0 = ratio(points(src))[0]
    tg = {'b': RG[u]['r'], 'c': CMEAN[PRED[u]]}
    if u in RP: tg['d'] = RP[u]
    out = {'u': u, 'cat': c, 'pred_cat': PRED[u], 'r_gen': r0, 'r_gt': RG[u]['r'], 'sets': {}}
    G = [pc_norm(trimesh.sample.sample_surface(trimesh.load(gtp(c, u), force='mesh'), 2048, seed=s)[0]).astype(np.float32) for s in range(5)]
    def dist(mesh):
        cd, em = [], []
        for s in range(5):
            P = pc_norm(trimesh.sample.sample_surface(mesh, 2048, seed=s)[0]).astype(np.float32)
            cd.append(compute_trimesh_chamfer(G[s], P) * 100); em.append(compute_emd(G[s], P) * 100)
        return float(np.mean(cd)), float(np.mean(em))
    cd, em = dist(m0); out['sets']['a'] = {'cd': cd, 'emd': em, 'r': r0, 'k': 1.0, 'clipped': False}
    for s, t in tg.items():
        k = float(np.exp(t - r0)); kc = float(np.clip(k, KLO, KHI)); m = scale_y(m0.copy(), kc)
        os.makedirs(f'{T}/mesh_{s}/{u}', exist_ok=True); m.export(f'{T}/mesh_{s}/{u}/{u}.glb')
        cd, em = dist(m); out['sets'][s] = {'cd': cd, 'emd': em, 'r': float(r0 + np.log(kc)), 'k': kc, 'clipped': bool(k != kc), 'target': float(t)}
    return out
with Pool(a.workers) as pl: RES = pl.map(work, U)
json.dump(RES, open(f'{T}/B_result{"_d" if RP else ""}.json', 'w'), indent=1)
for s in ('a', 'b', 'c', 'd'):
    rows = [r['sets'][s] for r in RES if s in r['sets']]
    if not rows: continue
    print(f'{s}: CD {np.mean([x["cd"] for x in rows]):.4f} EMD {np.mean([x["emd"] for x in rows]):.3f} | 비율 절대오차 {np.mean([abs(x["r"] - r["r_gt"]) for x, r in zip(rows, RES)]):.3f} | k 범위 밖 {sum(x["clipped"] for x in rows)}')
d = np.array([r['sets']['b']['cd'] - r['sets']['a']['cd'] for r in RES]); print('ⓑ − ⓐ CD 평균', round(float(d.mean()), 4), '중앙값', round(float(np.median(d)), 4), '나아진 물체', int((d < 0).sum()), '/', len(d))
print('G17_B_DONE')
