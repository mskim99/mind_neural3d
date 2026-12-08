# G-14 t0 고르기 평가: train 50 — t0별 1단계 점유 vs 그 물체 GT IoU, 그리고 "검색 물체 GT 그대로" vs 그 물체 GT IoU (+ 위축 90° 회전 최대, 덩어리 수)
# 사용 (meshgen venv): python g14_t0eval.py <G-14 폴더> <out.json>
import sys, os, json, numpy as np
from scipy import ndimage
G, O = sys.argv[1:3]; W = os.path.expanduser('~/neuro3d_work/jhj/MinD-3D++'); T = W + '/data/shape_targets/voxels'
ld = lambda f: np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
gt = lambda u: np.flip(ld(f'{T}/{u}.npy').transpose(0, 2, 1), axis=1)
iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1)); rot = lambda a, b: max(iou(a, np.rot90(b, k, axes=(0, 1))) for k in range(4))
RT = json.load(open(f'{G}/in/retrieval_t50.json')); R = {'ret': {}}
for u, v in RT.items(): g, r = gt(u), gt(v['ret']); R['ret'][u] = {'iou': iou(g, r), 'iou_rot': rot(g, r)}
for t in (5, 6, 7, 8, 9):
    R[t] = {}
    for u in RT:
        f = f'{G}/t50/t{t}/{u}/occ.npy'
        if not os.path.exists(f): continue
        o, g, r = ld(f), gt(u), gt(RT[u]['ret'])
        R[t][u] = {'iou': iou(g, o), 'iou_rot': rot(g, o), 'iou_ret': iou(r, o), 'cc': int(ndimage.label(o, np.ones((3, 3, 3)))[1]), 'n': int(o.sum())}
m = lambda d, k: float(np.mean([x[k] for x in d.values()])) if d else float('nan')
print(f'검색 물체 GT 그대로: IoU {m(R["ret"], "iou"):.4f} · 회전 최대 {m(R["ret"], "iou_rot"):.4f}')
for t in (5, 6, 7, 8, 9):
    if R[t]: print(f't0 0.{t}: n {len(R[t])} · IoU {m(R[t], "iou"):.4f} (− 검색 {m(R[t], "iou") - m(R["ret"], "iou"):+.4f}) · 회전 최대 {m(R[t], "iou_rot"):.4f} · 검색 물체와 IoU {m(R[t], "iou_ret"):.4f} · 덩어리 {m(R[t], "cc"):.2f} · 빈 형상 {sum(x["n"] == 0 for x in R[t].values())}')
json.dump({str(k): v for k, v in R.items()}, open(O, 'w'), indent=0)
