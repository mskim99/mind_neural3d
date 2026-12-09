# G-19 채점: 조건별 1단계 점유 vs GT — IoU(고정 · 회전 최대), 표면 CD ×100, 연결 성분 · 빈 형상, g(최종 잠재) · 목표 cos, 기준(s 0) 대비 짝차 부트스트랩 95 %
# 사용 (MinD-3D++ venv): python g19_score.py <shape_targets> <목록> <out json> 이름=폴더 ... (첫 번째가 기준)
import sys, os, json, numpy as np, torch
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g18_uni3d import gt_occ, load_occ, surface
TG, LST, O = sys.argv[1:4]; SETS = [x.split('=', 1) for x in sys.argv[4:]]; U = [l.strip().split('/')[-1] for l in open(LST) if l.strip()]
iou = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1)); rot = lambda g, o: max(iou(g, np.rot90(o, k, axes=(0, 1))) for k in range(4))
def cd(a, b):
    pa, pb = surface(a) / 64.0, surface(b) / 64.0
    if len(pa) == 0 or len(pb) == 0: return float('nan')
    d = torch.cdist(torch.from_numpy(pa).float().cuda(), torch.from_numpy(pb).float().cuda()); return float((d.min(1).values.mean() + d.min(0).values.mean()) * 100)
R = {}; rng = np.random.default_rng(0)
for n, d in SETS:
    r = {}
    for u in U:
        f = f'{d}/{u}/occ.npy'
        if not os.path.exists(f): r[u] = {'iou': 0.0, 'rot': 0.0, 'cd': float('nan'), 'cc': 0, 'n': 0}; continue
        o = load_occ(f); g = gt_occ(TG, u); gj = f'{d}/{u}/guide.json'; gc = json.load(open(gj))['cos_final'] if os.path.exists(gj) else None
        r[u] = {'iou': iou(g, o), 'rot': rot(g, o), 'cd': cd(g, o), 'cc': int(ndimage.label(o, np.ones((3, 3, 3)))[1]), 'n': int(o.sum()), 'gcos': gc}
    R[n] = r
base = SETS[0][0]; S = {}
for n, _ in SETS:
    r = R[n]; v = lambda k: np.array([r[u][k] for u in U], float)
    S[n] = {'iou': round(float(v('iou').mean()), 4), 'rot': round(float(v('rot').mean()), 4), 'cd': round(float(np.nanmean(v('cd'))), 3), 'cc': round(float(v('cc').mean()), 2), 'empty': int((v('n') == 0).sum()),
            'gcos': round(float(np.mean([r[u]['gcos'] for u in U if r[u].get('gcos') is not None])), 4) if any(r[u].get('gcos') is not None for u in U) else None}
    if n != base:
        for k in ('iou', 'rot', 'cd'):
            dd = v(k) - np.array([R[base][u][k] for u in U], float); dd = dd[~np.isnan(dd)]; bs = [rng.choice(dd, len(dd)).mean() for _ in range(2000)]
            S[n][f'd_{k}'] = round(float(dd.mean()), 4); S[n][f'd_{k}_ci95'] = [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]
    print(n, S[n], flush=True)
json.dump({'summary': S, 'per': R}, open(O, 'w'), indent=0)
