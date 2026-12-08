# G-14 복사 확인 (12-08, 사용자 14:53 "검색해서 나온 물체를 그대로 따라 만드냐"): 정성 31개에서 형상 거리(CD)를 서로 비교
#  메시마다 표면 점 N개 → bbox 가운데 · 최대 변 1로 정규화 → Y축 회전 12가지(30°) 중 최소 대칭 CD(점 사이 평균 거리, ×100)
#  쌍: 생성물(G-14 ㉡ r05 · ㉢ c05, 방향 보정 전 원 GLB) · P-10 · 검색된 train 물체(ret) · ㉢의 무작위 train 물체(rand) · test GT
# 사용: python g14_copychk.py <retrieval.json> <qual31.txt> <out.json>
import sys, json, numpy as np, trimesh
from scipy.spatial import cKDTree
W = '/home/oem/jhj/MinD-3D++'; N = 8000
def pts(p, glb):
    m = trimesh.load(p, force='mesh') if not glb else trimesh.util.concatenate(trimesh.load(p).dump())
    x = m.sample(N, seed=0) if hasattr(m, 'sample') else trimesh.sample.sample_surface(m, N)[0]
    x = np.asarray(x[0] if isinstance(x, tuple) else x, dtype=np.float64)
    lo, hi = x.min(0), x.max(0); return (x - (lo + hi) / 2) / (hi - lo).max()
def cd(a, b):
    best = 1e9; tb = cKDTree(b)
    for k in range(12):
        t = np.deg2rad(30 * k); c, s = np.cos(t), np.sin(t); Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        ar = a @ Ry.T; d = tb.query(ar)[0].mean() + cKDTree(ar).query(b)[0].mean(); best = min(best, d / 2)
    return 100 * best
if __name__ == '__main__':
    RET, Q, OUT = sys.argv[1:4]; R = json.load(open(RET)); U = open(Q).read().split()
    S = {}
    for i, u in enumerate(U):
        r = R[u]; c = r['gt_cat']
        P = {'gt': (f'{W}/eval_gt_shape/ShapeNetCore_sub01/{c}/{u}/models/model_normalized.obj', 0),
             'ret': (f"{W}/data/shapenet_b/{r['ret_cat']}/{r['ret']}/models/model_normalized.obj", 0),
             'rand': (f"{W}/data/shapenet_b/{r['pred_cat']}/{r['rand']}/models/model_normalized.obj", 0),
             'r05': (f'{W}/prism_g14/in/r05/{u}/{u}.glb', 1), 'c05': (f'{W}/prism_g14/in/c05/{u}/{u}.glb', 1), 'r07': (f'{W}/prism_g14/in/r07/{u}/{u}.glb', 1), 'r08': (f'{W}/prism_g14/in/r08/{u}/{u}.glb', 1), 'r09': (f'{W}/prism_g14/in/r09/{u}/{u}.glb', 1), 'p10': (f'{W}/prism_p10/in/gen/{u}/{u}.glb', 1)}
        X = {}
        for k, (p, g) in P.items():
            try: X[k] = pts(p, g)
            except Exception as e: print('없음', u[:8], k, e)
        pairs = [('r05', 'ret'), ('r05', 'gt'), ('ret', 'gt'), ('p10', 'ret'), ('p10', 'gt'), ('c05', 'rand'), ('c05', 'gt'), ('rand', 'gt'), ('r05', 'rand'), ('c05', 'ret'), ('r07', 'ret'), ('r07', 'gt'), ('r08', 'ret'), ('r08', 'gt'), ('r09', 'ret'), ('r09', 'gt')]
        S[u] = {f'{a}-{b}': round(cd(X[a], X[b]), 3) for a, b in pairs if a in X and b in X}
        S[u]['ret_eq_gt'] = r['ret_eq_gt']
        print(i + 1, u[:8], S[u], flush=True)
    json.dump(S, open(OUT, 'w'), indent=1)
    K = sorted({k for u in U for k in S[u] if '-' in k})
    print('평균', {k: round(float(np.mean([S[u][k] for u in U if k in S[u]])), 3) for k in K})
    print('중앙값', {k: round(float(np.median([S[u][k] for u in U if k in S[u]])), 3) for k in K})
