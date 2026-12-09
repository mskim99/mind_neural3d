# G-19c2: 완성 메시 조각 정리 — 가장 큰 연결 성분 대비 면적 x % 미만 성분 삭제 (원본은 안 건드리고 새 폴더에)
#  연결 판단은 위치가 같은 꼭짓점을 합친 사본(merge_vertices, UV 이음매 무시)으로, 지우기는 원본 메시의 면 마스크로 → 텍스처 · UV 그대로
#  모드 pick : train 검증 26(prism_g19/full26/yawg_{s0, s0.02})로 x ∈ {1, 2, 5, 10, 20}별 CD · EMD(GT 메시 점구름, 공식 규약, seed 0 ~ 4) · 지운 성분 수 · 지운 면 비율 → pick.json
#  모드 apply: --x 고정값으로 <src>/<uid>/<uid>.glb → <dst>/<uid>/<uid>.glb + clean_stats.json
# 사용: python g19c2_clean.py pick --out <dir> | python g19c2_clean.py apply --x 5 --src <yawg 폴더> --dst <폴더>
import os, sys, json, argparse, numpy as np, trimesh
from multiprocessing import Pool
sys.path.insert(0, '/home/oem/jhj/fair_eval/fair_eval/scripts')
p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('--out', default=''); p.add_argument('--x', type=float, default=0); p.add_argument('--src', default=''); p.add_argument('--dst', default=''); p.add_argument('--workers', type=int, default=6); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'
def clean(src, x, dst=None):
    """→ (정리한 Scene 또는 None, 통계). x = 0이면 그대로"""
    sc = trimesh.load(src, force='scene'); geos = [(k, g) for k, g in sc.geometry.items() if isinstance(g, trimesh.Trimesh)]
    allA = []; comps = []
    for k, g in geos:
        m2 = g.copy(); m2.merge_vertices(merge_tex=True, merge_norm=True)
        lab = trimesh.graph.connected_component_labels(m2.face_adjacency, node_count=len(m2.faces)); af = m2.area_faces
        for c in np.unique(lab): comps.append((k, c, float(af[lab == c].sum()), int((lab == c).sum())));
        allA.append((k, lab))
    big = max(c[2] for c in comps) if comps else 0; nf = sum(c[3] for c in comps)
    drop = [(k, c) for k, c, ar, f in comps if ar < big * x / 100.0]
    st = {'n_comp': len(comps), 'n_drop': len(drop), 'face_frac_drop': float(sum(f for k, c, ar, f in comps if (k, c) in set(drop)) / max(nf, 1)),
          'area_frac_drop': float(sum(ar for k, c, ar, f in comps if (k, c) in set(drop)) / max(sum(c[2] for c in comps), 1e-12))}
    if x > 0 and drop:
        D = set(drop)
        for k, lab in allA:
            g = sc.geometry[k]; keep = np.array([(k, l) not in D for l in lab])
            g.update_faces(keep); g.remove_unreferenced_vertices()
    if dst: os.makedirs(os.path.dirname(dst), exist_ok=True); sc.export(dst)
    return sc, st
if a.mode == 'pick':
    from official_pc import compute_trimesh_chamfer, compute_emd, pc_norm
    Q = [l.strip() for l in open(f'{W}/prism_g17/qual26.txt') if l.strip()]
    def work(k):
        c, u = k.split('/'); G = [pc_norm(trimesh.sample.sample_surface(trimesh.load(f'{W}/data/shapenet_b/{c}/{u}/models/model_normalized.obj', force='mesh'), 2048, seed=s)[0]).astype(np.float32) for s in range(5)]
        R = {}
        for st_ in ('s0', 's0.02'):
            for x in (0, 1, 2, 5, 10, 20):
                sc, st = clean(f'{W}/prism_g19/full26/yawg_{st_}/{u}/{u}.glb', x); m = sc.dump(concatenate=True)
                cd, em = [], []
                for s in range(5):
                    P = pc_norm(trimesh.sample.sample_surface(m, 2048, seed=s)[0]).astype(np.float32); cd.append(compute_trimesh_chamfer(G[s], P) * 100); em.append(compute_emd(G[s], P) * 100)
                R[f'{st_}|{x}'] = {'cd': float(np.mean(cd)), 'emd': float(np.mean(em)), **st}
        return u, R
    with Pool(a.workers) as pl: RES = dict(pl.map(work, Q))
    S = {}
    for st_ in ('s0', 's0.02'):
        for x in (0, 1, 2, 5, 10, 20):
            v = [RES[u][f'{st_}|{x}'] for u in RES]
            S[f'{st_}|{x}'] = {'cd': float(np.mean([r['cd'] for r in v])), 'emd': float(np.mean([r['emd'] for r in v])), 'n_drop': float(np.mean([r['n_drop'] for r in v])), 'face_frac_drop': float(np.mean([r['face_frac_drop'] for r in v])),
                               'face_frac_drop_max': float(np.max([r['face_frac_drop'] for r in v])), 'n_obj_changed': int(sum(r['n_drop'] > 0 for r in v)), 'n_comp': float(np.mean([r['n_comp'] for r in v]))}
            print(st_, x, json.dumps(S[f'{st_}|{x}']), flush=True)
    json.dump({'summary': S, 'per': RES}, open(f'{a.out}/pick.json', 'w'), indent=1); print('G19C2_PICK_DONE')
else:
    us = sorted(os.listdir(a.src))
    def ap(u): return u, clean(f'{a.src}/{u}/{u}.glb', a.x, f'{a.dst}/{u}/{u}.glb')[1]
    with Pool(a.workers) as pl: RES = dict(pl.map(ap, us))
    json.dump(RES, open(f'{a.dst}/clean_stats.json', 'w'), indent=1)
    print('APPLY', a.src, 'x', a.x, 'n', len(RES), '바뀐 물체', sum(r['n_drop'] > 0 for r in RES.values()), '지운 면 비율 평균', round(float(np.mean([r['face_frac_drop'] for r in RES.values()])), 4), flush=True)
