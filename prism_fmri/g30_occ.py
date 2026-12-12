# G-30 (12-12): 점유 종류별 무학습 대조 — 점유 만들기(make) · 통계(stats)
#  make : <meshes>/<uid>.obj → prep_shape_targets.py와 같은 정규화(bbox 중심, 가장 긴 변 1) → 공식 TRELLIS voxelize와 같은 함수
#         (Open3D VoxelGrid.create_from_triangle_mesh_within_bounds, voxel 1/64, [−0.5, 0.5]³, 꼭짓점 ±(0.5 − 1e-6)로 자름) = 공식 점유
#         + 지금 정답(점 20만) · 겉면 정답(band 2)을 그대로 → 모두 TRELLIS 좌표(np.flip(g.transpose(0, 2, 1), 1), g29_iou.py와 같은 변환)로 <occ>/<종류>/<uid>.npy (packbits)
#  stats: 종류마다 칸 수 · 공식 대비 놓친 칸 · 더 켠 칸 · IoU · 6-이웃 덩어리 수 · 한 칸 벽 비율(어느 축이든 양쪽 이웃이 비어 있는 칸)
# 사용: python g30_occ.py make <uids.txt> <meshes> <점20만 voxels> <겉면 voxels> <occ>  /  python g30_occ.py stats <uids.txt> <occ> <out.json> <objects.txt>
import sys, os, json
import numpy as np
ld = lambda f: np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
sv = lambda f, o: np.save(f, np.packbits(o.reshape(-1)))
tr = lambda g: np.flip(g.transpose(0, 2, 1), axis=1).copy()
if sys.argv[1] == 'make':
    import open3d as o3d, trimesh
    UL, M, P2, SF, O = sys.argv[2:7]; U = [l.strip() for l in open(UL) if l.strip()]
    for k in ('off', 'p200k', 'surf'): os.makedirs(f'{O}/{k}', exist_ok=True)
    for u in U:
        m = trimesh.load(f'{M}/{u}.obj', file_type='obj', force='mesh', process=False)
        v = np.asarray(m.vertices, np.float64); lo, hi = v.min(0), v.max(0); v = np.clip((v - (lo + hi) / 2) / (hi - lo).max(), -0.5 + 1e-6, 0.5 - 1e-6)
        mm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(np.asarray(m.faces, np.int32)))
        vg = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(mm, voxel_size=1 / 64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
        idx = np.array([x.grid_index for x in vg.get_voxels()]); assert idx.min() >= 0 and idx.max() < 64
        g = np.zeros((64, 64, 64), bool); g[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        sv(f'{O}/off/{u}.npy', tr(g)); sv(f'{O}/p200k/{u}.npy', tr(ld(f'{P2}/{u}.npy'))); sv(f'{O}/surf/{u}.npy', tr(ld(f'{SF}/{u}.npy')))
        print(u, 'off', int(g.sum()), 'p200k', int(ld(f'{P2}/{u}.npy').sum()), flush=True)
    print('OCC_MAKE_DONE', len(U))
else:
    from scipy import ndimage
    UL, O, OUT, OBJ = sys.argv[2:6]; U = [l.strip() for l in open(UL) if l.strip()]
    CAT = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(OBJ) if l.strip()}
    S6 = ndimage.generate_binary_structure(3, 1)
    def thin(o):
        p = np.pad(o, 1); c = p[1:-1, 1:-1, 1:-1]; t = np.zeros_like(c)
        for ax in range(3):
            a = np.roll(p, 1, ax)[1:-1, 1:-1, 1:-1]; b = np.roll(p, -1, ax)[1:-1, 1:-1, 1:-1]; t |= c & ~a & ~b
        return float(t.sum() / max(c.sum(), 1))
    R = {}
    for k in sorted(os.listdir(O)):
        r = {}
        for u in U:
            f = f'{O}/{k}/{u}.npy'
            if not os.path.exists(f): continue
            o = ld(f); g = ld(f'{O}/off/{u}.npy'); n = int(o.sum())
            r[u] = {'cat': CAT[u], 'n': n, 'miss': float((g & ~o).sum() / g.sum()), 'extra': float((o & ~g).sum() / g.sum()),
                    'iou': float((g & o).sum() / (g | o).sum()), 'cc6': int(ndimage.label(o, S6)[1]), 'thin': thin(o)}
        R[k] = r
        for nm, sel in (('전체', lambda c: True), ('차', lambda c: c == '02958343'), ('그 밖', lambda c: c != '02958343')):
            v = [e for e in r.values() if sel(e['cat'])]
            if v: print(f'{k} {nm} {len(v)} | ' + ' '.join(f'{q} {np.mean([e[q] for e in v]):.3f}' for q in ('n', 'miss', 'extra', 'iou', 'cc6', 'thin')), flush=True)
    json.dump(R, open(OUT, 'w'), indent=0); print('OCC_STATS_DONE')
