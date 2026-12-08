# G-17 (12-09, 총괄 인계 · 사용자 확인 02:52): 높이 / 바닥 지름 비율 r = log(H / D)
#  H = 표면 점 세로(y) 1 ~ 99 백분위 폭, D = 수평면(xz)에 투영한 점의 중앙값 중심 반지름 99 백분위 × 2 (yaw 불변, 이상치 제거)
#  생성물 GLB · GT 메시에 같은 규칙. 점 8,000개(무채색). 평가 번들과 같은 축: GLB 그대로(+x,+y,+z = y-up), GT = ShapeNet v2 y-up
import numpy as np, trimesh
N = 8000
def points(path, n=N, seed=0):
    m = trimesh.load(path, force='mesh'); return np.asarray(trimesh.sample.sample_surface(m, n, seed=seed)[0], np.float64)
def ratio(P):
    y = P[:, 1]; H = np.percentile(y, 99) - np.percentile(y, 1)
    xz = P[:, [0, 2]]; c = np.median(xz, 0); D = 2 * np.percentile(np.linalg.norm(xz - c, axis=1), 99)
    return float(np.log(max(H, 1e-9) / max(D, 1e-9))), float(H), float(D)
def scale_y(mesh, k):
    """메시 중심(bbox 가운데) 기준 세로축만 k배 — UV · 연결 유지, 법선은 trimesh가 다시 계산"""
    c = (mesh.bounds[0] + mesh.bounds[1]) / 2; T = np.eye(4); T[1, 1] = k; T[1, 3] = c[1] * (1 - k)
    mesh.apply_transform(T); return mesh
