# G-9 (12-07, 총괄 13:58): GLB → GPU 래스터 렌더(nvdiffrast, Blender 아님) — 찢어짐 세기용. 앞면 = 회색 음영, 뒷면 = 빨강 음영
#  껍데기가 닫혀 있으면 뒷면은 안 보이고, 창 · 옆 · 지붕이 뚫리면 안쪽(뒷면)이 빨갛게 보인다. 텍스처는 안 씀(형상만)
#  물체마다 박스 가운데 · 가장 긴 변 = 1로 맞춤, y 위(glTF). 뷰 = 방위 --az(도) · 고도 --el, 원근 fov 40°, 거리 1.7, 빛 = 카메라 쪽 + 위
#  meshgen venv. 사용: python g9_glbsnap.py --dirs frz=<glb폴더>,ft=…,g9=… --names <목록> --out <폴더> [--az 45,135,225,315 --el 25 --res 384]
#  출력 <out>/<uid>/<조건>_<방위>.png + <out>/backface.json (조건 · 물체 · 뷰별 보이는 뒷면 픽셀 비율 — 참고 수치, 판정은 눈)
import os, glob, json, argparse, numpy as np, torch, trimesh, imageio
import nvdiffrast.torch as dr
p = argparse.ArgumentParser()
p.add_argument('--dirs', required=True); p.add_argument('--names', required=True); p.add_argument('--out', required=True)
p.add_argument('--az', default='45,135,225,315'); p.add_argument('--el', type=float, default=25); p.add_argument('--res', type=int, default=448)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = 'cuda'; ctx = dr.RasterizeCudaContext()
D = dict(x.split('=', 1) for x in a.dirs.split(',')); U = [l.split()[0] for l in open(a.names) if l.strip()]
def nz(v): return v / np.linalg.norm(v)
def look(eye):
    f = nz(-eye); s = nz(np.cross(f, [0, 1, 0])); u = np.cross(s, f); M = np.eye(4); M[0, :3], M[1, :3], M[2, :3] = s, u, -f; M[:3, 3] = -M[:3, :3] @ eye; return M
fo = 1 / np.tan(np.radians(40) / 2); n_, f_ = 0.1, 10.0
P = np.array([[fo, 0, 0, 0], [0, fo, 0, 0], [0, 0, (f_ + n_) / (n_ - f_), 2 * f_ * n_ / (n_ - f_)], [0, 0, -1, 0]])
BF = {}
for u in U:
    os.makedirs(f'{a.out}/{u}', exist_ok=True)
    for c, d in D.items():
        g = glob.glob(f'{d}/**/{u}.glb', recursive=True)
        if not g: print('없음', c, u, flush=True); continue
        m = trimesh.load(g[0], force='mesh'); v = np.asarray(m.vertices, np.float64); fc = np.asarray(m.faces, np.int64)
        lo, hi = v.min(0), v.max(0); v = (v - (lo + hi) / 2) / (hi - lo).max()
        tri = v[fc]; nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12; cen = tri.mean(1)
        vh = torch.tensor(np.c_[v, np.ones(len(v))], dtype=torch.float32, device=dev); ft = torch.tensor(fc, dtype=torch.int32, device=dev)
        for az in [float(x) for x in a.az.split(',')]:
            eye = 1.7 * np.array([np.cos(np.radians(a.el)) * np.sin(np.radians(az)), np.sin(np.radians(a.el)), np.cos(np.radians(a.el)) * np.cos(np.radians(az))])
            clip = vh @ torch.tensor((P @ look(eye)).T, dtype=torch.float32, device=dev)
            rast, _ = dr.rasterize(ctx, clip[None].contiguous(), ft, (a.res, a.res)); tid = rast[0, ..., 3].long().cpu().numpy() - 1
            front = (np.einsum('ij,ij->i', nrm, eye[None] - cen) > 0); n2 = np.where(front[:, None], nrm, -nrm); Lt = nz(nz(eye) + np.array([0, 1.2, 0])); sh = 0.3 + 0.7 * np.clip(n2 @ Lt, 0, 1)
            col = np.where(front[:, None], sh[:, None] * np.array([0.82, 0.82, 0.85]), sh[:, None] * np.array([0.95, 0.15, 0.15]))
            img = np.ones((a.res, a.res, 3)); hit = tid >= 0; img[hit] = col[tid[hit]]; img = (img[::-1] * 255).astype(np.uint8)
            imageio.imwrite(f'{a.out}/{u}/{c}_{int(az):03d}.png', img)
            BF.setdefault(c, {}).setdefault(u, {})[int(az)] = float((~front[tid[hit]]).mean()) if hit.any() else float('nan')
    print('SNAP', u, flush=True)
json.dump(BF, open(f'{a.out}/backface.json', 'w'), indent=1)
print(f'GLBSNAP_DONE {len(U)}개 × 조건 {list(D)} × 뷰 {a.az}', flush=True)
