# A-18: GLB baseColor 텍스처 평균 L* (텍스처에서 0이 아닌 화소, sRGB → CIELAB D65) + 1단계 점유가 기준(P-10)과 같은지 IoU
# 사용 (meshgen venv): python a18_lstar.py <out.json> <기준 gen 폴더> <세트 gen 폴더>...
import sys, os, glob, json, numpy as np, trimesh
def lstar(glb):
    s = trimesh.load(glb, force='scene'); px = []
    for g in s.geometry.values():
        t = getattr(getattr(g.visual, 'material', None), 'baseColorTexture', None)
        if t is not None: a = np.asarray(t.convert('RGB')).reshape(-1, 3).astype(np.float64) / 255; px.append(a[a.sum(1) > 0])
    a = np.concatenate(px); lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4); Y = lin @ np.array([0.2126, 0.7152, 0.0722])
    return float(np.mean(np.where(Y > 216 / 24389, 116 * np.cbrt(Y) - 16, Y * 24389 / 27)))
occ = lambda f: np.unpackbits(np.load(f)).astype(bool)
O, REF, SETS = sys.argv[1], sys.argv[2], sys.argv[3:]; R = {}
for S in [REF] + SETS:
    r = {}
    for d in sorted(glob.glob(f'{S}/*/')):
        u = os.path.basename(d.rstrip('/')); g = f'{d}{u}.glb'
        if not os.path.exists(g): continue
        e = {'L': round(lstar(g), 2)}
        if S != REF and os.path.exists(f'{d}occ.npy') and os.path.exists(f'{REF}/{u}/occ.npy'):
            a, b = occ(f'{d}occ.npy'), occ(f'{REF}/{u}/occ.npy'); e['iou_ref'] = round(float((a & b).sum() / max((a | b).sum(), 1)), 4)
        r[u] = e
    R[S] = r
    L = [v['L'] for v in r.values()]; I = [v['iou_ref'] for v in r.values() if 'iou_ref' in v]
    print(f'{S}: n {len(r)} · 텍스처 L* 평균 {np.mean(L):.2f}' + (f' · 1단계 IoU(기준과) 평균 {np.mean(I):.4f} 최소 {np.min(I):.4f}' if I else ''), flush=True)
json.dump(R, open(O, 'w'), indent=0)
