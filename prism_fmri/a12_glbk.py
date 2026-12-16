# -*- coding: utf-8 -*-
# A12 (총괄 인계 12-16, 사용자 확인 15:24): 생성 뒤 렌더 밝기 보정 — GLB 재질 base color(텍스처)를 물체마다 k배 (밝기 조향 β 0.6 대신)
#  scale  : GLB 안 baseColorTexture 그림을 sRGB → 선형으로 풀어 k를 곱하고 다시 sRGB (알파 그대로), baseColorFactor만 있는 재질은 그 RGB를 선형 k배.
#           k 제한: k ≤ KMAX(3), k ≤ 1 / (텍스처 선형 값 99번째 백분위 — 단일 튀는 칸 무시) → 그 뒤 1을 넘는 칸만 1로 자름. 다른 버퍼 · 메시는 바이트 그대로
#  bright : 렌더 폴더(<uid>*/0.png, RGBA)의 물체별 평균 밝기 = 전경(알파 > 127) 화소 RGB 평균 0 ~ 255 (A06 "평균 밝기"와 같은 식)
#  target_frames : train 자극 프레임 0 물체별 전경(min RGB < 235) 평균 RGB 0 ~ 255의 평균 (R가 목표)
#  k      : 목표 T · 지금 밝기 b · 지금 k → 새 k = k · (T / b)^gamma (gamma 1 = 첫 A12, 2.2 = 재실행: 렌더 밝기 ≈ k^(1/2.2)), |b − T| < tol이면 그대로, 제한 k ≤ kmax · k ≤ 1 / p99
import os, sys, io, json, glob, struct, argparse, numpy as np
from PIL import Image
KMAX = 3.0


def read_glb(f):
    b = open(f, 'rb').read(); mg, ver, ln = struct.unpack('<III', b[:12]); assert mg == 0x46546C67, f'GLB 아님 {f}'
    o = 12; J = None; BIN = b''
    while o < ln:
        cl, ct = struct.unpack('<II', b[o:o + 8]); d = b[o + 8:o + 8 + cl]; o += 8 + cl
        if ct == 0x4E4F534A: J = json.loads(d.decode('utf-8'))
        elif ct == 0x004E4942: BIN = d
    return J, BIN


def write_glb(f, J, BIN):
    js = json.dumps(J, separators=(',', ':')).encode('utf-8'); js += b' ' * ((4 - len(js) % 4) % 4); BIN += b'\0' * ((4 - len(BIN) % 4) % 4)
    out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(BIN)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(BIN), 0x004E4942) + BIN
    open(f, 'wb').write(out)


s2l = lambda x: np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
l2s = lambda x: np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.clip(x, 0, None), 1 / 2.4) - 0.055)


def base_images(J):   # baseColorTexture가 가리키는 image 번호들
    out = set()
    for m in J.get('materials', []):
        t = (m.get('pbrMetallicRoughness') or {}).get('baseColorTexture')
        if t is not None: out.add(J['textures'][t['index']]['source'])
    return sorted(out)


def view_bytes(J, BIN, bv):
    v = J['bufferViews'][bv]; s = v.get('byteOffset', 0); return BIN[s:s + v['byteLength']]


def tex_p99(f):   # 텍스처 선형 값 99번째 백분위 (RGB 전체)
    J, BIN = read_glb(f); vals = []
    for ii in base_images(J):
        im = Image.open(io.BytesIO(view_bytes(J, BIN, J['images'][ii]['bufferView']))).convert('RGBA'); x = np.asarray(im).astype(np.float32) / 255
        m = x[..., 3] > 0; vals.append(s2l(x[..., :3][m]).ravel())
    for m in J.get('materials', []):
        pb = m.get('pbrMetallicRoughness') or {}
        if 'baseColorTexture' not in pb and 'baseColorFactor' in pb: vals.append(np.array(pb['baseColorFactor'][:3], np.float32))
    v = np.concatenate(vals) if vals else np.array([1.0]); return float(np.percentile(v, 99)) if v.size else 1.0


def scale_glb(fi, fo, k):
    J, BIN = read_glb(fi); imgs = base_images(J); rep = {}
    for ii in imgs:
        im0 = J['images'][ii]; raw = view_bytes(J, BIN, im0['bufferView']); im = Image.open(io.BytesIO(raw)); fmt = im.format or 'PNG'
        x = np.asarray(im.convert('RGBA')).astype(np.float32) / 255; rgb = np.clip(l2s(np.clip(s2l(x[..., :3]) * k, 0, 1)), 0, 1)
        y = np.concatenate([rgb, x[..., 3:]], -1) if im.mode in ('RGBA', 'LA') else rgb
        bio = io.BytesIO(); Image.fromarray((y * 255 + 0.5).astype(np.uint8)).save(bio, format='PNG'); rep[im0['bufferView']] = bio.getvalue(); im0['mimeType'] = 'image/png'
    for m in J.get('materials', []):
        pb = m.get('pbrMetallicRoughness') or {}
        if 'baseColorTexture' not in pb and 'baseColorFactor' in pb: pb['baseColorFactor'] = [float(min(1.0, c * k)) for c in pb['baseColorFactor'][:3]] + list(pb['baseColorFactor'][3:])
    nb = b'';
    for i, v in enumerate(J['bufferViews']):   # 버퍼 다시 이어 붙이기 (4바이트 정렬, 바꾼 그림만 새 바이트)
        d = rep.get(i, view_bytes(J, BIN, i)); pad = (4 - len(nb) % 4) % 4; nb += b'\0' * pad; v['byteOffset'] = len(nb); v['byteLength'] = len(d); nb += d
    J['buffers'][0]['byteLength'] = len(nb); write_glb(fo, J, nb); return len(imgs)


def bright_dir(d):
    out = {}
    for f in sorted(glob.glob(f'{d}/*/0.png')):
        u = os.path.basename(os.path.dirname(f))[:32]; x = np.asarray(Image.open(f).convert('RGBA')).astype(np.float32); m = x[..., 3] > 127
        if m.any(): out[u] = float(x[..., :3][m].mean())
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['bright', 'target_frames', 'k', 'scale', 'test'])
    p.add_argument('--dir', default=''); p.add_argument('--out', default=''); p.add_argument('--frames', default=''); p.add_argument('--list', default='')
    p.add_argument('--target', type=float, default=0); p.add_argument('--bright', default=''); p.add_argument('--kin', default='')
    p.add_argument('--glb_in', default=''); p.add_argument('--glb_out', default=''); p.add_argument('--kjson', default='')
    p.add_argument('--gamma', type=float, default=1.0); p.add_argument('--kmax', type=float, default=KMAX); p.add_argument('--tol', type=float, default=0.0)
    a = p.parse_args()
    if a.mode == 'bright':
        B = bright_dir(a.dir); json.dump(B, open(a.out, 'w'), indent=0); print(f'BRIGHT {a.dir} 물체 {len(B)} 평균 {np.mean(list(B.values())):.2f}', flush=True)
    elif a.mode == 'target_frames':   # train 자극 프레임 0
        U = [l.strip().split('/')[1] for l in open(a.list) if l.strip()]; V = []
        for u in U:
            f = f'{a.frames}/{u}/0.png'
            if not os.path.exists(f): continue
            x = np.asarray(Image.open(f).convert('RGB')).astype(np.float32); m = x.min(-1) < 235
            if m.any(): V.append(float(x[m].mean()))
        r = {'target': float(np.mean(V)), 'n': len(V), 'median': float(np.median(V))}; json.dump(r, open(a.out, 'w')); print('TARGET_FRAMES', r, flush=True)
    elif a.mode == 'k':   # 새 k = 이전 k × T / b, 제한
        B = json.load(open(a.bright)); K0 = json.load(open(a.kin)) if a.kin else {}; R = {}
        for gl in sorted(glob.glob(f'{a.glb_in}/*/*.glb')):
            u = os.path.basename(gl)[:-4][:32]; uu = [x for x in B if x.startswith(u[:32])]
            if not uu: continue
            k0 = K0.get(u, {}).get('k', 1.0); b = B[uu[0]]; conv = a.tol > 0 and abs(b - a.target) < a.tol
            kn = k0 if conv else k0 * (a.target / max(b, 1e-3)) ** a.gamma; p99 = tex_p99(gl); cap = min(a.kmax, 1.0 / max(p99, 1e-6))
            R[u] = {'k': float(min(kn, cap)), 'k_raw': float(kn), 'cap': float(cap), 'capped': bool(kn > cap), 'b': b, 'p99': p99, 'conv': bool(conv)}
        json.dump(R, open(a.out, 'w'), indent=0); ks = np.array([v['k'] for v in R.values()])
        print(f'K 물체 {len(R)} · k 평균 {ks.mean():.3f} 중앙 {np.median(ks):.3f} 범위 {ks.min():.3f} ~ {ks.max():.3f} · 제한 걸림 {sum(v["capped"] for v in R.values())} (상한 {sum(v["capped"] and v["cap"] >= a.kmax - 1e-6 for v in R.values())} · p99 {sum(v["capped"] and v["cap"] < a.kmax - 1e-6 for v in R.values())}) · 이미 목표 ±{a.tol:g} {sum(v["conv"] for v in R.values())} · b 평균 {np.mean([v["b"] for v in R.values()]):.1f}', flush=True)
    elif a.mode == 'scale':   # glb_in/<u>/<u>.glb → glb_out/<u>/<u>.glb (k json)
        K = json.load(open(a.kjson)); n = 0
        for gl in sorted(glob.glob(f'{a.glb_in}/*/*.glb')):
            u = os.path.basename(gl)[:-4]; k = K.get(u[:32], {}).get('k', 1.0); od = f'{a.glb_out}/{os.path.basename(os.path.dirname(gl))}'; os.makedirs(od, exist_ok=True)
            scale_glb(gl, f'{od}/{os.path.basename(gl)}', k); n += 1
        print(f'SCALE {n}개 → {a.glb_out}', flush=True)
    elif a.mode == 'test':   # k = 1이면 그림 말고 바이트가 같은지 · 그림이 다시 읽히는지
        import trimesh
        gl = sorted(glob.glob(f'{a.glb_in}/*/*.glb'))[0]; scale_glb(gl, a.glb_out, 1.0); J0, B0 = read_glb(gl); J1, B1 = read_glb(a.glb_out)
        m0 = trimesh.load(gl, force='mesh'); m1 = trimesh.load(a.glb_out, force='mesh')
        print('TEST', os.path.basename(gl)[:8], '| 그림', len(base_images(J0)), '| 꼭짓점 같음', bool(np.array_equal(m0.vertices, m1.vertices)), '| p99', round(tex_p99(gl), 4),
              '| 그림 형식', [J0['images'][i].get('mimeType') for i in base_images(J0)], flush=True)
