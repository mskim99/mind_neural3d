# A-17 (12-08): 생성물 GLB의 baseColor 텍스처에 선형 배율 g (sRGB → linear × g → 1에서 자름 → sRGB). 정점 · 재질의 다른 값 · 알파는 그대로.
# 사용: python a17_gain_glb.py --src <uid/uid.glb 폴더> --out <폴더> --g 1.6
import os, io, json, struct, argparse, numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True); ap.add_argument('--out', required=True); ap.add_argument('--g', type=float, required=True)
a = ap.parse_args()
def s2l(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def l2s(c): return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
def gain_img(data, mime, g):
    im = Image.open(io.BytesIO(data)); mode = im.mode; im = im.convert('RGBA') if 'A' in mode else im.convert('RGB')
    x = np.asarray(im).astype(np.float64) / 255.0
    x[..., :3] = l2s(np.clip(s2l(x[..., :3]) * g, 0, 1))
    o = io.BytesIO(); Image.fromarray(np.round(x * 255).astype(np.uint8)).save(o, format='PNG' if mime == 'image/png' else 'JPEG', **({} if mime == 'image/png' else {'quality': 95}))
    return o.getvalue()
def pad4(b, c=b'\x00'): return b + c * ((4 - len(b) % 4) % 4)
n = 0
for u in sorted(os.listdir(a.src)):
    p = f'{a.src}/{u}/{u}.glb'
    if not os.path.exists(p): continue
    b = open(p, 'rb').read(); jl = struct.unpack('<I', b[12:16])[0]; J = json.loads(b[20:20 + jl]); o = 20 + jl
    bl = struct.unpack('<I', b[o:o + 4])[0]; BIN = b[o + 8:o + 8 + bl]
    assert len(J['buffers']) == 1
    tex_imgs = set()
    for m in J.get('materials', []):
        t = m.get('pbrMetallicRoughness', {}).get('baseColorTexture')
        if t is not None: tex_imgs.add(J['textures'][t['index']]['source'])
    newview = {}
    for ii in tex_imgs:
        im = J['images'][ii]; bv = J['bufferViews'][im['bufferView']]; s = bv.get('byteOffset', 0)
        newview[im['bufferView']] = gain_img(BIN[s:s + bv['byteLength']], im.get('mimeType', 'image/png'), a.g)
    nb = b''
    for k, bv in enumerate(J['bufferViews']):
        s = bv.get('byteOffset', 0); d = newview.get(k, BIN[s:s + bv['byteLength']])
        nb = pad4(nb); bv['byteOffset'] = len(nb); bv['byteLength'] = len(d); nb += d
    nb = pad4(nb); J['buffers'][0]['byteLength'] = len(nb)
    js = pad4(json.dumps(J, separators=(',', ':')).encode(), b' ')
    out = struct.pack('<III', 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(nb)) + struct.pack('<II', len(js), 0x4E4F534A) + js + struct.pack('<II', len(nb), 0x004E4942) + nb
    os.makedirs(f'{a.out}/{u}', exist_ok=True); open(f'{a.out}/{u}/{u}.glb', 'wb').write(out); n += 1
print(f'GAIN_DONE g={a.g} {n}개', flush=True)
