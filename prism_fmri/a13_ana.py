# -*- coding: utf-8 -*-
# A13 분석 (총괄 인계 12-16 · 12-18, CPU): 피험자 1 test 104, 시드 42 — 새 Base(a12_Rnb) · (가) ga0 ~ 3 · (나) nb · (다) dc0 ~ 3, 모두 밝기 후처리 뒤 평가 R2
#  세트 지표 = values.txt 8지표 + CLIP 범주(d1_clip json) / 물체 지표 = CD(dist_perobj 시드 평균) · R2 0번 뷰 밝기 · 채도 · C*(a12_analyze 식)
#  세밀함 = R2 6뷰 흰 배경 합성 → a14_tex.tex_np(v10 식) 뷰 평균 → a9 전체 표준화 s₁ · s₂, 범주(GT) 안 r(생성 ↔ 자극) (a14_s3_ana --r2와 같은 식)
#  묶음: 가 = ga0 ~ 3 물체별 평균, 다 = dc0 ~ 3 물체별 평균 (세밀함은 s를 평균한 뒤 r)
#  짝 차 = 물체별 (세트 − base), 95 % = 물체 다시 뽑기 5,000 / 세밀함 Δr = 범주 층화 물체 bootstrap 5,000 · 순열 5,000(한쪽)
#  --a23 <a23_perobj.json>: A-23 물체 값으로 묶음 짝 차도 계산
# 사용: python a13_ana.py --fe <fair_eval> --app_npz … --test_list … --clipdir <폴더> --out <json> [--a23 …]
import os, sys, json, csv, argparse, numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from a14_tex import tex_np
p = argparse.ArgumentParser()
for k in ('fe', 'app_npz', 'test_list', 'clipdir', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--a23', default='')
a = p.parse_args()
SETS = {'base': 'a12_Rnb'} | {f'ga{i}': f'A13_ga{i}' for i in range(4)} | {'nb': 'A13_nb'} | {f'dc{i}': f'A13_dc{i}' for i in range(4)}
GRP = {'가': [f'ga{i}' for i in range(4)], '다': [f'dc{i}' for i in range(4)]}
KEYS = ['R2|2way', 'R2|10way', 'R2|LPIPS', 'R2|PSNR', 'R2|SSIM', 'CD', 'EMD', 'FPD']
CAT = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.test_list) if l.strip()}
Z = np.load(a.app_npz); APP = {str(k).split('/')[-1]: Z['app'][i].astype(np.float64) for i, k in enumerate(Z['keys']) if Z['ok'][i]}
s12 = lambda t: (((t - Z['mt']) / Z['sdt']) @ Z['Vt'][:2].T - Z['mp']) / Z['sdp']


def srgb2lab(rgb):
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883]); f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def whiten(f):
    im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
    if im is None: return None
    if im.ndim == 3 and im.shape[2] == 4: al = im[..., 3:].astype(np.float32) / 255; im = (im[..., :3] * al + 255 * (1 - al)).round().astype(np.uint8)
    return np.ascontiguousarray(im)


def load(nm):
    O = f'{a.fe}/out/{SETS[nm]}'; v = {}
    for l in open(f'{O}/values.txt'):
        t = l.rstrip('\n').split('\t')
        if len(t) >= 2:
            try: v[t[0]] = float(t[1])
            except ValueError: pass
    cd = {}
    for r in csv.DictReader(open(f'{O}/dist_perobj.csv')): cd.setdefault(r['uid'][:30], []).append(float(r['CD']))
    L = os.listdir(f'{O}/render_R2'); ob = {}
    for u in CAT:
        c = [x for x in L if x.startswith(u[:30])]
        if not c: continue
        d = f'{O}/render_R2/{c[0]}'; e = {}
        x = np.asarray(Image.open(f'{d}/0.png').convert('RGBA')).astype(np.float32); m = x[..., 3] > 127
        if m.any():
            rgb = x[..., :3][m]; e['br'] = float(rgb.mean()); e['sat'] = float(((rgb.max(1) - rgb.min(1)) / 255).mean())
            lab = srgb2lab(rgb[::4] / 255); e['C'] = float(np.sqrt(lab[:, 1] ** 2 + lab[:, 2] ** 2).mean())
        T = [r_[0] for r_ in (tex_np(im) for im in (whiten(f'{d}/{k}.png') for k in range(6)) if im is not None) if r_ is not None]
        if len(T) >= 4: e['s'] = s12(np.mean(T, 0))
        if u[:30] in cd: e['cd'] = float(np.mean(cd[u[:30]]))
        ob[u] = e
    cj = f'{a.clipdir}/{SETS[nm]}.json'; clip = None
    if os.path.exists(cj): J = json.load(open(cj)); ok = [J[k]['pred'] == CAT[u] for u in CAT for k in J if k.startswith(u[:30])]; clip = float(np.mean(ok))
    return {'vals': {k: v.get(k) for k in KEYS}, 'clip': clip, 'ob': ob}


D = {nm: load(nm) for nm in SETS}; print('[load] ' + ' · '.join(f'{nm} {len(D[nm]["ob"])}' for nm in D), flush=True)
OB = {nm: D[nm]['ob'] for nm in D}
for g, mem in GRP.items():   # 묶음 = 물체별 평균
    OB[g] = {}
    for u in CAT:
        e = {}
        for k in ('br', 'sat', 'C', 'cd', 's'):
            xs = [OB[m][u][k] for m in mem if u in OB[m] and k in OB[m][u]]
            if len(xs) == len(mem): e[k] = np.mean(xs, 0)
        OB[g][u] = e
rg = np.random.default_rng(0)


def boot(d):
    d = np.asarray(d, float); b = d[rg.integers(0, len(d), (5000, len(d)))].mean(1); return [float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(d))]


def rw(S, T, C):
    S, T = S.copy(), T.copy()
    for c in set(C): m = C == c; S[m] -= S[m].mean(); T[m] -= T[m].mean()
    return float(np.corrcoef(S, T)[0, 1])


def fine(X, Y=None):   # 범주 안 r (s₁ · s₂), Y 있으면 Δr X − Y
    U = [u for u in CAT if 's' in OB[X].get(u, {}) and u in APP and (Y is None or 's' in OB[Y].get(u, {}))]
    C = np.array([CAT[u] for u in U]); T = np.array([APP[u] for u in U]); SX = np.array([OB[X][u]['s'] for u in U])
    if Y is None: return {'r': [rw(SX[:, j], T[:, j], C) for j in range(2)], 'n': len(U)}
    SY = np.array([OB[Y][u]['s'] for u in U])
    f = lambda idx, sx=SX, sy=SY: np.array([rw(sx[idx, j], T[idx, j], C[idx]) - rw(sy[idx, j], T[idx, j], C[idx]) for j in range(2)])
    al = np.arange(len(U)); d0 = f(al); byc = {}
    for i, c in enumerate(C): byc.setdefault(c, []).append(i)
    bs = np.array([f(np.concatenate([rg.choice(v, len(v)) for v in byc.values()])) for _ in range(5000)])
    pm = []
    for _ in range(5000):
        m = (rg.random(len(U)) < 0.5)[:, None]; pm.append(f(al, np.where(m, SY, SX), np.where(m, SX, SY)))
    pm = np.array(pm); pv = [(1 + (pm[:, j] >= d0[j]).sum()) / (1 + len(pm)) for j in range(2)]
    return {f's{j + 1}': [float(d0[j]), float(np.percentile(bs[:, j], 2.5)), float(np.percentile(bs[:, j], 97.5)), float(pv[j])] for j in range(2)} | {'n': len(U)}


OUT = {'sets': {}, 'pairs': {}, 'fine': {}, 'fine_d': {}}
for nm in list(SETS) + list(GRP):
    if nm in SETS: v, cl = D[nm]['vals'], D[nm]['clip']
    else: v = {k: float(np.mean([D[m]['vals'][k] for m in GRP[nm]])) for k in KEYS}; cl = float(np.mean([D[m]['clip'] for m in GRP[nm]])) if all(D[m]['clip'] is not None for m in GRP[nm]) else None
    E = OB[nm]; S = {k: float(np.mean([e[k] for e in E.values() if k in e])) for k in ('br', 'sat', 'C')}
    OUT['sets'][nm] = {'vals': v, 'clip': cl, **S}; OUT['fine'][nm] = fine(nm)
    print(f'[set] {nm:4s} ' + ' '.join(f'{k.split("|")[-1]} {v[k]:.4f}' for k in KEYS if v[k] is not None) + (f' CLIP {cl:.3f}' if cl is not None else '') +
          f' | 밝기 {S["br"]:.1f} 채도 {S["sat"]:.3f} C* {S["C"]:.2f} | 세밀함 r s₁ {OUT["fine"][nm]["r"][0]:.3f} s₂ {OUT["fine"][nm]["r"][1]:.3f}', flush=True)
for nm in [x for x in list(SETS) + list(GRP) if x != 'base']:
    U = [u for u in CAT if u in OB[nm] and u in OB['base']]
    OUT['pairs'][nm] = {k: boot([OB[nm][u][k] - OB['base'][u][k] for u in U if k in OB[nm][u] and k in OB['base'][u]]) for k in ('cd', 'br', 'sat', 'C')}
    print(f'[pair] {nm}-base ' + ' | '.join(f'{k} {w[0]:+.4f} [{w[1]:+.4f}, {w[2]:+.4f}]' for k, w in OUT['pairs'][nm].items()), flush=True)
for nm in ('가', 'nb', '다'):
    OUT['fine_d'][nm] = fine(nm, 'base'); F = OUT['fine_d'][nm]
    print(f'[Δr] {nm}-base s₁ {F["s1"][0]:+.3f} [{F["s1"][1]:+.3f}, {F["s1"][2]:+.3f}] p {F["s1"][3]:.4f} · s₂ {F["s2"][0]:+.3f} [{F["s2"][1]:+.3f}, {F["s2"][2]:+.3f}] p {F["s2"][3]:.4f}', flush=True)
if a.a23:
    A = json.load(open(a.a23)); K = A['keys']; P = A['per_object']; OUT['a23'] = {}
    for g, mem in list(GRP.items()) + [('nb', ['nb'])]:
        OUT['a23'][g] = {}
        for m in P['base']:
            G = np.nanmean([P[x][m] for x in mem], 0); d = G - np.array(P['base'][m]); d = d[~np.isnan(d)]
            OUT['a23'][g][m] = [float(np.nanmean(G))] + boot(d)
        print(f'[a23] {g}-base ' + ' | '.join(f'{m} {w[0]:.3f} Δ {w[1]:+.3f} [{w[2]:+.3f}, {w[3]:+.3f}]' for m, w in OUT['a23'][g].items()), flush=True)
json.dump(OUT, open(a.out, 'w'), indent=1, ensure_ascii=False, default=float); print('A13_ANA_DONE', flush=True)
