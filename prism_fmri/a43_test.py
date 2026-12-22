# -*- coding: utf-8 -*-
# A43 test 104 (피험자 1 · 시드 42): 끔 ↔ ViT a — 8지표 물체별 짝 차 · 범주 안 r(s₁ · s₂) · 얼룩 (평가 R2 렌더, 밝기 후처리 뒤, 고친 GT)
#  지표 식은 tex.py와 같음. n-way만 100회 뽑기 대신 순위로 기대값을 바로 계산(짝 차에서 뽑기 잡음 제거) → 표에는 tex.py 값, 구간에는 이 값
#  사용 (fair_eval venv = lpips): python a43_test.py feat … → (MinD-3D++ venv = cv2) python a43_test.py ana …
import os, sys, json, math, numpy as np
FE = '/home/oem/jhj/fair_eval/fair_eval'; W = '/home/oem/jhj/MinD-3D++'; NM = {'off': 'A43_off_s1', 'vit': 'A43_vit_s1'}; OUT = f'{W}/prism_a43/test/obj.json'
if sys.argv[1] == 'feat':
    import torch, lpips; from PIL import Image; from torchvision import transforms; from torchvision.models import vit_h_14, ViT_H_14_Weights; from skimage.color import rgb2gray; from skimage.metrics import structural_similarity as ssim
    w = ViT_H_14_Weights.DEFAULT; vit = vit_h_14(weights=w).cuda().eval(); pre = w.transforms(); L = lpips.LPIPS(net='alex', verbose=False).cuda(); tt = transforms.ToTensor(); rs = transforms.Resize(425, interpolation=transforms.InterpolationMode.BILINEAR)
    def white(p): im = Image.open(p).convert('RGBA'); bg = Image.new('RGBA', im.size, (255,) * 4); bg.paste(im, (0, 0), im); return np.array(bg.convert('RGB')).astype(np.float64)
    K = [l.strip() for l in open(f'{FE}/out/{NM["off"]}/keys.txt') if l.strip()]; R = {}; f = lambda im: vit(pre(im).unsqueeze(0).cuda()).squeeze().softmax(0)
    def nway(p, g, n): b = int((p > p[g]).sum()); N = len(p) - 1; return math.comb(N - b, n - 1) / math.comb(N, n - 1)
    with torch.no_grad():
        for i, u in enumerate(K):
            gd = f'{FE}/gt_render/R2fix/{u}'; G = [Image.open(f'{gd}/{k}.png').convert('RGB') for k in range(6)]; gi = [int(f(x).argmax()) for x in G]; R[u] = {}
            for s, nm in NM.items():
                pd = f'{FE}/out/{nm}/render_R2/{u}'; v = {k: [] for k in ('2way', '10way', 'LPIPS', 'PSNR', 'SSIM')}
                for k in range(6):
                    p = Image.open(f'{pd}/{k}.png').convert('RGB'); q = f(p); v['2way'].append(nway(q, gi[k], 2)); v['10way'].append(nway(q, gi[k], 10))
                    v['LPIPS'].append(float(L(tt(G[k])[None].cuda(), tt(p)[None].cuda()))); v['PSNR'].append(10 * np.log10(255 ** 2 / np.mean((white(f'{gd}/{k}.png') - white(f'{pd}/{k}.png')) ** 2)))
                    v['SSIM'].append(float(ssim(rgb2gray(rs(tt(p)).permute(1, 2, 0).numpy()), rgb2gray(rs(tt(G[k])).permute(1, 2, 0).numpy()), data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)))
                R[u][s] = {k: float(np.mean(x)) for k, x in v.items()}
            if i % 20 == 0: print(i, len(K), flush=True)
    json.dump(R, open(OUT, 'w')); print('FEAT_DONE', len(R)); sys.exit()
import cv2, csv; from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from a14_tex import tex_np; import a43_val; from a43_val import rw
def rd4(p):
    x = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if x.shape[2] == 4: al = x[..., 3:].astype(np.float32) / 255; x = (x[..., :3] * al + 255 * (1 - al)).round().astype(np.uint8)
    return x
a43_val.rd = lambda p: cv2.resize(rd4(p).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
Z = np.load(f'{W}/prism_a9/app_target_global.npz'); s12 = lambda t: (((t - Z['mt']) / Z['sdt']) @ Z['Vt'][:2].T - Z['mp']) / Z['sdp']
def job(x):
    d, tex = x; cv2.setNumThreads(1); P = [f'{d}/{k}.png' for k in range(6)]; o = {'stain': a43_val.P(P)}
    if tex:
        T, B, S = [], [], []
        for p in P:
            im = np.ascontiguousarray(rd4(p)); r = tex_np(im); fg = im.min(2) < 235; px = im[fg].astype(np.float32); T += [r[0]] if r is not None else []
            if len(px): B.append(px.mean()); S.append(((px.max(1) - px.min(1)) / 255).mean())
        o |= {'s': s12(np.mean(T, 0)).tolist() if len(T) >= 4 else None, 'bright': float(np.mean(B)), 'sat': float(np.mean(S))}
    return o
if __name__ == '__main__':
    R = json.load(open(OUT)); APP = {str(k).split('/')[-1][:30]: Z['app'][i] for i, k in enumerate(Z['keys']) if Z['ok'][i]}; CAT = {}
    for l in open(sys.argv[2]):
        if '/' in l: c, u = l.strip().split('/')[:2]; CAT[u[:30]] = (c, u)
    U = [u for u in R if u[:30] in CAT]; F = f'{W}/data/shape_targets/frames'; print('물체', len(U), '/', len(R)); X = {}
    with ProcessPoolExecutor(6) as ex:
        for s, nm in NM.items(): X[s] = list(ex.map(job, [(f'{FE}/out/{nm}/render_R2/{u}', True) for u in U]))
        X['stim'] = list(ex.map(job, [(f'{F}/{CAT[u[:30]][1]}', False) for u in U])); X['gt'] = list(ex.map(job, [(f'{FE}/gt_render/R2fix/{u}', False) for u in U]))
    for s, nm in NM.items():
        D = {}
        for r in csv.DictReader(open(f'{FE}/out/{nm}/dist_perobj.csv')): [D.setdefault(r['uid'][:30], {}).setdefault(k, []).append(float(r[k])) for k in ('CD', 'EMD')]
        for u in U: R[u][s] |= {k: float(np.mean(v)) for k, v in D[u[:30]].items()}
    rng = np.random.default_rng(0); q = lambda b: [round(float(x), 4) for x in np.percentile(b, [2.5, 97.5])]; O = {'n': len(U), 'metric': {}}
    for k in ('2way', '10way', 'CD', 'EMD', 'LPIPS', 'PSNR', 'SSIM'):
        a, b = (np.array([R[u][s][k] for u in U]) for s in ('off', 'vit')); d = b - a; O['metric'][k] = [a.mean(), b.mean(), d.mean(), q(d[rng.integers(0, len(d), (10000, len(d)))].mean(1))]; print(k, *np.round(O['metric'][k][:3], 4), O['metric'][k][3])
    ok = [i for i, u in enumerate(U) if u[:30] in APP and X['off'][i]['s'] and X['vit'][i]['s']]; C = np.array([CAT[U[i][:30]][0] for i in ok]); T = np.array([APP[U[i][:30]] for i in ok]); S = {s: np.array([X[s][i]['s'] for i in ok]) for s in NM}
    by = [np.where(C == c)[0] for c in np.unique(C)]; B = [np.concatenate([rng.choice(b, len(b)) for b in by]) for _ in range(5000)]; r = {s: rw(S[s], T, C) for s in NM}; db = np.array([rw(S['vit'][i], T[i], C[i]) - rw(S['off'][i], T[i], C[i]) for i in B])
    O['r'] = {'n': len(ok), 'off': r['off'].tolist(), 'vit': r['vit'].tolist(), 'd': (r['vit'] - r['off']).tolist(), 'ci': [q(db[:, 0]), q(db[:, 1])]}; print('따라감', O['r'])
    K = {n: np.array([x['stain'] for x in v]) for n, v in X.items()}; g = np.all([np.isfinite(v).all(1) for v in K.values()], 0); st = {n: np.maximum(K[n] - K['stim'], 0)[g] for n in ('off', 'vit', 'gt')}; d = st['vit'] - st['off']; sb = d[rng.integers(0, len(d), (5000, len(d)))].mean(1)
    O['stain'] = {'n': int(g.sum()), **{n: v.mean(0).tolist() for n, v in st.items()}, 'd': d.mean(0).tolist(), 'ci': [q(sb[:, 0]), q(sb[:, 1])]}; print('얼룩', O['stain'])
    for k in ('bright', 'sat'): O[k] = {s: float(np.mean([x[k] for x in X[s]])) for s in NM}; print(k, O[k])
    O['obj'] = {u: {'cat': CAT[u[:30]][0], 'uid': CAT[u[:30]][1], 'm': R[u], 'off': X['off'][i], 'vit': X['vit'][i], 'stim': X['stim'][i], 'T': APP[u[:30]].tolist() if u[:30] in APP else None} for i, u in enumerate(U)}
    json.dump(O, open(f'{W}/prism_a43/test/ana.json', 'w')); print('A43_TEST_ANA_DONE')
