# A57: 두 평가 세트의 물체별 짝 차 (B − A), 95 % 구간 = 물체 재표집 2만 회 (시드 42). 식 = a43_test.py(= tex.py, n-way만 100회 뽑기 대신 순위로 기대값을 바로 계산)
# 사용 (fair_eval venv, GPU): python a57_pair.py <A 이름 또는 render_R2 폴더> <B 〃> <out.json> [nway]   — nway를 주면 2-way · 10-way(+ CD · EMD)만(빠름). PSNR · SSIM은 CPU 여러 개로 나눔
#  CD · EMD는 out/<이름>/dist_perobj.csv가 둘 다 있을 때만, GT = gt_render/R2fix
import sys, os, csv, json, math, numpy as np
from PIL import Image; from concurrent.futures import ProcessPoolExecutor
FE = '/home/oem/jhj/fair_eval/fair_eval'; GT = f'{FE}/gt_render/R2fix'
def cpu(x):   # PSNR(흰 배경 합성) · SSIM(425 회색)
    import torch; torch.set_num_threads(1); from torchvision import transforms; from skimage.color import rgb2gray; from skimage.metrics import structural_similarity as ssim
    d, u = x; tt = transforms.ToTensor(); rs = transforms.Resize(425, interpolation=transforms.InterpolationMode.BILINEAR); gray = lambda p: rgb2gray(rs(tt(Image.open(p).convert('RGB'))).permute(1, 2, 0).numpy()); P, S = [], []
    def white(p): im = Image.open(p).convert('RGBA'); bg = Image.new('RGBA', im.size, (255,) * 4); bg.paste(im, (0, 0), im); return np.array(bg.convert('RGB')).astype(np.float64)
    for k in range(6):
        g, p = f'{GT}/{u}/{k}.png', f'{d}/{u}/{k}.png'; P.append(10 * np.log10(255 ** 2 / np.mean((white(g) - white(p)) ** 2))); S.append(ssim(gray(p), gray(g), data_range=1.0, gaussian_weights=True, sigma=1.5, use_sample_covariance=False))
    return float(np.mean(P)), float(np.mean(S))
def nway(p, g, n): b = int((p > p[g]).sum()); M = len(p) - 1; return math.comb(M - b, n - 1) / math.comb(M, n - 1)
if __name__ == '__main__':
    N = sys.argv[1:3]; OUT = sys.argv[3]; FAST = sys.argv[4:] == ['nway']; RD = [n if '/' in n else f'{FE}/out/{n}/render_R2' for n in N]
    K = [l.split('/')[1].strip() for l in open(f'{FE}/core_test_list.txt') if l.strip()]; assert len(K) == 104; R = {u: [{}, {}] for u in K}
    if not FAST:
        with ProcessPoolExecutor(6) as ex:
            for i, d in enumerate(RD):
                for u, (p, s) in zip(K, ex.map(cpu, [(d, u) for u in K])): R[u][i] |= {'PSNR': p, 'SSIM': s}
    import torch; from torchvision import transforms; from torchvision.models import vit_h_14, ViT_H_14_Weights
    w = ViT_H_14_Weights.DEFAULT; vit = vit_h_14(weights=w).cuda().eval(); pre = w.transforms(); tt = transforms.ToTensor()
    if not FAST: import lpips; L = lpips.LPIPS(net='alex', verbose=False).cuda()
    with torch.no_grad():
        for u in K:
            I = [[Image.open(f'{d}/{u}/{k}.png').convert('RGB') for k in range(6)] for d in [GT] + RD]; Q = [torch.stack([vit(pre(x)[None].cuda())[0] for x in v]).softmax(1) for v in I]; gi = Q[0].argmax(1).tolist()
            for i in (0, 1):
                R[u][i] |= {f'{n}way': float(np.mean([nway(Q[i + 1][k], gi[k], n) for k in range(6)])) for n in (2, 10)}
                if not FAST: R[u][i]['LPIPS'] = float(np.mean([float(L(tt(I[0][k])[None].cuda(), tt(I[i + 1][k])[None].cuda())) for k in range(6)]))
    C = [f'{FE}/out/{n}/dist_perobj.csv' for n in N]
    if all(map(os.path.exists, C)):
        for i, p in enumerate(C):
            c = {}
            for r in csv.DictReader(open(p)): [c.setdefault(r['uid'][:30], {}).setdefault(k, []).append(float(r[k])) for k in ('CD', 'EMD')]
            for u in K: R[u][i] |= {k: float(np.mean(x)) for k, x in c[u[:30]].items()}
    B = np.random.default_rng(42).integers(0, 104, (20000, 104)); M = {}
    for k in R[K[0]][0]:
        a, b = (np.array([R[u][i][k] for u in K]) for i in (0, 1)); d = b - a; up = k not in ('LPIPS', 'CD', 'EMD')
        M[k] = {'A': float(a.mean()), 'B': float(b.mean()), 'd': float(d.mean()), 'ci': [float(x) for x in np.percentile(d[B].mean(1), [2.5, 97.5])], 'better': int(((d > 0) if up else (d < 0)).sum())}; print(k, {q: np.round(x, 4).tolist() for q, x in M[k].items()}, flush=True)
    json.dump({'A': N[0], 'B': N[1], 'metric': M, 'obj': R}, open(OUT, 'w')); print('A57_PAIR_DONE')
