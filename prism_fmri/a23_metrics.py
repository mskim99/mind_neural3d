# A-23 (12-14 총괄 인계, 사용자 확인 02:27): Appearance 전용 지표 — 저수준 · 색만 보는 지표를 R2 렌더(6뷰)에 다시 잼. 학습 · 생성 없음
#  PixCorr (MindEye): 흰 배경 합성 RGB → 425 × 425 리사이즈 → 화소 펼쳐 Pearson. 뷰별 → 물체별 6뷰 평균
#  AlexNet(2) · (5) 2-way (MindEye · NeuroPictor): torchvision AlexNet features.4 · features.11 출력(224, ImageNet 정규화, 흰 배경),
#     같은 뷰 번호 안에서 pred_i의 GT_i 상관 > GT_j 상관인 비율(j ≠ i, 103개) → 물체별 6뷰 평균. 우연 50 %
#  색 히스토그램 거리 (DREAM 표 2 "CD"): 전경(알파 > 127) 화소의 RGB 4 × 4 × 4 = 64칸 정규화 히스토그램, |pred − GT| 합 (0 ~ 2, 낮을수록 좋음)
#  Hue 상관 (Mind-Animator Hue-pcc, 계산 세부 원문 미확인): 전경 화소 HSV 색상 36칸 히스토그램(채도 가중) Pearson. 무채색(채도 합 0)이면 그 뷰 제외
# 사용: python a23_metrics.py --gt <GT R2> --sets name=dir ... --keys keys.txt --out O
import argparse, json, os, numpy as np, torch
from PIL import Image
from torchvision.models import alexnet, AlexNet_Weights
ap = argparse.ArgumentParser(); ap.add_argument('--gt', required=True); ap.add_argument('--sets', nargs='+', required=True)
ap.add_argument('--keys', required=True); ap.add_argument('--out', required=True); ap.add_argument('--base', default=None)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 6)))
keys = [l.strip() for l in open(a.keys) if l.strip()]; NV = 6
net = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(p):
    im = Image.open(p).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im)
    return np.array(bg.convert('RGB')), np.array(im)[..., 3] > 127


def chist(rgb, m):
    px = rgb[m] // 64
    if len(px) == 0: return np.zeros(64)
    h = np.bincount(px[:, 0] * 16 + px[:, 1] * 4 + px[:, 2], minlength=64).astype(float); return h / h.sum()


def hhist(rgb, m):
    hsv = np.array(Image.fromarray(rgb).convert('HSV')).astype(float)[m]
    if len(hsv) == 0: return None
    h = np.histogram(hsv[:, 0] / 256 * 36, bins=36, range=(0, 36), weights=hsv[:, 1] / 255)[0]
    return h if h.sum() > 1e-6 else None


def pcorr(x, y):
    x = x - x.mean(); y = y - y.mean(); d = np.sqrt((x * x).sum() * (y * y).sum()); return float((x * y).sum() / d) if d > 0 else np.nan


@torch.no_grad()
def feats(rgbs):
    x = torch.from_numpy(np.stack([np.array(Image.fromarray(r).resize((224, 224), Image.BICUBIC)) for r in rgbs])).permute(0, 3, 1, 2).float() / 255
    x = (x - MEAN) / STD; out = {}
    for i, l in enumerate(net.features):
        x = l(x)
        if i == 4: out[2] = x.flatten(1).numpy()
        if i == 11: out[5] = x.flatten(1).numpy()
    return out


def read(root):
    R = {'rgb': [[None] * len(keys) for _ in range(NV)], 'm': [[None] * len(keys) for _ in range(NV)]}
    for j, k in enumerate(keys):
        d = next(f'{root}/{c}' for c in (k, k + '.obj', k + '.glb') if os.path.isdir(f'{root}/{c}'))
        for v in range(NV):
            R['rgb'][v][j], R['m'][v][j] = load(f'{d}/{v}.png')
    return R


def corrmat(A, B):   # 행별 Pearson, A[i]와 B[j]
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    A /= np.linalg.norm(A, axis=1, keepdims=True); B /= np.linalg.norm(B, axis=1, keepdims=True); return A @ B.T


GT = read(a.gt); N = len(keys)
GF = [feats(GT['rgb'][v]) for v in range(NV)]
GS = [[np.array(Image.fromarray(GT['rgb'][v][j]).resize((425, 425), Image.BICUBIC)).astype(float).ravel() for j in range(N)] for v in range(NV)]
res = {}
for s in a.sets:
    name, root = s.split('=', 1); P = read(root); per = {m: np.full((NV, N), np.nan) for m in ('pixcorr', 'alex2', 'alex5', 'colorhist', 'huepcc')}
    for v in range(NV):
        F = feats(P['rgb'][v])
        for L in (2, 5):
            C = corrmat(F[L].astype(np.float64), GF[v][L].astype(np.float64)); d = np.diag(C)[:, None]
            per[f'alex{L}'][v] = ((d > C).sum(1)) / (N - 1)
        for j in range(N):
            pr, pm, gr, gm = P['rgb'][v][j], P['m'][v][j], GT['rgb'][v][j], GT['m'][v][j]
            per['pixcorr'][v, j] = pcorr(np.array(Image.fromarray(pr).resize((425, 425), Image.BICUBIC)).astype(float).ravel(), GS[v][j])
            per['colorhist'][v, j] = np.abs(chist(pr, pm) - chist(gr, gm)).sum()
            hp, hg = hhist(pr, pm), hhist(gr, gm); per['huepcc'][v, j] = pcorr(hp, hg) if hp is not None and hg is not None else np.nan
    obj = {m: np.nanmean(x, 0).tolist() for m, x in per.items()}
    res[name] = obj; print(name, {m: round(float(np.nanmean(x)), 4) for m, x in obj.items()}, flush=True)
json.dump({'keys': keys, 'per_object': res}, open(f'{a.out}/a23_perobj.json', 'w'))
rng = np.random.default_rng(0); summ = {}
for name in res:
    summ[name] = {m: float(np.nanmean(res[name][m])) for m in res[name]}
    if a.base and name != a.base:
        for m in res[name]:
            d = np.array(res[name][m]) - np.array(res[a.base][m]); d = d[~np.isnan(d)]
            bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
            summ[name][m + '_diff'] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int(len(d))]
json.dump(summ, open(f'{a.out}/a23_summary.json', 'w'), indent=1, ensure_ascii=False); print('A23_DONE')
