# -*- coding: utf-8 -*-
# A14 S1 감시 지표 보완 (총괄 인계 12-17 S2a 1번, 학습 · 생성 없음 — 이미 있는 0번 뷰 렌더로)
#  ① 보조 질감 지표: 회색조 얕은 층 Gram 거리 — torchvision AlexNet features.0 · 1 (conv1 + ReLU, ImageNet 가중치; VGG 가중치가 서버에 없어 A-23과 같은 AlexNet)
#     그림 = 흰 배경 RGB → 명도(회색) 3채널 복제 → 224², 물체 마스크(생성 렌더 min RGB < 235) 안 특징으로 Gram (채널 × 채널, 화소 수로 나눔)
#     거리 = ‖G(생성 0번 뷰) − G(자극 프레임 0)‖_F / ‖G(자극)‖_F — 자극과 같은 카메라라 같은 방향
#  ② 대조: 렌더 진짜 0번 뷰의 명도를 마스크 안에서 (가) 위상 무작위화(진폭 스펙트럼 유지) (나) 같은 분산 백색잡음으로 바꾼 그림의 Gram 거리 —
#     s₁ · s₂는 파워 스펙트럼만 보므로 (가)는 s₁ · s₂가 같음. 진짜 렌더가 (가) · (나)보다 자극에 가까우면 "잡음 같은 결"이 아니라는 근거
#  짝 차 = 물체별 (진짜 − 섞기), 95 % = 범주 층화 다시 뽑기 5,000번
# 사용 (MinD-3D++ venv): python a14_s1_watch.py --frames <shape_targets/frames> --sets 이름=<eval 폴더> … --pairs 가:나 … --ctrl <렌더 진짜 eval 폴더> --out <json>
import os, json, argparse, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from torchvision.models import alexnet, AlexNet_Weights
p = argparse.ArgumentParser(); p.add_argument('--frames', required=True); p.add_argument('--sets', nargs='+', required=True); p.add_argument('--pairs', nargs='*', default=[])
p.add_argument('--ctrl', default=''); p.add_argument('--out', required=True)
a = p.parse_args(); torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 6)))
net = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).features[:2].eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
def gray(f):
    im = Image.open(f).convert('RGBA'); bg = Image.new('RGBA', im.size, (255, 255, 255, 255)); bg.paste(im, (0, 0), im); x = np.asarray(bg.convert('RGB').resize((224, 224), Image.BILINEAR)).astype(np.float32)
    return x, x.min(2) < 235
def gram(g, m):   # g [224, 224] 0 ~ 255 명도, m 마스크
    x = torch.from_numpy(np.repeat(g[None, None] / 255.0, 3, 1)).float(); x = (x - MEAN) / STD
    with torch.no_grad(): f = net(x)[0]   # [64, 55, 55]
    mm = F.interpolate(torch.from_numpy(m.astype(np.float32))[None, None], size=f.shape[-2:], mode='nearest')[0, 0] > 0.5
    v = f[:, mm]; return (v @ v.t()) / max(int(mm.sum()), 1)
L = lambda x: x @ np.array([0.299, 0.587, 0.114], np.float32)
STIM = {}
def stim_g(u):
    if u not in STIM:
        x, m = gray(f'{a.frames}/{u}/0.png'); STIM[u] = gram(L(x), m)
    return STIM[u]
def dist(G, u): Gs = stim_g(u); return float((G - Gs).norm() / Gs.norm())
OUT = {'sets': {}, 'pairs': {}, 'ctrl': {}}; D = {}
for e in a.sets:
    nm, d = e.split('='); J = json.load(open(f'{d}/eval.json'))['obj']; D[nm] = {}
    for u in J:
        f = f'{d}/r0/{u}.png'
        if not os.path.exists(f): continue
        x, m = gray(f)
        if m.sum() < 200: continue
        D[nm][u] = dist(gram(L(x), m), u)
    OUT['sets'][nm] = {'n': len(D[nm]), 'gram_dist': float(np.mean(list(D[nm].values())))}; print(f'[gram] {nm}: {OUT["sets"][nm]["gram_dist"]:.4f} (n {len(D[nm])})', flush=True)
cat = {}
for e in a.sets:
    J = json.load(open(f'{e.split("=")[1]}/eval.json'))['obj']; cat.update({u: v['cat'] for u, v in J.items()})
rg = np.random.default_rng(0)
for pr in a.pairs:
    x_, y_ = pr.split(':'); U = sorted(set(D[x_]) & set(D[y_])); d = np.array([D[x_][u] - D[y_][u] for u in U]); C = np.array([cat[u] for u in U]); byc = [np.where(C == c)[0] for c in set(C)]
    bs = [d[np.concatenate([rg.choice(v, len(v)) for v in byc])].mean() for _ in range(5000)]
    OUT['pairs'][pr] = [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), int((d < 0).sum()), len(d)]
    print(f'[pair] {pr}: Gram 거리 차 {d.mean():+.4f} [{OUT["pairs"][pr][1]:+.4f}, {OUT["pairs"][pr][2]:+.4f}] · 진짜가 더 가까운 물체 {int((d < 0).sum())}/{len(d)}', flush=True)
if a.ctrl:   # ② 위상 무작위화 · 백색잡음
    J = json.load(open(f'{a.ctrl}/eval.json'))['obj']; R = {'real': [], 'phase': [], 'noise': []}
    for i, u in enumerate(sorted(J)):
        f = f'{a.ctrl}/r0/{u}.png'
        if not os.path.exists(f): continue
        x, m = gray(f)
        if m.sum() < 200: continue
        g = L(x); mu = g[m].mean(); z = np.where(m, g - mu, 0.0); rgi = np.random.default_rng(i)
        ph = np.angle(np.fft.fft2(rgi.standard_normal(z.shape))); zp = np.real(np.fft.ifft2(np.abs(np.fft.fft2(z)) * np.exp(1j * ph)))
        gp = np.where(m, np.clip(mu + zp, 0, 255), g); gn = np.where(m, np.clip(mu + rgi.standard_normal(z.shape) * z[m].std(), 0, 255), g)
        R['real'].append(dist(gram(g, m), u)); R['phase'].append(dist(gram(gp.astype(np.float32), m), u)); R['noise'].append(dist(gram(gn.astype(np.float32), m), u))
    R = {k: np.array(v) for k, v in R.items()}
    OUT['ctrl'] = {k: float(v.mean()) for k, v in R.items()} | {'real_lt_phase': float((R['real'] < R['phase']).mean()), 'real_lt_noise': float((R['real'] < R['noise']).mean())}
    print('[ctrl]', json.dumps(OUT['ctrl']), flush=True)
json.dump(OUT, open(a.out, 'w'), indent=1); print('A14_WATCH_DONE', flush=True)
