# -*- coding: utf-8 -*-
# A01 외형 정답 (CPU): 자극 영상 프레임 2 ~ 7(fMRI 입력과 같은 프레임, data/shape_targets/vframes, 흰 배경 518²) — 물체 1,404개
#  ① 세밀함 = A-9 전체 표준화 s₁ (prism_a9/app_target_global.npz app[:, 0], ok만)
#  ② 물체 평균 색 L* · a* · b* = 전경(min RGB < 235, A-1 frame_feat와 같은 기준) 화소의 CIELAB 평균, 6프레임 평균
#  ③ 저해상도 자극 그림 = 전경 경계 상자로 자른 뒤(배경 흰색) 16 × 16 RGB, 6프레임 평균 → 768 차원 (주성분은 판독 단계에서 train으로 맞춤)
#  ④ AlexNet 2층 = torchvision AlexNet features.4 출력(224, ImageNet 정규화, 프레임 전체) 6프레임 평균 → 공간 평균 풀링 없이 펼침을 줄이려 6 × 6 평균 풀링 → 192 × 6 × 6 = 6,912 차원
# 사용: python a01_targets.py <W> <out npz>
import os, sys, numpy as np, torch
from PIL import Image
from skimage.color import rgb2lab
from torchvision.models import alexnet, AlexNet_Weights
W, O = sys.argv[1:3]; VF = f'{W}/data/shape_targets/vframes'; torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 6)))
uids = sorted(os.listdir(VF)); net = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
lab, low, alx = [], [], []
for n, u in enumerate(uids):
    fs = [np.array(Image.open(f'{VF}/{u}/{t}.png').convert('RGB')) for t in range(2, 8) if os.path.exists(f'{VF}/{u}/{t}.png')]
    L, Q = [], []
    for f in fs:
        m = f.min(2) < 235
        if m.sum() < 20: m = np.ones(m.shape, bool)
        L.append(rgb2lab(f[m][None].astype(np.float64) / 255)[0].mean(0))
        ys, xs = np.where(m); c = f[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        Q.append(np.array(Image.fromarray(c).resize((16, 16), Image.BOX)).astype(np.float32).ravel() / 255)
    x = torch.from_numpy(np.stack([np.array(Image.fromarray(f).resize((224, 224), Image.BICUBIC)) for f in fs])).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        h = net.features[:5]((x - MEAN) / STD); h = torch.nn.functional.adaptive_avg_pool2d(h, 6).mean(0).flatten()
    lab.append(np.mean(L, 0)); low.append(np.mean(Q, 0)); alx.append(h.numpy())
    if n % 200 == 0: print('A01_TGT', n, len(uids), flush=True)
z = np.load(f'{W}/prism_a9/app_target_global.npz'); K = {str(k).split('/')[-1]: i for i, k in enumerate(z['keys'])}
fine = np.array([z['app'][K[u], 0] if u in K else np.nan for u in uids]); ok = np.array([bool(z['ok'][K[u]]) if u in K else False for u in uids])
np.savez(O, uids=np.array(uids), fine=fine, fine_ok=ok, lab=np.array(lab, np.float32), low=np.array(low, np.float32), alex2=np.array(alx, np.float32))
print('A01_TGT_DONE', len(uids), int(ok.sum()), flush=True)
