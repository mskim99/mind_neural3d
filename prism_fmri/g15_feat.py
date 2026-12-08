# G-15 (12-08 총괄 인계, 사용자 확인 15:41): Geometric Module 입력 = P-10 인코더 출력(세 갈래로 나뉘기 전) — 피험자 ViT 토큰 → feat_norm(학습 때와 같은 식) → 프레임 2 ~ 7 평균 [257, 1024] fp16
# 사용 (MinD-3D++ venv, 실행 위치 $W/MinD-3D): python g15_feat.py --repo $W/MinD-3D --data_root $DR --ckpt <P-10> --sub sub-0001 --out <npz>
import os, sys, argparse, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'sub', 'out'): p.add_argument('--' + k, required=True)
a = p.parse_args(); ck = torch.load(a.ckpt, map_location='cpu'); FR = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval(); si = ck['subs'].index(a.sub); R = {}
for sp in ('train', 'test'):
    ids = [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{sp}_list.txt')) if l.strip()]; out = []
    for i in range(0, len(ids), 16):
        ks = ids[i:i + 16]; x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, a.sub, 'npy_data', k + '.npy')).astype(np.float32)[FR] for k in ks])).cuda()
        sj = torch.full((len(ks),), si, dtype=torch.long, device='cuda')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            t = model.encode_frames(x, sj).float()
            if model.feat_norm: t = (t - model.feat_mu[sj][:, None]) / model.feat_sd[sj][:, None]
        out.append(t.mean(1).half().cpu())
    R[f'x_{sp}'] = torch.cat(out).numpy(); R[f'name_{sp}'] = np.array(ids); print(sp, R[f'x_{sp}'].shape, flush=True)
np.savez(a.out, **R); print('G15_FEAT_DONE', flush=True)
