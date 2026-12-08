# G-16d · e: 고정 ViT 특징 enc_vec(피험자 ViT → feat_norm → 프레임 2 ~ 7 · 토큰 평균, prism forward와 같은 식)를 체크포인트 피험자 × core train 물체로 미리 뽑음 → npz (subs · name · v [K, N, 1024] fp16)
# 사용 (MinD-3D++ venv, 실행 위치 $W/MinD-3D): python g16v_vfeat.py --repo $W/MinD-3D --data_root $DR --ckpt <P-10> --out <npz>
import os, sys, argparse, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'out'): p.add_argument('--' + k, required=True)
a = p.parse_args(); ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FR = list(range(2, 8)); model = build_from_ckpt(ck, a.repo).cuda().eval()
ids = [l.strip() for l in open(os.path.join(a.data_root, 'annotations', 'core_train_list.txt')) if l.strip()]; V = np.zeros((len(SUBS), len(ids), 1024), np.float16)
for si, sub in enumerate(SUBS):
    for i in range(0, len(ids), 16):
        ks = ids[i:i + 16]; x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FR] for k in ks])).cuda(); sj = torch.full((len(ks),), si, dtype=torch.long, device='cuda')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            t = model.encode_frames(x, sj).float()
            if model.feat_norm: t = (t - model.feat_mu[sj][:, None]) / model.feat_sd[sj][:, None]
        V[si, i:i + len(ks)] = t.mean((1, 2)).half().cpu().numpy()
    print(sub, flush=True)
np.savez(a.out, subs=np.array(SUBS), name=np.array(ids), v=V); print('G16V_VFEAT_DONE', V.shape, flush=True)
