# -*- coding: utf-8 -*-
# A01 (12-14 총괄 인계, 사용자 확인 16:05): Base 인코더(P-10) 특징 추출 — 학습 없음, 7명 train 1,300 + test 104
#  ⓐ mixed 1024 = SV Encoder 출력(prism.py:524 `mixed = self.drop(self.shared(x))`, dropout 0) — 384 · 384 · 256으로 나뉘기 바로 전(prism.py:531)
#  ⓒ Semantic 384 = mixed[..., :384] · ⓑ Appearance 384 = mixed[..., 384:768] · ⓓ Perceptive 256 = mixed[..., 768:] (splits = (384, 384, 256), 순서 s · v · p)
#  ⓔ Appearance 머리 출력 out['app'] [2] (P-10 app_in 'v': ⓑ의 프레임 평균 → AppHead)
#  토큰 축 풀링 = 프레임 6개 · 토큰 257개(CLS 포함) 평균 (인계 기본). 입력 = Base와 같은 프레임 2 ~ 7, bf16 autocast (a22_read.py와 같은 추론)
# 사용 (실행 위치 $W/run): python a01_feat.py <repo> <data_root> <ckpt> <out 폴더>
import os, sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
REPO, DR, CK, O = sys.argv[1:5]; os.makedirs(O, exist_ok=True); FRAMES = list(range(2, 8))
lst = lambda s: [l.strip() for l in open(os.path.join(DR, 'annotations', f'core_{s}_list.txt')) if l.strip()]
ck = torch.load(CK, map_location='cpu', weights_only=False); SUBS = ck['subs']
model = build_from_ckpt(ck, REPO).cuda().eval(); assert model.splits == (384, 384, 256) or tuple(model.splits) == (384, 384, 256)
CAP = {}; model.shared.register_forward_hook(lambda m, i, o: CAP.__setitem__('mixed', o.detach().float()))
for sub in SUBS:
    if os.path.exists(f'{O}/feat_{sub}.npz'): continue
    si = SUBS.index(sub); keys = [k for k in lst('train') + lst('test') if os.path.exists(os.path.join(DR, sub, 'npy_data', k + '.npy'))]
    F = {'a1024': [], 'app_out': []}
    with torch.no_grad():
        for i in range(0, len(keys), 8):
            x = torch.from_numpy(np.stack([np.load(os.path.join(DR, sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in keys[i:i + 8]])).cuda()
            sv = torch.full((len(x),), si, dtype=torch.long, device='cuda')
            with torch.autocast('cuda', dtype=torch.bfloat16): out = model(x, torch.tensor(FRAMES).expand(len(x), -1).cuda(), sv)
            F['a1024'].append(CAP['mixed'].mean((1, 2)).cpu().numpy()); F['app_out'].append(out['app'].float().cpu().numpy())
    a = np.concatenate(F['a1024']); ntr = sum(1 for k in keys if k in set(lst('train')))
    np.savez(f'{O}/feat_{sub}.npz', keys=np.array(keys), n_train=ntr, a1024=a.astype(np.float32), s384=a[:, :384], v384=a[:, 384:768], p256=a[:, 768:], app_out=np.concatenate(F['app_out']))
    print('A01_FEAT', sub, len(keys), ntr, a.shape, flush=True)
print('A01_FEAT_DONE', flush=True)
