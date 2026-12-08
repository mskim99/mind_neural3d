# G-13 (12-08 총괄 인계, 사용자 확인 11:23): 인코더 특징 뽑기 (MinD-3D++ venv, GPU 하나, 학습 없음)
#  피험자마다 train 1,300 · test 104 물체의
#   trunk : 인코더 몸통(피험자 ViT, 세 갈래로 나뉘기 전) 출력 [T, 257, 1024]을 프레임 · 토큰 평균 → 1024
#   sem   : sem_vec (768) / var : var_vec (Appearance 입력 384)  — 체크포인트 forward 그대로
#   ctx   : 피질 원 신호 (V-9 cortex와 같은 식: 프레임 2 ~ 7 입력 정규화 → 프레임 평균 → MMP 영역 > 0 화소)
#  → <out>/<sub>.npz (name_tr, name_te, trunk_tr/te, sem_tr/te, var_tr/te, ctx_tr/te fp16)
# 사용 (실행 위치 $W/MinD-3D): python g13_feat.py --repo $W/MinD-3D --data_root $DR --ckpt <model_final.pt> --subs sub-0001,sub-0006 --out <폴더>
import os, sys, json, argparse, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'subs', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--bs', type=int, default=16)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FR = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval()
A = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')
lab = torch.as_tensor(np.load(f'{A}/mmp_256_regions.npy')).long().flatten().cuda(); MC = lab > 0
def norm_in(x):
    m = (x != 0).to(x.dtype); n = m.sum((2, 3), keepdim=True).clamp_min(1); mu = (x * m).sum((2, 3), keepdim=True) / n
    sd = (((x - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6; return (x - mu) / sd * m
L = {s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()] for s in ('train', 'test')}
for sub in a.subs.split(','):
    si = SUBS.index(sub); R = {}
    for sp, tag in (('train', 'tr'), ('test', 'te')):
        o = {k: [] for k in ('trunk', 'sem', 'var', 'ctx')}; ids = L[sp]
        for i in range(0, len(ids), a.bs):
            ks = ids[i:i + a.bs]
            x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FR] for k in ks])).cuda()
            sj = torch.full((len(ks),), si, dtype=torch.long, device='cuda'); fi = torch.tensor(FR).expand(len(ks), -1).cuda()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                o['trunk'].append(model.encode_frames(x, sj).float().mean((1, 2)).cpu())
                out = model(x, fi, sj, perceptive_override=None, sil=None)
            o['sem'].append(out['sem_vec'].float().cpu()); o['var'].append(out['var_vec'].float().cpu())
            with torch.no_grad(): o['ctx'].append(norm_in(x).mean(1).flatten(1)[:, MC].half().cpu())
        for k, v in o.items(): R[f'{k}_{tag}'] = torch.cat(v).numpy().astype(np.float16 if k == 'ctx' else np.float32)
        R[f'name_{tag}'] = np.array(ids)
        print(f'{sub} {sp}: {len(ids)} · ' + ' · '.join(f'{k} {R[k + "_" + tag].shape[1]}' for k in o), flush=True)
    np.savez(f'{a.out}/{sub}.npz', **R)
print('FEAT_DONE', flush=True)
