# G-16 진단 1 ⓑ용 특징: 체크포인트(P-10 또는 G-16)의 Mixed Features(학습되는 공유 인코더 출력) 프레임 · 토큰 평균 → trunk 자리에, sem_vec · var_vec, ctx(피질 원 신호)는 G-13 파일 그대로
#  → <out>/feat/sub-000<s>.npz (g16_readout.py 형식: name_tr/te · trunk/sem/var/ctx _tr/_te)
# 사용 (MinD-3D++ venv, 실행 위치 $W/MinD-3D): python g16_feat.py --repo $W/MinD-3D --data_root $DR --ckpt <pt> --subs sub-0001,sub-0006 --g13 <prism_g13/feat> --out <dir>
import os, sys, argparse, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'subs', 'g13', 'out'): p.add_argument('--' + k, required=True)
a = p.parse_args(); os.makedirs(f'{a.out}/feat', exist_ok=True)
ck = torch.load(a.ckpt, map_location='cpu'); SUBS = ck['subs']; FR = list(range(2, 8)); model = build_from_ckpt(ck, a.repo).cuda().eval()
H = {}; model.shared.register_forward_hook(lambda m, i, o: H.__setitem__('mix', o.float().mean((1, 2)).cpu()))
L = {s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()] for s in ('train', 'test')}
for sub in a.subs.split(','):
    si = SUBS.index(sub); g = np.load(f'{a.g13}/{sub}.npz'); R = {'ctx_tr': g['ctx_tr'], 'ctx_te': g['ctx_te']}
    for sp, tag in (('train', 'tr'), ('test', 'te')):
        o = {'trunk': [], 'sem': [], 'var': []}; ids = L[sp]
        for i in range(0, len(ids), 16):
            ks = ids[i:i + 16]; x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FR] for k in ks])).cuda()
            sj = torch.full((len(ks),), si, dtype=torch.long, device='cuda'); fi = torch.tensor(FR).expand(len(ks), -1).cuda()
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): out = model(x, fi, sj, perceptive_override=None, sil=None)
            o['trunk'].append(out['g16v_f'].float().cpu() if 'g16v_f' in out else H['mix']); o['sem'].append(out['sem_vec'].float().cpu()); o['var'].append(out['var_vec'].float().cpu())
        for k, v in o.items(): R[f'{k}_{tag}'] = torch.cat(v).numpy().astype(np.float32)
        R[f'name_{tag}'] = np.array(ids)
    np.savez(f'{a.out}/feat/{sub}.npz', **R); print(sub, R['trunk_tr'].shape, flush=True)
print('G16_FEAT_DONE', flush=True)
