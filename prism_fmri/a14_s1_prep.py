# -*- coding: utf-8 -*-
# A14 S1 준비 (총괄 인계 12-16): 렌더 손실의 고정 마스크 — train 1,112 + val 123 물체의 GT SLat을 GS 디코더로 풀어 자극 카메라 6뷰(P1 방향: 방위 90 − 60k)로 흰 배경 렌더
#  → numpy 규칙 마스크(min RGB < 235 → 7 × 7 erode, a14_tex.mask_np) → <out>/<uid>.npy = packbits [6, 512, 512] (마스크 없는 뷰는 0)
# 사용 (meshgen venv): python a14_s1_prep.py --trellis_repo … --lat <lat150> --lists <train_uids.txt>,<val_uids.txt> --p1 <prism_a14/p1> --out <폴더>
import os, sys, glob, json, argparse, numpy as np, torch
p = argparse.ArgumentParser(); p.add_argument('--trellis_repo', required=True); p.add_argument('--lat', required=True); p.add_argument('--lists', required=True); p.add_argument('--p1', required=True); p.add_argument('--out', required=True)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
sys.path.insert(0, a.trellis_repo); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
import trellis.modules.sparse as sp
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import render_utils
from a14_tex import mask_np, R
dev = 'cuda'
HUB = os.path.join(os.environ.get('HF_HOME', ''), 'hub'); TROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-text-base/snapshots/*/pipeline.json'))[-1])
pipe = TrellisTextTo3DPipeline.from_pretrained(TROOT); pipe.cuda(); dec = pipe.models['slat_decoder_gs'].eval()
B1 = json.load(open(f'{a.p1}/p1_b.json')); YAWS = [B1['align']['best_offset'] + B1['align']['best_sign'] * 60 * k for k in range(6)]
ex, inn = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([float(np.deg2rad(y)) for y in YAWS], [float(np.deg2rad(30))] * 6, 1.5, 56)
U = [l.strip() for f in a.lists.split(',') for l in open(f) if l.strip() and os.path.exists(f'{a.lat}/{l.strip()}.npz')]; n = 0; nm = []
for i, u in enumerate(U):
    if os.path.exists(f'{a.out}/{u}.npy'): continue
    z = np.load(f'{a.lat}/{u}.npz'); co = torch.cat([torch.zeros(len(z['coords']), 1, dtype=torch.int32), torch.from_numpy(z['coords'].astype(np.int32))], 1).to(dev)
    with torch.no_grad():
        gs = dec(sp.SparseTensor(feats=torch.from_numpy(z['feats']).float().to(dev), coords=co))[0]; rnd = render_utils.get_renderer(gs, resolution=R, bg_color=(1, 1, 1))
        M = np.zeros((6, R, R), bool)
        for k in range(6):
            img = (rnd.render(gs, ex[k], inn[k])['color'].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8); mi = mask_np(img)
            if mi is not None: M[k] = mi
    np.save(f'{a.out}/{u}.npy', np.packbits(M)); n += 1; nm.append(int(M.any((1, 2)).sum()))
    if i % 100 == 0: print(f'[mask] {i + 1}/{len(U)} {u[:8]} 뷰 {nm[-1]}', flush=True)
print('A14_S1_PREP_DONE', n, '| 뷰 6개 다 있는 물체', sum(x == 6 for x in nm), flush=True)
