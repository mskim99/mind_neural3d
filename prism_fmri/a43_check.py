# -*- coding: utf-8 -*-
# A43 학습 전 확인: val 물체의 옛 · 새 외형 잠재를 GS 디코더로 풀어 자극 카메라 6뷰(a14_s1_prep.py와 같은 식) 흰 배경 png로 저장
# 사용 (meshgen venv): python a43_check.py --trellis_repo … --lats old=<lat150>,new=<lat_new> --uids <목록> --p1 <p1> --out <폴더>  → <out>/<이름>/<uid>_<k>.png
import os, sys, glob, json, argparse, numpy as np, torch
p = argparse.ArgumentParser()
for k in ('trellis_repo', 'lats', 'uids', 'p1', 'out'): p.add_argument('--' + k, required=True)
a = p.parse_args(); sys.path.insert(0, a.trellis_repo); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
from PIL import Image
import trellis.modules.sparse as sp
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import render_utils
from a14_tex import R
HUB = os.path.join(os.environ.get('HF_HOME', ''), 'hub'); TROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-text-base/snapshots/*/pipeline.json'))[-1])
dec = TrellisTextTo3DPipeline.from_pretrained(TROOT).models['slat_decoder_gs'].cuda().eval()
B1 = json.load(open(f'{a.p1}/p1_b.json')); YAWS = [B1['align']['best_offset'] + B1['align']['best_sign'] * 60 * k for k in range(6)]
ex, inn = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([float(np.deg2rad(y)) for y in YAWS], [float(np.deg2rad(30))] * 6, 1.5, 56)
U = [l.strip() for l in open(a.uids) if l.strip()]; n = 0
for nm, d in (x.split('=') for x in a.lats.split(',')):
    os.makedirs(f'{a.out}/{nm}', exist_ok=True)
    for u in U:
        if os.path.exists(f'{a.out}/{nm}/{u}_5.png'): continue
        z = np.load(f'{d}/{u}.npz'); co = torch.cat([torch.zeros(len(z['coords']), 1, dtype=torch.int32), torch.from_numpy(z['coords'].astype(np.int32))], 1).cuda()
        with torch.no_grad():
            gs = dec(sp.SparseTensor(feats=torch.from_numpy(z['feats']).float().cuda(), coords=co))[0]; rnd = render_utils.get_renderer(gs, resolution=R, bg_color=(1, 1, 1))
            for k in range(6): Image.fromarray((rnd.render(gs, ex[k], inn[k])['color'].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)).save(f'{a.out}/{nm}/{u}_{k}.png')
        n += 1
print('CHECK_DONE', n, flush=True)
