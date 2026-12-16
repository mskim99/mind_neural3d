# -*- coding: utf-8 -*-
# A03 ⓪ 검증 (총괄 12-14 17:06): 검증용 20개 — 150뷰 잠재(A) vs 같은 렌더에서 고른 40뷰 잠재(B)
#  ① 칸별 코사인: 같은 칸(좌표 같음)의 8차원 잠재 cos(A, B) → 물체별 평균 · 전체 평균
#  ② 디코딩 렌더 PixCorr: A · B를 slat_dec_gs(TRELLIS-image-large)로 Gaussian 디코딩 → 원래 렌더 카메라 8개(150뷰 중 고르게)에서 렌더(512², 검은 배경)
#     → PixCorr(B, A) · PixCorr(A, 원래 렌더) · PixCorr(B, 원래 렌더). 원래 렌더 = RGB × 알파(검은 배경, 인코더 입력과 같음)
#  표준 입력 = tar(<uid>/transforms.json + 고른 8장), 서버 디스크에 안 씀. 결과 → <out>.json, 디코딩 그림 몇 장 → <out>_png/
# 사용: tar cf - ... | python a03_check.py --a <150 잠재> --b <40 잠재> --out <파일 앞 이름>
import os, sys, io, json, tarfile, argparse
import numpy as np
p = argparse.ArgumentParser(); p.add_argument('--a', required=True); p.add_argument('--b', required=True); p.add_argument('--out', required=True)
p.add_argument('--trellis_repo', default='/home/jhj/neuro3d_work/jhj/meshgen_tools/repo/third_party/TRELLIS'); a = p.parse_args()
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
sys.path.insert(0, a.trellis_repo)
import torch; torch.set_grad_enabled(False)
import utils3d
from PIL import Image
import trellis.models as models
import trellis.modules.sparse as sp
from trellis.utils import render_utils
dec = models.from_pretrained('microsoft/TRELLIS-image-large/ckpts/slat_dec_gs_swin8_B_64l8gs32_fp16').eval().cuda()
os.makedirs(a.out + '_png', exist_ok=True)
def gs(f):
    d = np.load(f); st = sp.SparseTensor(feats=torch.from_numpy(d['feats']).float().cuda(), coords=torch.cat([torch.zeros(len(d['coords']), 1, dtype=torch.int32), torch.from_numpy(d['coords'].astype(np.int32))], 1).cuda())
    return dec(st)[0], d
pc = lambda x, y: float(np.corrcoef(x.reshape(-1).astype(np.float64), y.reshape(-1).astype(np.float64))[0, 1])
R = {}
def run(uid, files):
    meta = json.loads(files['transforms.json']); fr = [f for f in meta['frames'] if os.path.basename(f['file_path']) in files]
    ga, da = gs(f'{a.a}/{uid}.npz'); gb, db = gs(f'{a.b}/{uid}.npz')
    assert (da['coords'] == db['coords']).all()
    fa, fb = da['feats'], db['feats']; cos = (fa * fb).sum(1) / (np.linalg.norm(fa, axis=1) * np.linalg.norm(fb, axis=1) + 1e-8)
    ex, ins, gt = [], [], []
    for f in fr:
        c2w = torch.tensor(f['transform_matrix']); c2w[:3, 1:3] *= -1; ex.append(torch.inverse(c2w).cuda())
        fv = f['camera_angle_x']; ins.append(utils3d.torch.intrinsics_from_fov_xy(torch.tensor(fv), torch.tensor(fv)).cuda())
        im = np.asarray(Image.open(io.BytesIO(files[os.path.basename(f['file_path'])])).convert('RGBA')).astype(np.float32) / 255; gt.append(im[..., :3] * im[..., 3:])
    opt = {'resolution': 512, 'bg_color': (0, 0, 0)}
    ra = render_utils.render_frames(ga, ex, ins, opt, verbose=False)['color']; rb = render_utils.render_frames(gb, ex, ins, opt, verbose=False)['color']
    ra = [x.astype(np.float32) / 255 for x in ra]; rb = [x.astype(np.float32) / 255 for x in rb]
    R[uid] = {'n_vox': int(len(fa)), 'cos_mean': float(cos.mean()), 'cos_p05': float(np.percentile(cos, 5)),
              'pix_ba': float(np.mean([pc(x, y) for x, y in zip(rb, ra)])), 'pix_a_gt': float(np.mean([pc(x, y) for x, y in zip(ra, gt)])), 'pix_b_gt': float(np.mean([pc(x, y) for x, y in zip(rb, gt)]))}
    if len(R) <= 6: Image.fromarray((np.concatenate([np.concatenate([g, x, y], 0) for g, x, y in zip(gt[:4], ra[:4], rb[:4])], 1) * 255).clip(0, 255).astype(np.uint8)).save(f'{a.out}_png/{uid}.png')
    print('C|' + uid + '|' + ' '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in R[uid].items()), flush=True)
cur, files = None, {}
with tarfile.open(fileobj=sys.stdin.buffer, mode='r|') as T:
    for m in T:
        if not m.isfile(): continue
        parts = m.name.strip('./').split('/'); uid, fn = parts[-2], parts[-1]
        if uid != cur:
            if cur is not None: run(cur, files)
            cur, files = uid, {}
        files[fn] = T.extractfile(m).read()
    if cur is not None: run(cur, files)
S = {k: float(np.mean([r[k] for r in R.values()])) for k in ('cos_mean', 'cos_p05', 'pix_ba', 'pix_a_gt', 'pix_b_gt')}; S['n'] = len(R); S['cos_min_obj'] = float(min(r['cos_mean'] for r in R.values()))
json.dump({'summary': S, 'per': R}, open(a.out + '.json', 'w'), indent=1); print('CHECK_DONE', json.dumps(S), flush=True)
