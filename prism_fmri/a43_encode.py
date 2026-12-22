# -*- coding: utf-8 -*-
# A43 (12-22 총괄 인계, 사용자 확인 19:18): 고친 정답 렌더 폴더 → 외형 잠재. a03_encode.py와 같은 계산(DINOv2 → 칸 평균 → SLat 인코더), 다른 것 셋:
#  ① 칸(좌표) = 옛 잠재 <lat>/<uid>.npz의 coords 그대로 ② 렌더를 폴더에서 읽음(다 된 것만, --watch면 목록이 끝날 때까지 기다림) ③ 그림은 스레드로 미리 읽음
# 사용 (meshgen venv): python a43_encode.py --renders <폴더> --lat <lat150> --uids <목록> --out <새 폴더> [--watch 1]
import os, sys, io, json, time, tarfile, argparse
import numpy as np
p = argparse.ArgumentParser()
for k in ('renders', 'lat', 'uids', 'out', 'trellis_repo'): p.add_argument('--' + k, required=True)
p.add_argument('--watch', type=int, default=0); p.add_argument('--bs', type=int, default=8)
a = p.parse_args(); assert os.path.realpath(a.out) != os.path.realpath(a.lat), '옛 잠재 폴더에는 안 씀'
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
sys.path.insert(0, a.trellis_repo)
import torch, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
torch.set_grad_enabled(False)
import xformers.ops as xops   # 5090(sm_120)은 xformers flash가 안 돎 → cutlass (a14_s1_train.py와 같음). DINOv2 불러오기 전에
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
import utils3d
from PIL import Image
from torchvision import transforms
import trellis.models as models
import trellis.modules.sparse as sp
_hub_load = torch.hub.load
def _hub_local(repo, model, *ar, **kw):   # trellis_tools.py와 같음: 캐시가 있으면 네트워크 안 씀
    d = os.path.join(torch.hub.get_dir(), repo.replace('/', '_') + '_main')
    if os.path.isdir(d): return _hub_load(d, model, *ar, source='local')
    return _hub_load(repo, model, *ar, **kw)
os.makedirs(a.out, exist_ok=True)
norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]); NP = 518 // 14
dino = _hub_local('facebookresearch/dinov2', 'dinov2_vitl14_reg').eval().cuda()
enc = models.from_pretrained('microsoft/TRELLIS-image-large/ckpts/slat_enc_swin8_B_64l8_fp16').eval().cuda()
POOL = ThreadPoolExecutor(6); NV = 150
def load(path):
    im = np.array(Image.open(path).resize((518, 518), Image.Resampling.LANCZOS)).astype(np.float32) / 255
    return norm(torch.from_numpy(im[:, :, :3] * im[:, :, 3:]).permute(2, 0, 1))
def process(uid):
    o = f'{a.out}/{uid}.npz'
    if os.path.exists(o): return
    t0 = time.time(); d = f'{a.renders}/{uid}'; fr = json.load(open(f'{d}/transforms.json'))['frames']; assert len(fr) == NV
    vox = np.load(f'{a.lat}/{uid}.npz')['coords'].astype(np.int64); pos = (vox + 0.5) / 64 - 0.5; IM = list(POOL.map(lambda f: load(f"{d}/{os.path.basename(f['file_path'])}"), fr))
    P = torch.from_numpy(pos).float().cuda(); idx = torch.from_numpy(vox).cuda()
    acc = torch.zeros(len(P), 1024, device='cuda')
    for i in range(0, len(fr), a.bs):
        ims, ex, ins = [], [], []
        for f, im in zip(fr[i:i + a.bs], IM[i:i + a.bs]):
            ims.append(im)
            c2w = torch.tensor(f['transform_matrix']); c2w[:3, 1:3] *= -1; ex.append(torch.inverse(c2w))
            fv = f['camera_angle_x']; ins.append(utils3d.torch.intrinsics_from_fov_xy(torch.tensor(fv), torch.tensor(fv)))
        ims, ex, ins = torch.stack(ims).cuda(), torch.stack(ex).cuda(), torch.stack(ins).cuda(); bs = len(ims)
        ft = dino(ims, is_training=True); uv = utils3d.torch.project_cv(P, ex, ins)[0] * 2 - 1
        pt = ft['x_prenorm'][:, dino.num_register_tokens + 1:].permute(0, 2, 1).reshape(bs, 1024, NP, NP)
        acc += F.grid_sample(pt, uv.unsqueeze(1), mode='bilinear', align_corners=False).squeeze(2).permute(0, 2, 1).sum(0)
    feat = (acc / len(fr)).half().float()
    st = sp.SparseTensor(feats=feat, coords=torch.cat([torch.zeros(len(idx), 1, dtype=torch.int32, device='cuda'), idx.int()], 1))
    z = enc(st, sample_posterior=False); assert torch.isfinite(z.feats).all()
    np.savez_compressed(o, feats=z.feats.cpu().numpy().astype(np.float32), coords=z.coords[:, 1:].cpu().numpy().astype(np.uint8))
    print(f'E|{uid}|칸 {len(vox)}|{time.time() - t0:.1f}s|{time.strftime("%H:%M:%S")}', flush=True)
def ready(u): d = f'{a.renders}/{u}'; return os.path.exists(f'{d}/OK') and os.path.exists(f'{d}/transforms.json') and len([f for f in os.listdir(d) if f.endswith('.png')]) == NV and time.time() - os.path.getmtime(f'{d}/transforms.json') > 5
U = [l.strip() for l in open(a.uids) if l.strip()]
while True:
    L = [u for u in U if not os.path.exists(f'{a.out}/{u}.npz')]; R = [u for u in L if ready(u)]
    for u in R: process(u)
    if not L or (not R and not a.watch): break
    if not R: time.sleep(20)
print(f'ENC_DONE {len(U) - len(L)} / {len(U)} {time.strftime("%H:%M:%S")}', flush=True)
