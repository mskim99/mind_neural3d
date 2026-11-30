# -*- coding: utf-8 -*-
# B-0 (11-30): 학습 물체 GT 메시 → TRELLIS 외형 잠재(SLat) 정답. TRELLIS dataset_toolkits와 같은 순서:
#   150뷰 Cycles 렌더(재질 · 질감 켬, 512, 반지름 2, fov 40, Hammersley) → mesh.ply 64³ voxel → DINOv2 ViT-L/14 reg 특징을 voxel에 투영 · 평균
#   → SLat 인코더(slat_enc_swin8_B_64l8_fp16, sample_posterior=False) → out/latents/<uid>.npz {feats [N,8], coords [N,3]}
# 물체마다 단계별 시간을 out/time.csv에 적는다. 이미 있는 잠재는 건너뜀.
# 실행: meshgen venv (mg_guard.sh) 안에서, cwd = /home/oem/jhj/meshgen_tools
import os, sys, json, time, argparse, subprocess, zlib
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('--uids', required=True)                  # 줄마다 cat/uid
p.add_argument('--out', required=True)
p.add_argument('--shapenet', default='/home/oem/jhj/MinD-3D++/data/shapenet_b')
p.add_argument('--blender', default='/home/oem/jhj/MinD-3D++/tools/blender-4.2.3-linux-x64/blender')
p.add_argument('--trellis_repo', default='/home/oem/jhj/meshgen_tools/repo/third_party/TRELLIS')
p.add_argument('--views', type=int, default=150)
p.add_argument('--res', type=int, default=512)
a = p.parse_args()
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
sys.path.insert(0, a.trellis_repo); sys.path.insert(0, os.path.join(a.trellis_repo, 'dataset_toolkits'))
import torch, torch.nn.functional as F
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):   # trellis_tools.py와 같음 (5090 sm_120: xformers flash 경로가 invalid argument)
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
torch.set_grad_enabled(False)
import open3d as o3d, utils3d
from PIL import Image
from torchvision import transforms
from utils import sphere_hammersley_sequence
import trellis.models as models
import trellis.modules.sparse as sp
_hub_load = torch.hub.load
def _hub_local(repo, model, *ar, **kw):   # trellis_tools.py와 같음: 캐시가 있으면 네트워크 안 씀
    d = os.path.join(torch.hub.get_dir(), repo.replace('/', '_') + '_main')
    if os.path.isdir(d): return _hub_load(d, model, *ar, source='local')
    return _hub_load(repo, model, *ar, **kw)
BS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blender_render_b0.py')
os.makedirs(f'{a.out}/renders', exist_ok=True); os.makedirs(f'{a.out}/latents', exist_ok=True)
U = [l.strip() for l in open(a.uids) if l.strip()]
dino = None; enc = None; norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]); NP = 518 // 14
tf = open(f'{a.out}/time.csv', 'a')
for k, key in enumerate(U):
    uid = key.split('/')[-1]; lat = f'{a.out}/latents/{uid}.npz'
    if os.path.exists(lat): continue
    rd = f'{a.out}/renders/{uid}'; T = [time.time()]
    # 1. 렌더 (TRELLIS render.py _render와 같은 카메라)
    if not os.path.exists(f'{rd}/transforms.json'):
        rng = np.random.default_rng(zlib.crc32(uid.encode())); off = (rng.random(), rng.random())
        vs = [dict(zip(('yaw', 'pitch'), sphere_hammersley_sequence(i, a.views, off)), radius=2, fov=40 / 180 * np.pi) for i in range(a.views)]
        obj = f'{a.shapenet}/{key}/models/model_normalized.obj'
        r = subprocess.run([a.blender, '-b', '-P', BS, '--', '--views', json.dumps(vs), '--object', obj, '--resolution', str(a.res),
                            '--output_folder', rd, '--engine', 'CYCLES', '--save_mesh'], capture_output=True, text=True)
        if not os.path.exists(f'{rd}/transforms.json'):
            print('RENDER_FAIL', key, r.stdout[-1500:], r.stderr[-1500:], flush=True); continue
    T.append(time.time())
    # 2. voxel (voxelize.py _voxelize와 같음)
    m = o3d.io.read_triangle_mesh(f'{rd}/mesh.ply'); v = np.clip(np.asarray(m.vertices), -0.5 + 1e-6, 0.5 - 1e-6); m.vertices = o3d.utility.Vector3dVector(v)
    vg = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(m, voxel_size=1 / 64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
    vox = np.array([x.grid_index for x in vg.get_voxels()]); pos = (vox + 0.5) / 64 - 0.5
    T.append(time.time())
    # 3. DINOv2 특징 → voxel 평균 (extract_feature.py와 같음)
    if dino is None: dino = _hub_local('facebookresearch/dinov2', 'dinov2_vitl14_reg').eval().cuda()
    meta = json.load(open(f'{rd}/transforms.json')); P = torch.from_numpy(pos).float().cuda(); idx = ((P + 0.5) * 64).long()
    acc = torch.zeros(len(P), 1024, device='cuda'); fr = meta['frames']
    for i in range(0, len(fr), 16):
        ims, ex, ins = [], [], []
        for f in fr[i:i + 16]:
            im = np.array(Image.open(f'{rd}/{f["file_path"]}').resize((518, 518), Image.Resampling.LANCZOS)).astype(np.float32) / 255
            im = im[:, :, :3] * im[:, :, 3:]; ims.append(norm(torch.from_numpy(im).permute(2, 0, 1)))
            c2w = torch.tensor(f['transform_matrix']); c2w[:3, 1:3] *= -1; ex.append(torch.inverse(c2w))
            fv = f['camera_angle_x']; ins.append(utils3d.torch.intrinsics_from_fov_xy(torch.tensor(fv), torch.tensor(fv)))
        ims, ex, ins = torch.stack(ims).cuda(), torch.stack(ex).cuda(), torch.stack(ins).cuda(); bs = len(ims)
        ft = dino(ims, is_training=True); uv = utils3d.torch.project_cv(P, ex, ins)[0] * 2 - 1
        pt = ft['x_prenorm'][:, dino.num_register_tokens + 1:].permute(0, 2, 1).reshape(bs, 1024, NP, NP)
        acc += F.grid_sample(pt, uv.unsqueeze(1), mode='bilinear', align_corners=False).squeeze(2).permute(0, 2, 1).sum(0)
    feat = (acc / len(fr)).half().float()   # 원본은 float16로 저장 후 읽음
    T.append(time.time())
    # 4. SLat 인코더 (encode_latent.py와 같음)
    if enc is None: enc = models.from_pretrained('microsoft/TRELLIS-image-large/ckpts/slat_enc_swin8_B_64l8_fp16').eval().cuda()
    st = sp.SparseTensor(feats=feat, coords=torch.cat([torch.zeros(len(idx), 1, dtype=torch.int32, device='cuda'), idx.int()], 1))
    z = enc(st, sample_posterior=False); assert torch.isfinite(z.feats).all()
    np.savez_compressed(lat, feats=z.feats.cpu().numpy().astype(np.float32), coords=z.coords[:, 1:].cpu().numpy().astype(np.uint8))
    T.append(time.time()); d = np.diff(T)
    tf.write(f'{key},{len(vox)},{d[0]:.1f},{d[1]:.1f},{d[2]:.1f},{d[3]:.1f},{T[-1] - T[0]:.1f}\n'); tf.flush()
    print(f'T|{k + 1}/{len(U)}|{key}|vox {len(vox)}|render {d[0]:.0f}s voxel {d[1]:.1f}s dino {d[2]:.1f}s enc {d[3]:.1f}s|total {T[-1] - T[0]:.0f}s|{time.strftime("%H:%M:%S")}', flush=True)
print('ENC_DONE', time.strftime('%H:%M:%S'), flush=True)
