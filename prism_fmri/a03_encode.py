# -*- coding: utf-8 -*-
# A03 (12-14 총괄 인계, 사용자 확인 16:43) ⓪ 정답 만들기 — 4090 GPU 몫: 로컬 렌더(tar 흐름, 표준 입력) → DINOv2 특징을 칸에 모아 평균 → SLat 인코더 → 외형 잠재
#  렌더를 서버 디스크에 쓰지 않는다(디스크 95 %, 서버 삭제는 사용자만): tar를 흘려받아 물체 하나씩 메모리에서 처리, 잠재만 저장
#  순서는 TRELLIS dataset_toolkits(extract_feature.py · encode_latent.py)와 같다 — 코드는 B-0 b0_encode.py 3 · 4단계 그대로:
#   그림 518² LANCZOS · RGB × 알파 · ImageNet 정규화 → dinov2_vitl14_reg x_prenorm 패치 토큰 → 칸 중심을 각 뷰에 투영해 bilinear → 뷰 평균(float16로 한 번 내림)
#   → slat_enc_swin8_B_64l8_fp16(sample_posterior=False)
#  칸(좌표): --coords off = 공식 방식 점유 prism_g31/voxels_official(형상 LoRA 정답과 같은 칸, TRELLIS 축 = flip(transpose(0,2,1),1)) (기본)
#            --coords mesh = 렌더가 저장한 mesh.ply를 공식 voxelize.py처럼 Open3D로 (TRELLIS 원래 방식). 두 칸의 IoU는 늘 로그에 적음
#  --sel all = 150뷰 전부, 40 = hammersley 순서에서 고르게 40개(np.round(np.linspace(0, 149, 40)))
# 사용: tar cf - -C <renders> <uid>... | python a03_encode.py --out <폴더> [--sel all|40] [--coords off|mesh]
import os, sys, io, json, time, tarfile, argparse
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('--out', required=True); p.add_argument('--sel', default='all'); p.add_argument('--coords', default='off', choices=['off', 'mesh'])
p.add_argument('--vox', default='/home/jhj/neuro3d_work/jhj/MinD-3D++/prism_g31/voxels_official')
p.add_argument('--trellis_repo', default='/home/jhj/neuro3d_work/jhj/meshgen_tools/repo/third_party/TRELLIS'); p.add_argument('--bs', type=int, default=8)
a = p.parse_args()
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
sys.path.insert(0, a.trellis_repo)
import torch, torch.nn.functional as F
torch.set_grad_enabled(False)
import open3d as o3d, utils3d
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
ld = lambda f: np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
tr = lambda g: np.flip(g.transpose(0, 2, 1), axis=1)
def mesh_vox(ply_bytes):   # voxelize.py _voxelize와 같음
    import trimesh   # 서버 디스크에 안 쓰려고 메모리에서 읽음 (꼭짓점 · 면 그대로, process=False) → 같은 Open3D 메시
    t = trimesh.load(io.BytesIO(ply_bytes), file_type='ply', process=False)
    v = np.clip(np.asarray(t.vertices, np.float64), -0.5 + 1e-6, 0.5 - 1e-6)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(np.asarray(t.faces, np.int32)))
    vg = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(m, voxel_size=1 / 64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
    g = np.zeros((64, 64, 64), bool); idx = np.array([x.grid_index for x in vg.get_voxels()]); g[idx[:, 0], idx[:, 1], idx[:, 2]] = True; return g
def process(uid, files):
    o = f'{a.out}/{uid}.npz'
    if os.path.exists(o): return
    t0 = time.time(); meta = json.loads(files['transforms.json']); fr = meta['frames']
    if a.sel != 'all': k = int(a.sel); fr = [fr[i] for i in np.round(np.linspace(0, len(fr) - 1, k)).astype(int)]
    gm = mesh_vox(files['mesh.ply']); go = tr(ld(f'{a.vox}/{uid}.npy'))
    iou = float((gm & go).sum() / max((gm | go).sum(), 1))
    g = go if a.coords == 'off' else gm; vox = np.argwhere(g); pos = (vox + 0.5) / 64 - 0.5
    P = torch.from_numpy(pos).float().cuda(); idx = torch.from_numpy(vox).cuda()
    acc = torch.zeros(len(P), 1024, device='cuda')
    for i in range(0, len(fr), a.bs):
        ims, ex, ins = [], [], []
        for f in fr[i:i + a.bs]:
            im = np.array(Image.open(io.BytesIO(files[os.path.basename(f['file_path'])])).resize((518, 518), Image.Resampling.LANCZOS)).astype(np.float32) / 255
            im = im[:, :, :3] * im[:, :, 3:]; ims.append(norm(torch.from_numpy(im).permute(2, 0, 1)))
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
    print(f'E|{uid}|뷰 {len(fr)}|칸 {len(vox)} (공식 점유 {int(go.sum())} · mesh.ply {int(gm.sum())} · IoU {iou:.3f})|{time.time() - t0:.1f}s|{time.strftime("%H:%M:%S")}', flush=True)
cur, files, n = None, {}, 0
with tarfile.open(fileobj=sys.stdin.buffer, mode='r|') as T:
    for m in T:
        if not m.isfile(): continue
        parts = m.name.strip('./').split('/'); uid, fn = parts[-2], parts[-1]
        if uid != cur:
            if cur is not None: process(cur, files); n += 1
            cur, files = uid, {}
        files[fn] = T.extractfile(m).read()
    if cur is not None: process(cur, files); n += 1
print(f'ENC_DONE {n}개 {time.strftime("%H:%M:%S")}', flush=True)
