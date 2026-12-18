# -*- coding: utf-8 -*-
# 램프진단 (총괄 인계 12-18, 사용자 확인 15:25): 학습 없음, GPU 0 빈틈(생성과 같은 잠금 파일 gpu_heavy.lock + 남은 메모리 확인)
#  ① 생성기 사전 분포: 원래 TRELLIS-text-base(LoRA · fMRI 없음) 문장 "a lamp" 시드 0 ~ 19 + "a floor lamp" · "a table lamp" · "a pendant lamp" 시드 0 ~ 4
#     → 1단계 점유 64³ + 2단계 외형(같은 문장)을 Gaussian 렌더(방위 45 · 고도 20 · 거리 2 · FOV 40, 정성용)
#     최근접 train 형상: train 1,299개 공식 점유의 형상 잠재(prism_g33/z_off) → 같은 디코더 > 0 → 점유, 칸 중심 점(최대 4,096개)끼리 CD(양방향 평균 거리),
#     생성물을 위 축(TRELLIS z) 둘레 8방향(45°) 돌린 것 중 최소. 칸 좌표 /64 − 0.5. cf09b30a(토치형 train 램프)와의 거리도 따로
#  ② 64³ 왕복: test GT 메시(shapenet_b models/model_normalized.obj) → g30_occ.official(공식 voxelize) → TRELLIS 축 → 형상 VAE 인코더(image-large ss_enc, 평균) → 디코더 > 0
#     → 원래 점유와 IoU · 칸 점 CD(돌림 없음). test 램프 8 + 다른 범주마다 2(앞 2개) + train cf09b30a · 5f1dec07 · b442b550. 정성 = 원래 · 복원 점유를 칸 점 투영 그림으로 나란히
# 사용 (meshgen venv): python lampdiag.py --out <prism_lampdiag>
import os, sys, glob, json, time, argparse, fcntl, subprocess, numpy as np
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--trellis_repo', default='/home/oem/jhj/meshgen_tools/repo/third_party/TRELLIS'); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; O = a.out; os.makedirs(f'{O}/gen', exist_ok=True); os.makedirs(f'{O}/rt', exist_ok=True)
_lk = open(os.environ.get('GEN_LOCK', f'{W}/gpu_heavy.lock'), 'w'); fcntl.flock(_lk, fcntl.LOCK_EX)
while int(subprocess.check_output(['nvidia-smi', '-i', os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0], '--query-gpu=memory.free', '--format=csv,noheader,nounits']).split()[0]) < 14000: time.sleep(20)
print('잠금 · 메모리 확인 끝', time.strftime('%H:%M:%S'), flush=True)
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import torch
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
sys.path.insert(0, a.trellis_repo); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis import models as TM
from trellis.utils import render_utils
tr = lambda g: np.flip(g.transpose(0, 2, 1), axis=1).copy()   # g30_occ.py와 같음 (그 파일은 import하면 본문이 돌아 복사)
def official(f):   # g30_occ.official과 같음: 공식 TRELLIS voxelize (bbox 중심, 가장 긴 변 1, Open3D 1/64)
    import open3d as o3d, trimesh
    m = trimesh.load(f, file_type='obj', force='mesh', process=False)
    v = np.asarray(m.vertices, np.float64); lo, hi = v.min(0), v.max(0); v = np.clip((v - (lo + hi) / 2) / (hi - lo).max(), -0.5 + 1e-6, 0.5 - 1e-6)
    mm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v), o3d.utility.Vector3iVector(np.asarray(m.faces, np.int32)))
    vg = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(mm, voxel_size=1 / 64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
    idx = np.array([x.grid_index for x in vg.get_voxels()]); g = np.zeros((64, 64, 64), bool); g[idx[:, 0], idx[:, 1], idx[:, 2]] = True
    return g
HUB = os.path.join(os.environ.get('HF_HOME', ''), 'hub')
TROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-text-base/snapshots/*/pipeline.json'))[-1])
CK = os.path.join(os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-image-large/snapshots/*/pipeline.json'))[-1]), 'ckpts')
TP = TrellisTextTo3DPipeline.from_pretrained(TROOT); TP.cuda(); DEC = TP.models['sparse_structure_decoder']
ENC = TM.from_pretrained(f'{CK}/ss_enc_conv3d_16l8_fp16').cuda().eval()
print('text-base', TROOT, '| 인코더', CK, flush=True)
pts = lambda o: np.argwhere(o).astype(np.float32) / 64 - 0.5 + 1 / 128
def sub(P, n=4096, s=0): return P if len(P) <= n else P[np.random.default_rng(s).choice(len(P), n, replace=False)]
def cd(A, B):
    A, B = torch.from_numpy(A).cuda(), torch.from_numpy(B).cuda(); d = torch.cdist(A, B); return float((d.min(1).values.mean() + d.min(0).values.mean()) / 2)
def rotz(P, k):
    c, s = np.cos(k * np.pi / 4), np.sin(k * np.pi / 4); R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32); return P @ R.T
def proj(o, path):   # 칸 점 3방향 투영 (정면 · 옆 · 위), 흰 배경 회색
    ims = []
    for ax in (1, 0, 2):
        m = o.any(ax); ims.append(np.where(np.rot90(m), 80, 255).astype(np.uint8))
    Image.fromarray(np.concatenate([np.pad(i, 2, constant_values=200) for i in ims], 1)).resize((3 * 68 * 3, 68 * 3), Image.NEAREST).save(path)
# train 점유 (z_off → 디코더)
TRL = [l.strip().split('/') for l in open(f'{W}/data/fMRI-Shape/annotations/core_train_list.txt') if l.strip()]; TCAT = {u: c for c, u in TRL}
TRU = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{W}/prism_g33/z_off/*.npy')); TRP = {}
with torch.no_grad():
    for i in range(0, len(TRU), 32):
        z = torch.from_numpy(np.stack([np.load(f'{W}/prism_g33/z_off/{u}.npy') for u in TRU[i:i + 32]])).float().cuda(); oc = (DEC(z)[:, 0] > 0).cpu().numpy()
        for u, o in zip(TRU[i:i + 32], oc): TRP[u] = sub(pts(o))
print('train 점유', len(TRP), flush=True)
R1 = {}
JOBS = [('a lamp', s) for s in range(20)] + [(t, s) for t in ('a floor lamp', 'a table lamp', 'a pendant lamp') for s in range(5)]
EX, IN = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([float(np.deg2rad(45))], [float(np.deg2rad(20))], 2.0, 40)
for t, s in JOBS:
    key = f'{t.replace(" ", "_")}_s{s}'
    with torch.no_grad():
        cond = TP.get_cond([t]); torch.manual_seed(s); co = TP.sample_sparse_structure(cond, 1)
        o = np.zeros((64, 64, 64), bool); c = co[:, 1:].cpu().numpy(); o[c[:, 0], c[:, 1], c[:, 2]] = True
        slat = TP.sample_slat(cond, co); gs = TP.decode_slat(slat, ['gaussian'])['gaussian'][0]
        img = render_utils.render_frames(gs, EX, IN, {'resolution': 384, 'bg_color': (1, 1, 1)}, verbose=False)['color'][0]
    Image.fromarray(img).save(f'{O}/gen/{key}.png'); np.save(f'{O}/gen/{key}_occ.npy', np.packbits(o.reshape(-1))); proj(o, f'{O}/gen/{key}_occ.png')
    P = sub(pts(o)); Pr = [rotz(P, k) for k in range(8)]; D = {}
    Qs = list(TRP.items())
    with torch.no_grad():
        Pt = [torch.from_numpy(x).cuda() for x in Pr]
        for u, Q in Qs:
            Qt = torch.from_numpy(Q).cuda(); D[u] = min(float((torch.cdist(x, Qt).min(1).values.mean() + torch.cdist(x, Qt).min(0).values.mean()) / 2) for x in Pt)
    nn = sorted(D, key=D.get)[:3]
    R1[key] = {'text': t, 'seed': s, 'n_vox': int(o.sum()), 'nn': [(u, TCAT.get(u), D[u]) for u in nn], 'd_cf09b30a': D.get('cf09b30a89f70929cc67b3de75c44c76'), 'd_5f1dec07': D.get('5f1dec078cee0f78c580fdeb5460f6d6')}
    print(f'[①] {key} 칸 {int(o.sum())} | 최근접 {[(u[:8], TCAT.get(u), round(D[u], 4)) for u in nn]} | cf09b30a {R1[key]["d_cf09b30a"]:.4f}', flush=True)
json.dump(R1, open(f'{O}/prior.json', 'w'), indent=1)
# ② 왕복
TE = [l.strip().split('/') for l in open(f'{W}/data/fMRI-Shape/annotations/core_test_list.txt') if l.strip()]; byc = {}
for c, u in TE: byc.setdefault(c, []).append(u)
L2 = [(c, u, 'test') for c, u in TE if c == '03636649'] + [(c, u, 'test') for c in sorted(byc) if c != '03636649' for u in byc[c][:2]] + \
     [('03636649', 'cf09b30a89f70929cc67b3de75c44c76', 'train'), ('03636649', '5f1dec078cee0f78c580fdeb5460f6d6', 'train'), ('04401088', 'b442b550e827cbcc8ea897fbf75dc392', 'train')]
R2 = {}
for c, u, sp in L2:
    f = f'{W}/data/shapenet_b/{c}/{u}/models/model_normalized.obj'
    if not os.path.exists(f): print('메시 없음', u, flush=True); continue
    g = tr(official(f))
    with torch.no_grad():
        z = ENC(torch.from_numpy(g.astype(np.float32))[None, None].cuda(), sample_posterior=False); r = (DEC(z)[0, 0] > 0).cpu().numpy()
    iou = float((g & r).sum() / max((g | r).sum(), 1)); d = cd(sub(pts(g)), sub(pts(r))); miss = float((g & ~r).sum() / g.sum())
    R2[u] = {'cat': c, 'split': sp, 'n_gt': int(g.sum()), 'n_rt': int(r.sum()), 'iou': iou, 'cd': d, 'miss': miss}
    proj(g, f'{O}/rt/{c}_{u[:8]}_gt.png'); proj(r, f'{O}/rt/{c}_{u[:8]}_rt.png')
    print(f'[②] {sp} {c} {u[:8]} 칸 {int(g.sum())} → {int(r.sum())} | IoU {iou:.4f} · 놓친 칸 {miss:.4f} · CD {d:.5f}', flush=True)
json.dump(R2, open(f'{O}/roundtrip.json', 'w'), indent=1); print('LAMPDIAG_DONE', flush=True)
