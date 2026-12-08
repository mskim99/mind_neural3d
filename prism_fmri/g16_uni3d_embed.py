# G-16 진단 0 (12-08, 총괄 인계 · 사용자 확인 18:45): GT 메시 → 표면 점구름 → Uni3D-L 전역 형상 임베딩(1024) — 학습 없음
#  Cross-cue 저장소(KamitaniLab/3dReconstruction)는 점구름 AE 가중치를 공개하지 않아(README: 파일을 직접 넣으라고만 함) 인계의 대안 ㉯ Uni3D 사용
#  전처리는 Uni3D 평가 코드(data/datasets.py, openshape 설정) 그대로: 점 10,000개, y ↔ z 바꿈, 중심 빼고 단위 구로, 색 없음 = 0.4
#  pointnet2_ops(CUDA 확장)는 빌드하지 않고 FPS를 순수 torch로 바꿔 씀(결정적 시작점 0). 체크포인트는 weights_only로 읽음
#  출력: <out>/uni3d_{train,test}_s{seed}.npz — name, emb [N,1024] (정규화 전 원 값)
# 사용: python g16_uni3d_embed.py --uni3d /home/oem/jhj/MinD-3D++/tools/Uni3D --out /home/oem/jhj/MinD-3D++/prism_g16/teacher --seed 0
import os, sys, types, argparse, numpy as np, torch, trimesh
p = argparse.ArgumentParser(); p.add_argument('--uni3d', required=True); p.add_argument('--out', required=True); p.add_argument('--seed', type=int, default=0)
p.add_argument('--npoints', type=int, default=10000); p.add_argument('--bs', type=int, default=16); a = p.parse_args()
W = '/home/oem/jhj/MinD-3D++'; os.makedirs(a.out, exist_ok=True)
sys.modules['easydict'] = types.SimpleNamespace(EasyDict=dict)
po = types.ModuleType('pointnet2_ops'); pu = types.ModuleType('pointnet2_ops.pointnet2_utils')
def furthest_point_sample(xyz, n):   # [B,N,3] → [B,n] long, 시작점 0 (pointnet2_ops와 같은 규칙)
    B, N, _ = xyz.shape; idx = torch.zeros(B, n, dtype=torch.long, device=xyz.device); dist = torch.full((B, N), 1e10, device=xyz.device)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device); ar = torch.arange(B, device=xyz.device)
    for i in range(n):
        idx[:, i] = far; c = xyz[ar, far].unsqueeze(1); d = ((xyz - c) ** 2).sum(-1); dist = torch.minimum(dist, d); far = dist.argmax(-1)
    return idx
def gather_operation(feat, idx):   # feat [B,C,N], idx [B,n] → [B,C,n]
    return torch.gather(feat, 2, idx.unsqueeze(1).expand(-1, feat.shape[1], -1))
pu.furthest_point_sample = furthest_point_sample; pu.gather_operation = gather_operation; po.pointnet2_utils = pu
sys.modules['pointnet2_ops'] = po; sys.modules['pointnet2_ops.pointnet2_utils'] = pu
sys.path.insert(0, a.uni3d)
import timm
from models.point_encoder import PointcloudEncoder
args = types.SimpleNamespace(pc_feat_dim=1024, embed_dim=1024, group_size=64, num_group=512, pc_encoder_dim=512, patch_dropout=0.0)
enc = PointcloudEncoder(timm.create_model('eva02_large_patch14_448', pretrained=False, drop_path_rate=0.0), args)
sd = torch.load(f'{a.uni3d}/ckpt/modelzoo/uni3d-l/model.pt', map_location='cpu', weights_only=True)['module']
sd = {k[len('point_encoder.'):]: v for k, v in sd.items() if k.startswith('point_encoder.')}
miss, unexp = enc.load_state_dict(sd, strict=False); print('LOAD missing', len(miss), miss[:5], '| unexpected', len(unexp), unexp[:5], flush=True)
enc = enc.cuda().eval()
def cloud(path):
    m = trimesh.load(path, force='mesh'); x, _ = trimesh.sample.sample_surface(m, a.npoints, seed=a.seed); x = np.asarray(x, np.float32)
    x[:, [1, 2]] = x[:, [2, 1]]; x = x - x.mean(0); r = np.linalg.norm(x, axis=1).max(); x = x / r if r > 1e-6 else x * 0
    return x
for split, lst in (('test', 'core_test_list.txt'), ('train', 'core_train_list.txt')):
    keys = [l.strip() for l in open(f'{W}/data/fMRI-Shape/annotations/{lst}') if l.strip()]
    root = f'{W}/eval_gt_shape/ShapeNetCore_sub01' if split == 'test' else f'{W}/data/shapenet_b'
    E = np.zeros((len(keys), 1024), np.float32); ok = np.zeros(len(keys), bool); buf = []
    def flush():
        if not buf: return
        X = torch.from_numpy(np.stack([b[1] for b in buf])).cuda(); C = torch.full_like(X, 0.4)
        with torch.no_grad(): e = enc(X, C).float().cpu().numpy()
        for (i, _), v in zip(buf, e): E[i] = v; ok[i] = True
        buf.clear()
    for i, k in enumerate(keys):
        f = f'{root}/{k}/models/model_normalized.obj'
        if not os.path.exists(f): print('없음', k, flush=True); continue
        try: buf.append((i, cloud(f)))
        except Exception as ex: print('실패', k, ex, flush=True); continue
        if len(buf) == a.bs: flush()
        if (i + 1) % 200 == 0: print(f'[{split} {i + 1}/{len(keys)}]', flush=True)
    flush()
    np.savez(f'{a.out}/uni3d_{split}_s{a.seed}.npz', name=np.array(keys), emb=E, ok=ok); print('EMB_DONE', split, ok.sum(), '/', len(keys), flush=True)
