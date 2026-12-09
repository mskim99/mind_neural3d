# G-18 · G-19 (12-09 총괄 인계, 사용자 확인 10:07) 공용: Uni3D-L 인코더 불러오기 + 64³ 점유 → 표면 점구름 → 임베딩
#  인코더 · 전처리 = g16_uni3d_embed.py와 같음(점 10,000, y ↔ z, 중심 빼고 단위 구, 색 0.4, 순수 torch FPS, weights_only)
#  점유 점: 표면 칸(6이웃 중 빈 칸이 있는 점유 칸) 중심 + 칸 안 균일 흔들림, 10,000개 복원추출(seed 고정). 좌표는 TRELLIS 점유 축(a, b, c)을
#  GT 메시 축으로 되돌린 뒤(encz: (x, y, z) → (x, −z, y) 이므로 x = a, y = c, z = −b) 메시 규칙(y ↔ z)을 그대로 적용
import os, sys, types, numpy as np, torch
def load_encoder(uni3d_dir, dev='cuda'):
    sys.modules.setdefault('easydict', types.SimpleNamespace(EasyDict=dict))
    po = types.ModuleType('pointnet2_ops'); pu = types.ModuleType('pointnet2_ops.pointnet2_utils')
    def furthest_point_sample(xyz, n):
        B, N, _ = xyz.shape; idx = torch.zeros(B, n, dtype=torch.long, device=xyz.device); dist = torch.full((B, N), 1e10, device=xyz.device)
        far = torch.zeros(B, dtype=torch.long, device=xyz.device); ar = torch.arange(B, device=xyz.device)
        for i in range(n):
            idx[:, i] = far; c = xyz[ar, far].unsqueeze(1); d = ((xyz - c) ** 2).sum(-1); dist = torch.minimum(dist, d); far = dist.argmax(-1)
        return idx
    def gather_operation(feat, idx): return torch.gather(feat, 2, idx.unsqueeze(1).expand(-1, feat.shape[1], -1))
    pu.furthest_point_sample = furthest_point_sample; pu.gather_operation = gather_operation; po.pointnet2_utils = pu
    sys.modules['pointnet2_ops'] = po; sys.modules['pointnet2_ops.pointnet2_utils'] = pu
    sys.path.insert(0, uni3d_dir)
    import timm
    from models.point_encoder import PointcloudEncoder
    args = types.SimpleNamespace(pc_feat_dim=1024, embed_dim=1024, group_size=64, num_group=512, pc_encoder_dim=512, patch_dropout=0.0)
    enc = PointcloudEncoder(timm.create_model('eva02_large_patch14_448', pretrained=False, drop_path_rate=0.0), args)
    sd = torch.load(f'{uni3d_dir}/ckpt/modelzoo/uni3d-l/model.pt', map_location='cpu', weights_only=True)['module']
    sd = {k[len('point_encoder.'):]: v for k, v in sd.items() if k.startswith('point_encoder.')}
    miss, unexp = enc.load_state_dict(sd, strict=False); print('UNI3D LOAD missing', len(miss), '| unexpected', len(unexp), flush=True)
    return enc.to(dev).eval()
def surface(o):
    p = np.pad(o, 1); inner = p[2:, 1:-1, 1:-1] & p[:-2, 1:-1, 1:-1] & p[1:-1, 2:, 1:-1] & p[1:-1, :-2, 1:-1] & p[1:-1, 1:-1, 2:] & p[1:-1, 1:-1, :-2]
    return np.argwhere(o & ~inner)
def occ_points(o, n=10000, seed=0):   # o: TRELLIS 축 64³ bool → 메시 규칙으로 바꾼 점 [n, 3] (단위 구)
    s = surface(o)
    if len(s) == 0: return None
    r = np.random.default_rng(seed); s = s[r.integers(0, len(s), n)] + r.random((n, 3)); s = s / 64.0 - 0.5
    x = np.stack([s[:, 0], s[:, 2], -s[:, 1]], 1)        # TRELLIS (a, b, c) → 메시 (x, y, z) = (a, c, −b)
    x[:, [1, 2]] = x[:, [2, 1]]; x = x - x.mean(0); rr = np.linalg.norm(x, axis=1).max(); return (x / rr if rr > 1e-6 else x * 0).astype(np.float32)
@torch.no_grad()
def embed(enc, clouds, bs=16, dev='cuda'):   # clouds: list of [n,3] (None = 빈 형상 → 0 벡터)
    out = np.zeros((len(clouds), 1024), np.float32); idx = [i for i, c in enumerate(clouds) if c is not None]
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]; X = torch.from_numpy(np.stack([clouds[k] for k in j])).to(dev); C = torch.full_like(X, 0.4)
        out[j] = enc(X, C).float().cpu().numpy()
    return out
def gt_occ(tgt, u):   # GT 64³ (shape_targets/voxels) → TRELLIS 축 (G-11 · G-14와 같은 변환)
    g = np.unpackbits(np.load(f'{tgt}/voxels/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64).astype(bool); return np.flip(g.transpose(0, 2, 1), axis=1).copy()
def load_occ(f): return np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
