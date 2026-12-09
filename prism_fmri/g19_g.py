# G-19 (12-09 총괄 인계, 사용자 확인 10:07): 회귀기 g — TRELLIS 구조 잠재 [8, 16³] → Uni3D 임베딩(GT 점유 규칙, L2 정규화). 가이던스에서 미분 가능하게 씀
#  학습: train 1,300 중 train 검증 104는 뺌, 나머지에서 물체 단위 10 %(seed 0) 검증. 입력에 잡음 증강(표본화 중 ẑ0가 깨끗하지 않으므로, 표준편차 × U(0, 0.5))
#  손실 = (1 − cos) + 대칭 InfoNCE(배치 128, τ 학습). 품질: 검증 cos · 같은 category 양자택일(cos(예측 i, GT i) > cos(예측 i, GT j), j = 같은 category 다른 검증 물체)
# 사용 (meshgen 또는 MinD-3D++ venv, GPU): python g19_g.py train <zgt 폴더> <gt emb npz> <train104.txt> <out 폴더>
import sys, os, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
class G(nn.Module):
    def __init__(s):
        super().__init__()
        s.net = nn.Sequential(nn.Conv3d(8, 64, 3, padding=1), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv3d(64, 128, 3, stride=2, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
                              nn.Conv3d(128, 256, 3, stride=2, padding=1), nn.GroupNorm(8, 256), nn.GELU(), nn.Flatten(), nn.Linear(256 * 64, 1024))
        s.register_buffer('mu', torch.zeros(1, 8, 1, 1, 1)); s.register_buffer('sd', torch.ones(1, 8, 1, 1, 1)); s.logT = nn.Parameter(torch.tensor(-2.659))
    def forward(s, z): return F.normalize(s.net((z.float() - s.mu) / s.sd), dim=-1)
def load_g(path, dev='cuda'):
    g = G(); g.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)); return g.to(dev).eval()
if __name__ == '__main__' and sys.argv[1] == 'train':
    ZD, GE, LST, O = sys.argv[2:6]; os.makedirs(O, exist_ok=True); dev = 'cuda'; torch.manual_seed(0); rng = np.random.default_rng(0)
    Z = np.load(GE); names = [str(x) for x in Z['name']]; held = {l.strip() for l in open(LST) if l.strip()}
    idx = [i for i, k in enumerate(names) if k not in held and Z['ok'][i] and os.path.exists(f'{ZD}/{k.split("/")[1]}.npy')]
    X = torch.from_numpy(np.stack([np.load(f'{ZD}/{names[i].split("/")[1]}.npy') for i in idx])).float(); Y = F.normalize(torch.from_numpy(Z['emb'][idx]).float(), dim=-1)
    cat = np.array([names[i].split('/')[0] for i in idx]); p = rng.permutation(len(idx)); nv = len(idx) // 10; VA, TR = np.sort(p[:nv]), np.sort(p[nv:])
    g = G().to(dev); g.mu.copy_(X[TR].mean((0, 2, 3, 4), keepdim=True)[0:1]); g.sd.copy_(X[TR].std((0, 2, 3, 4), keepdim=True)[0:1] + 1e-6)
    X, Y = X.to(dev), Y.to(dev); opt = torch.optim.AdamW(g.parameters(), lr=3e-4, weight_decay=0.05); steps = 3000; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
    def evalq(ix):
        g.eval()
        with torch.no_grad(): P = torch.cat([g(X[torch.from_numpy(ix[i:i + 64]).to(dev)]) for i in range(0, len(ix), 64)]).cpu().numpy()
        g.train(); T = Y[torch.from_numpy(ix).to(dev)].cpu().numpy(); C = P @ T.T; c = cat[ix]; M = (c[:, None] == c[None]) & ~np.eye(len(ix), dtype=bool)
        return float(np.diag(C).mean()), float(((np.diag(C)[:, None] > C) & M).sum() / M.sum()), float((C.argmax(1) == np.arange(len(ix))).mean())
    log = []
    for st in range(1, steps + 1):
        b = torch.from_numpy(rng.choice(TR, 128, replace=False)).to(dev); x = X[b]; x = x + torch.randn_like(x) * g.sd * torch.rand(len(b), 1, 1, 1, 1, device=dev) * 0.5
        e = g(x); t = Y[b]; lg = e @ t.t() / g.logT.exp().clamp_min(0.01); y = torch.arange(len(b), device=dev)
        L = (1 - (e * t).sum(-1)).mean() + (F.cross_entropy(lg, y) + F.cross_entropy(lg.t(), y)) / 2; opt.zero_grad(); L.backward(); opt.step(); sch.step()
        if st % 500 == 0: q = evalq(VA); log.append([st, float(L), *q]); print(f'step {st} 손실 {float(L):.3f} | 검증 cos {q[0]:.3f} · 같은 범주 양자택일 {q[1]:.3f} · 1등 {q[2]:.3f}', flush=True)
    torch.save(g.state_dict(), f'{O}/g.pt'); q = evalq(VA)
    json.dump({'n_train': len(TR), 'n_val': len(VA), 'val_cos': round(q[0], 4), 'val_tafc_same_cat': round(q[1], 4), 'val_top1': round(q[2], 4), 'log': log}, open(f'{O}/g_quality.json', 'w'), indent=1)
    print(f'G19_G_DONE 검증 cos {q[0]:.3f} · 같은 범주 양자택일 {q[1]:.3f}', flush=True)
