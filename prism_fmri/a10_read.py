# 12-04 A-10 ①: 외형 종류 M개가 fMRI에서 읽히나 — Detail Regressor 입력(Appearance 갈래 384, 프레임 평균 [257, 384])에서 종류 분류
#  a9_app.py ②③와 같은 입력 추출(S-3 고정, model.app[si]의 forward_pre_hook, fp32) · 같은 머리 구조(AppHead: Linear Readout + Residual MLP, 출력층 0 초기화) · 같은 학습 절차
#   (AdamW lr 1e-4 · betas (0.9, 0.95) · wd 0.01 · 배치 8 · warmup 71 → cosine · 2,857스텝 · seed 0)에 출력만 종류 수, 손실은 cross entropy (라벨 없음 = -1은 손실에서 뺌)
#  피험자별(7명) × 라벨 세트별(L1 ~ L4, 로컬 a10_labels.py가 train 기준으로 만든 것) 머리 하나씩
# 출력 <out>/pred_<sub>.npz : name_tr · name_te · logit_<세트>_tr · logit_<세트>_te   +  <out>/a10_read_log.json (세트별 마지막 손실 · train 정확도)
# 사용 (MinD-3D++ venv, 실행 위치 $W/run): python a10_read.py --repo $W/MinD-3D --data_root $DR --ckpt <S-3> --labels <a10_labels.npz> --out $W/prism_a10
import os, sys, json, math, time, argparse, numpy as np, torch, torch.nn as nn
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import build_from_ckpt
p = argparse.ArgumentParser()
for k in ('repo', 'data_root', 'ckpt', 'labels', 'out'): p.add_argument('--' + k, required=True)
p.add_argument('--subs', default='sub-0001,sub-0002,sub-0003,sub-0005,sub-0006,sub-0007,sub-0008'); p.add_argument('--sets', default='L1,L1s,L2,L3,L4')   # L1s = L1′ 본 것 기준 (사용자 12-04 17:06)
p.add_argument('--steps', type=int, default=2857); p.add_argument('--warmup', type=int, default=71)
p.add_argument('--bs', type=int, default=8); p.add_argument('--lr', type=float, default=1e-4); p.add_argument('--wd', type=float, default=0.01); p.add_argument('--seed', type=int, default=0)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
lst = lambda s: [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{s}_list.txt')) if l.strip()]

class ClsHead(nn.Module):   # prism.AppHead와 같은 구조, 출력 차원만 K
    def __init__(self, K, d=384, r=8, n_tok=257, h=256):
        super().__init__()
        self.n = nn.LayerNorm(d); self.red = nn.Linear(d, r); self.lin = nn.Linear(n_tok * r, K)
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.LayerNorm(h), nn.Linear(h, K))
        for m in (self.lin, self.mlp[-1]): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, x):
        x = self.n(x); return self.lin(self.red(x).flatten(1)) + self.mlp(x.mean(1))

LB = np.load(a.labels); LK = {str(k): i for i, k in enumerate(LB['keys'])}; SETS = a.sets.split(',')
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); SUBS = ck['subs']; FRAMES = list(range(2, 8))
model = build_from_ckpt(ck, a.repo).cuda().eval(); assert model.app_head and model.app_in == 'v', 'S-3 (app_in v) 체크포인트가 아님'
LOG = {}
for sub in a.subs.split(','):
    si = SUBS.index(sub); CAP = {}
    h = model.app[si].register_forward_pre_hook(lambda m, inp: CAP.__setitem__('x', inp[0].detach().float().cpu()))
    def feats(ids):
        X = []
        for i in range(0, len(ids), 8):
            ks = ids[i:i + 8]
            x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, sub, 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in ks])).cuda()
            fi = torch.tensor(FRAMES).expand(len(ks), -1).cuda()
            with torch.no_grad(): model(x, fi, torch.full((len(ks),), si, dtype=torch.long, device='cuda'))
            X.append(CAP['x'])
        return torch.cat(X)
    IDTR = [k for k in lst('train') if os.path.exists(os.path.join(a.data_root, sub, 'npy_data', k + '.npy'))]; IDTE = lst('test')
    Xtr = feats(IDTR); Xte = feats(IDTE); h.remove()
    print(f'A10_FEAT {time.strftime("%H:%M:%S")} {sub} train {tuple(Xtr.shape)} test {tuple(Xte.shape)}', flush=True)
    R = {'name_tr': np.array(IDTR), 'name_te': np.array(IDTE)}; Xg = Xtr.cuda(); Xtg = Xte.cuda(); LOG[sub] = {}
    for s in SETS:
        y = torch.tensor([int(LB[s][LK[k]]) for k in IDTR]); K = int(LB[s].max()) + 1
        torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
        hd = ClsHead(K, Xtr.shape[-1]).cuda().train()
        opt = torch.optim.AdamW(hd.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, t / a.steps))))
        idx = np.where(y.numpy() >= 0)[0]; yg = y.cuda(); perm = []; L = []
        for t in range(a.steps):
            if len(perm) < a.bs: perm += rng.permutation(idx).tolist()
            b = perm[:a.bs]; perm = perm[a.bs:]
            loss = nn.functional.cross_entropy(hd(Xg[b]), yg[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); L.append(float(loss))
        hd.eval()
        with torch.no_grad(): ltr = hd(Xg).cpu().numpy(); lte = hd(Xtg).cpu().numpy()
        R[f'logit_{s}_tr'] = ltr.astype(np.float32); R[f'logit_{s}_te'] = lte.astype(np.float32)
        m = y.numpy() >= 0; LOG[sub][s] = {'K': K, 'loss_last200': round(float(np.mean(L[-200:])), 4), 'train_acc': round(float((ltr.argmax(1)[m] == y.numpy()[m]).mean()), 3)}
        print(f'A10_HEAD {time.strftime("%H:%M:%S")} {sub} {s} K {K} loss {LOG[sub][s]["loss_last200"]} train_acc {LOG[sub][s]["train_acc"]}', flush=True)
    np.savez(f'{a.out}/pred_{sub}.npz', **R); del Xg, Xtg; torch.cuda.empty_cache()
json.dump(LOG, open(f'{a.out}/a10_read_log.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('A10_READ_DONE', flush=True)
