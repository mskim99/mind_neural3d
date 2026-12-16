# MS-2 ⓪-a (12-11 총괄 인계, 사용자 확인 11:10): 원 피질 반응을 촬영 회차별로 정규화한 뒤 얼린 UKB ViT에 넣어 층별 특징 — 학습 · 생성 없음
#  정규화 = MS-1 "회차 앎": 화소 · 프레임별 통계를 그 회차 train 물체(정답 안 씀)에서 잼. train 물체 = 자기 회차 통계, test 물체 = 제시된 두 회차 통계의 평균
#  kind mean = 회차 평균 빼기, z = 평균 빼고 회차 표준편차로 나누기. 유효 화소(이 피험자 train에서 0이 아닌 적이 있는 화소) 밖은 0으로 둠(ViT in_norm이 0을 무효로 봄)
#  그 뒤는 S-4 s4_feat.py와 같음: in_norm → 블록 1 ~ 24 + 마지막 LayerNorm, CLS · 유효 패치 평균, 프레임 2 ~ 7 평균
# 실행 위치 $W/MinD-3D. 사용: python ms2_feat.py <ckpt> <data_root> <out 폴더> <sub ...>
import os, sys, csv, glob, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import load_encoder
from omegaconf import OmegaConf
CK, DR, O = sys.argv[1:4]; SUBS = sys.argv[4:]; FR = list(range(2, 8)); os.makedirs(O, exist_ok=True)
ck = torch.load(CK, map_location='cpu', weights_only=False); assert len(set(ck['enc_paths'])) == 1 and int(ck['args'].get('in_norm', 0)) == 1
cfg = OmegaConf.load(os.path.join(ck['args']['repo'], 'configs', 'mind3d_pp.yaml')); enc = load_encoder(ck['enc_paths'][0], cfg).cuda().eval()   # float32
SYN = list(ck['classes'])
def ids(split): return [l.strip() for l in open(f'{DR}/annotations/core_{split}_list.txt') if l.strip()]
@torch.no_grad()
def vit_layers(x, pm):   # s4_feat.py와 같음
    m = (x != 0).to(x.dtype); n = m.sum((2, 3), keepdim=True).clamp_min(1); mu = (x * m).sum((2, 3), keepdim=True) / n
    sd = (((x - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6; x = (x - mu) / sd * m
    h = enc.patch_embed(x) + enc.pos_embed[:, 1:, :]; c = (enc.cls_token + enc.pos_embed[:, :1, :]).expand(h.shape[0], -1, -1); h = torch.cat((c, h), 1)
    outs = []
    def pool(z): return torch.stack([z[:, 0], (z[:, 1:] * pm[None, :, None]).sum(1) / pm.sum()], 1)
    for b in enc.blocks: h = b(h); outs.append(pool(h))
    outs.append(pool(enc.norm(h))); return torch.stack(outs, 1).float()
def occ_map(s):   # MS-1 load()와 같은 방식: 자극 경로 → [(회차, 회차 안 위치)]
    occ = {}
    for fn in glob.glob(f'{DR}/annotations/sub_{s[-4:]}_beh/shape_*_*.csv'):
        run = int(os.path.basename(fn)[:-4].split('_')[-1]); j = 0
        for r in csv.DictReader(open(fn)):
            pth = r.get('stim_path', '') or ''
            if pth.endswith('.mp4'): occ.setdefault(pth.split('stimuli/')[1][:-4], []).append((run, j)); j += 1
    return occ
def load(k): return np.load(f'{DR}/{s}/npy_data/{k}.npy').astype(np.float32)[FR]   # [6, 256, 256]
for s in SUBS:
    if os.path.exists(f'{O}/{s}.npz'): continue
    ks = [(sp, k) for sp in ('train', 'test') for k in ids(sp) if os.path.exists(f'{DR}/{s}/npy_data/{k}.npy')]
    tr = [k for sp, k in ks if sp == 'train']; occ = occ_map(s)
    assert all(len(occ[k]) == 1 for k in tr) and all(len(occ[k]) == 2 for sp, k in ks if sp == 'test')
    vm = np.zeros((256, 256), bool)
    for k in tr: vm |= (load(k) != 0).any(0)
    pm = torch.from_numpy(vm.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(256, 256).any(1)).cuda().float()
    # 회차별 화소 · 프레임 통계 (train 물체만)
    byrun = {}
    for k in tr: byrun.setdefault(occ[k][0][0], []).append(k)
    ST = {}
    for q, kk in byrun.items():
        a = np.stack([load(k) for k in kk]); sd = a.std(0); sd[sd < 1e-6] = 1.0; ST[q] = (a.mean(0), sd)
    def stat(k, sp):
        if sp == 'train': return ST[occ[k][0][0]]
        (q1, _), (q2, _) = occ[k]; return (ST[q1][0] + ST[q2][0]) / 2, (ST[q1][1] + ST[q2][1]) / 2
    VIT = {'mean': [], 'z': []}; RUNS = []
    for i in range(0, len(ks), 16):
        b = ks[i:i + 16]; a = np.stack([load(k) for _, k in b]); M = np.stack([stat(k, sp)[0] for sp, k in b]); SD = np.stack([stat(k, sp)[1] for sp, k in b])
        for kind in ('mean', 'z'):
            x = (a - M) if kind == 'mean' else (a - M) / SD
            mk = np.broadcast_to(vm, x.shape); x = np.where(mk, x, 0).astype(np.float32); x[(x == 0) & mk] = 1e-6   # 유효 화소가 정확히 0이 되어 무효로 읽히는 일 막기
            v = vit_layers(torch.from_numpy(x.astype(np.float32)).cuda().reshape(-1, 1, 256, 256), pm).view(len(b), len(FR), 25, 2, -1).mean(1).cpu().numpy()
            assert np.isfinite(v).all(), 'ViT 특징에 inf · nan'; VIT[kind].append(v)
    out = {f'vit_{kd}': np.concatenate(v) for kd, v in VIT.items()}
    for kd in list(out):   # 저장 크기: 값 범위가 fp16 안이면 fp16
        if np.abs(out[kd]).max() < 3e4: out[kd] = out[kd].astype(np.float16)
    np.savez(f'{O}/{s}.npz', **out, name=np.array([k for _, k in ks]), split=np.array([sp for sp, _ in ks]),
             cat=np.array([SYN.index(k.split('/')[0]) for _, k in ks]), vmask=vm, pmask=pm.cpu().numpy().astype(bool))
    print(f'MS2_FEAT {s} train {len(tr)} · test {len(ks) - len(tr)} · 회차 {len(byrun)} · 유효 화소 {int(vm.sum())} · dtype {out["vit_mean"].dtype}', flush=True)
print('MS2_FEAT_DONE', flush=True)
