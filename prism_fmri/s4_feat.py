# S-4 ⓪ (12-10 총괄 인계, 사용자 확인 22:34): 범주 선형 판독용 표현 뽑기 — 생성 · 학습 없음
#  ⓪-a 원시 피질: 프레임 2 ~ 7(학습에 쓰는 프레임) 평균, 유효 화소(이 피험자 train 물체에서 0이 아닌 적이 있는 화소)만
#  ⓪-b 얼린 ViT(UKB, 7명 공통) 층별: in_norm(학습 모델과 같은 화소 표준화) → 블록 1 ~ 24 출력 + 마지막 LayerNorm 출력(= Semantic 입력 층), 각 층 CLS · 유효 패치 평균, 프레임 평균
#  유효 패치 = 16×16 패치 중 유효 화소가 하나라도 있는 패치
# 실행 위치 $W/MinD-3D. 사용: python s4_feat.py <ckpt> <data_root> <out 폴더> <sub ...>
import os, sys, numpy as np, torch
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prism import load_encoder
from omegaconf import OmegaConf
CK, DR, O = sys.argv[1:4]; SUBS = sys.argv[4:]; FR = list(range(2, 8)); os.makedirs(O, exist_ok=True)
ck = torch.load(CK, map_location='cpu', weights_only=False); assert len(set(ck['enc_paths'])) == 1 and int(ck['args'].get('in_norm', 0)) == 1
cfg = OmegaConf.load(os.path.join(ck['args']['repo'], 'configs', 'mind3d_pp.yaml')); enc = load_encoder(ck['enc_paths'][0], cfg).cuda().eval()   # float32 (fp16은 깊은 층에서 넘침 — 12-10 첫 시도 inf)
SYN = list(ck['classes'])
def ids(split): return [l.strip() for l in open(f'{DR}/annotations/core_{split}_list.txt') if l.strip()]
@torch.no_grad()
def vit_layers(x, pm):   # x [N, 1, 256, 256] → [N, 25, 2, 1024]: (CLS, 유효 패치 평균)
    m = (x != 0).to(x.dtype); n = m.sum((2, 3), keepdim=True).clamp_min(1); mu = (x * m).sum((2, 3), keepdim=True) / n
    sd = (((x - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6; x = (x - mu) / sd * m
    h = enc.patch_embed(x) + enc.pos_embed[:, 1:, :]; c = (enc.cls_token + enc.pos_embed[:, :1, :]).expand(h.shape[0], -1, -1); h = torch.cat((c, h), 1)
    outs = []
    def pool(z): return torch.stack([z[:, 0], (z[:, 1:] * pm[None, :, None]).sum(1) / pm.sum()], 1)
    for b in enc.blocks: h = b(h); outs.append(pool(h))
    outs.append(pool(enc.norm(h))); return torch.stack(outs, 1).float()
for s in SUBS:
    if os.path.exists(f'{O}/{s}.npz'): continue
    ks = [(sp, k) for sp in ('train', 'test') for k in ids(sp) if os.path.exists(f'{DR}/{s}/npy_data/{k}.npy')]
    tr = [k for sp, k in ks if sp == 'train']
    vm = np.zeros((256, 256), bool)
    for k in tr: vm |= (np.load(f'{DR}/{s}/npy_data/{k}.npy')[FR] != 0).any(0)
    pm = torch.from_numpy(vm.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(256, 256).any(1)).cuda().float()
    RAW, VIT = [], []
    for i in range(0, len(ks), 16):
        a = np.stack([np.load(f'{DR}/{s}/npy_data/{k}.npy').astype(np.float32)[FR] for _, k in ks[i:i + 16]])   # [b, 6, 256, 256]
        RAW.append(a.mean(1)[:, vm].astype(np.float16))
        v = vit_layers(torch.from_numpy(a).cuda().reshape(-1, 1, 256, 256), pm).view(len(a), len(FR), 25, 2, -1).mean(1)
        v = v.cpu().numpy(); assert np.isfinite(v).all(), 'ViT 특징에 inf · nan'; VIT.append(v.astype(np.float32))
    np.savez(f'{O}/{s}.npz', raw=np.concatenate(RAW), vit=np.concatenate(VIT), name=np.array([k for _, k in ks]), split=np.array([sp for sp, _ in ks]),
             cat=np.array([SYN.index(k.split('/')[0]) for _, k in ks]), vmask=vm, pmask=pm.cpu().numpy().astype(bool))
    print(f'S4_FEAT {s} train {len(tr)} · test {len(ks) - len(tr)} · 유효 화소 {int(vm.sum())} · 유효 패치 {int(pm.sum().item())}', flush=True)
print('S4_FEAT_DONE', flush=True)
