# V-4 1단계 (11-24, Pro6000 GPU 1): TRELLIS 형상 단계(sparse structure flow, 이미지판 L)를 우리 데이터로 미세조정 — Variational을 prior의 조건으로
#  meshgen_tools venv, 실행 위치 /home/oem/jhj/meshgen_tools. 설계 근거 `.보고 자료/261124_결과모음/V-4_V를_형상prior조건으로.md` 0단계 절
#  encz : 정답 64³ 점유(<tgt>/voxels/<uid>.npy) → 좌표 (x, y, z) → (x, −z, y) (0단계: 위아래 = ShapeNet y, 거울상 아닌 회전)
#         → 형상 VAE 인코더 평균 → <out>/<uid>.npy [8, 16, 16, 16] fp32
#  train: 학습 범위 = 각 블록 cross-attention + 그 앞 LayerNorm(norm2)만, 나머지 고정. fp32 가중치 + bf16 계산, AdamW
#         --cond tok  : (A) 조건 = 예측 토큰 [1374, 1024] (원래와 같음)
#         --cond tokv : (B) + 블록마다 V 전용 cross-attention(LayerNorm → attention(key · value = V 특징 [390, 768] 투영)) × tanh(g), g = 0에서 시작
#                       → 학습 시작점이 (A)와 정확히 같음. 새 모듈은 --lr_new (문 g가 1e-5로는 거의 안 움직여서)
#         학습 물체 토큰 과신 대책: 토큰마다 가우스 잡음 (크기 = --tok_noise × 토큰 노름 / √1024, 매 step 새로).
#           0.36 = 피험자 1 실측 cos (train 0.828 → test 0.779)에서 √((0.828 / 0.779)² − 1)
#         손실 · t · 조건 버림 = TRELLIS ImageConditionedFlowMatchingCFGTrainer 그대로 (logitNormal(1, 1), 10 %는 토큰 · V 모두 0)
#         → <out>/ft_<step>.pt (학습한 파라미터만), <out>/train_log.csv
#  genz : 미세조정한 형상 단계로 test 물체 형상 잠재 → <out>/<uid>.npy. sampler = TRELLIS 기본(25 step · cfg 5.0 · 구간 [0.5, 1] · rescale 3), neg = 토큰 · V 모두 0, seed 42
#         이후 외형은 trellis_tools.py gen --ss_z <out> --slat_text (지금 Ours와 같은 텍스트판)
# 사용: python v4_train.py encz --tgt $TGT --out $V/zgt
#       python v4_train.py train --cond tok|tokv --data <infer_train/sub-0001_keep,infer_train/sub-0006_keep> --z $V/zgt --out $V/ft/A
#       (V-4b) --ckpt를 빼면 미세조정 없는 원래 가중치로 같은 경로 · 같은 sampler
#       python v4_train.py genz --cond tok|tokv --ckpt $V/ft/A/ft_4000.pt --data <infer_test/sub-0001_keep> --out $V/gen/A_s01/z
import os, sys, glob, json, time, argparse
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('mode', choices=['encz', 'iouz', 'train', 'genz', 'tokapply', 'adapt'])
p.add_argument('--tgt', default='/home/oem/jhj/MinD-3D++/data/shape_targets'); p.add_argument('--out', required=True)
p.add_argument('--cond', default='tok', choices=['tok', 'tokv', 'mixed']); p.add_argument('--data', default=''); p.add_argument('--z', default='')   # 12-12 G-28: mixed = <data>/mixed/<uid>.npy (Mixed Features [6, 257, 1024] → [1542, 1024])
p.add_argument('--adapter', type=int, default=0)   # 12-12 G-28: 1이면 조건 → LayerNorm → Linear(1024 → 1024, 항등 시작 · bias 0) → cross-attention, LoRA와 같이 학습(lr = --lr_new). 0 조건(조건 버림 · CFG neg)은 안 지남. 0 = 지금 동작
p.add_argument('--ema', type=float, default=0.0)   # 12-12 G-28: > 0이면 학습 파라미터 EMA(이 감쇠). 검증 · 저장 ft_/lora_ = EMA, online_ = 그대로. 0 = 지금 동작
p.add_argument('--train_list', default=''); p.add_argument('--val_list', default='')   # 12-12 G-28: uid 목록 파일로 학습 · 검증 물체를 정함 (--hold 대신). 비우면 지금 동작
p.add_argument('--resume', default='')   # 12-12 G-28: state_<step>.pt에서 이어 학습 (online · EMA · optimizer · 최저 검증)
p.add_argument('--save_best', type=int, default=0)   # 12-12 G-28: 1이면 검증마다 (EMA) 최저면 ft_best · lora_best · online_best + best.json
p.add_argument('--steps', type=int, default=4000); p.add_argument('--bs', type=int, default=8); p.add_argument('--lr', type=float, default=1e-5); p.add_argument('--lr_new', type=float, default=1e-4)
p.add_argument('--save', default='2000,4000'); p.add_argument('--tok_noise', type=float, default=0.36); p.add_argument('--p_uncond', type=float, default=0.1)
p.add_argument('--seed', type=int, default=1); p.add_argument('--ckpt', default=''); p.add_argument('--limit', type=int, default=0)   # genz: 앞 N개만 (동작 확인용)
p.add_argument('--shuffle_in_cat', type=int, default=-1)   # 12-01 G-2 대조: ≥ 0이면 학습 쌍의 GT 형상 잠재를 같은 범주의 다른 물체 것으로 바꿈(이 값이 시드, 자기 자신 제외, 피험자와 무관하게 물체마다 같은 대체). 검증 손실은 진짜 짝. -1 = 지금 그대로
p.add_argument('--ann', default='/home/oem/jhj/MinD-3D++/data/fMRI-Shape/annotations/core_train_list.txt')   # G-2: 범주(synset/uid) 목록
p.add_argument('--accum', type=int, default=1)   # 11-30 G-1: 기울기 누적 (실제 묶음 = bs × accum, 5090 32 GB에서 bs 4 × 2)
p.add_argument('--hold', type=float, default=0.0)   # 11-30 G-1: 학습 물체 중 이 비율(물체 단위, 모든 피험자 같은 물체)을 검증 손실용으로 뺌
p.add_argument('--val_max', type=int, default=200); p.add_argument('--val_by_dir', type=int, default=0)   # 12-14 G01: 검증 쌍 최대 수(0 = 전부, 기본 200 = 지금 동작) · 1이면 --data 폴더(피험자)별 검증 손실도 <out>/val_subj.csv에
p.add_argument('--val_every', type=int, default=250); p.add_argument('--grad_ckpt', type=int, default=0)   # 11-30 G-1: 블록 gradient checkpointing
p.add_argument('--lora_r', type=int, default=0); p.add_argument('--lora_alpha', type=float, default=64.0)   # 12-07 G-7 ㉮: > 0이면 cross-attention Q · V 투영에만 LoRA(B = 0에서 시작, A = kaiming), 나머지(norm2 포함) 전부 고정. 저장은 합친 to_q · to_kv 가중치(trellis_tools --ss_ft 그대로) + lora_<step>.pt. 0 = 지금 동작
p.add_argument('--mix_img', type=int, default=0)   # 12-07 G-7 ㉯: 1이면 묶음마다 절반(bs // 2)은 fMRI 토큰 ↔ GT, 나머지 절반은 따로 섞은 학습 물체의 자극 프레임 0 DINOv2 토큰(--img_tok) ↔ 그 GT. 이미지 쪽은 토큰 잡음 없음, 조건 버림은 같음. 0 = 지금 동작
p.add_argument('--tokmod', type=int, default=0); p.add_argument('--tokmod_heads', type=int, default=8)   # 12-07 G-9: > 0이면 형상 단계 전부 고정, 조건 토큰 보정 모듈(Transformer 이 층 수 · 폭 1024 · head)만 학습(lr = --lr_new). 출력 = 입력 + 모듈(입력), 마지막 Linear 0 시작. 조건 버림(0 토큰)은 모듈을 안 지남
p.add_argument('--img_tok', default='')   # 기본 <tgt>/dino (자극 프레임 0 DINOv2 = TRELLIS 원래 이미지 조건)
p.add_argument('--trellis_repo', default='/home/oem/jhj/meshgen_tools/repo/third_party/TRELLIS')
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import torch, torch.nn as nn, torch.nn.functional as F
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):   # trellis_tools.py와 같은 처리 (sm_120 FA3 오류 회피)
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
sys.path.insert(0, a.trellis_repo)
from trellis import models as TM
snaps = sorted(glob.glob(os.path.join(os.environ.get('HF_HOME', ''), 'hub', 'models--microsoft--TRELLIS-image-large', 'snapshots', '*', 'pipeline.json')))
assert snaps, 'HF 캐시에 TRELLIS-image-large 없음'
CK = os.path.join(os.path.dirname(snaps[-1]), 'ckpts'); dev = 'cuda'; NT, DV = 1374, 768
kst = lambda s: time.strftime('%H:%M', time.gmtime(s + 9 * 3600))

if a.mode == 'encz':
    enc = TM.from_pretrained(f'{CK}/ss_enc_conv3d_16l8_fp16').to(dev).eval()
    U = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{a.tgt}/voxels/*.npy')); n = 0
    for i in range(0, len(U), 32):
        ub = [u for u in U[i:i + 32] if not os.path.exists(f'{a.out}/{u}.npy')]
        if not ub: continue
        g = torch.from_numpy(np.stack([np.unpackbits(np.load(f'{a.tgt}/voxels/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64) for u in ub]).astype(np.float32)).to(dev)
        g = g.permute(0, 1, 3, 2).flip(2)                     # (x, y, z) → (x, −z, y): 새 축 1 = 옛 z 뒤집음, 새 축 2 = 옛 y (v4_probe.py tf((0,2,1), (F,T,F))와 같음)
        with torch.no_grad(): z = enc(g[:, None], sample_posterior=False)
        for u, zz in zip(ub, z): np.save(f'{a.out}/{u}.npy', zz.float().cpu().numpy()); n += 1
    print(f'ENCZ_DONE {n}개 새로 · 전체 {len(glob.glob(a.out + "/*.npy"))}', flush=True); sys.exit()

if a.mode == 'iouz':   # 11-30 G-1: 정답 잠재 → 형상 VAE 디코더 > 0 → 점유가 정답 점유(같은 축 바꿈)와 맞는지 (V-4 0단계 0.99999)
    dec = TM.from_pretrained(f'{CK}/ss_dec_conv3d_16l8_fp16').to(dev).eval(); U = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{a.out}/*.npy'))[: a.limit or 64]; I = []
    for u in U:
        g = torch.from_numpy(np.unpackbits(np.load(f'{a.tgt}/voxels/{u}.npy'))[: 64 ** 3].reshape(64, 64, 64).astype(np.float32)).to(dev)[None].permute(0, 1, 3, 2).flip(2)[0] > 0.5
        with torch.no_grad(): o = dec(torch.from_numpy(np.load(f'{a.out}/{u}.npy'))[None].float().to(dev))[0, 0] > 0
        I.append(float((g & o).sum() / max((g | o).sum(), 1)))
    print(f'IOUZ_DONE {len(I)}개 평균 {np.mean(I):.5f} · 최소 {np.min(I):.5f}', flush=True); sys.exit()

class VAdapter(nn.Module):   # 블록 출력 h에 tanh(g) · Attn(LN(h), V) 더함, g = 0이면 원래 블록과 같음
    def __init__(s, d=1024, dv=DV, heads=16):
        super().__init__(); s.norm = nn.LayerNorm(d); s.kv = nn.Linear(dv, d); s.attn = nn.MultiheadAttention(d, heads, batch_first=True); s.g = nn.Parameter(torch.zeros(1))
    def forward(s, h, v):
        kv = s.kv(v); return h + torch.tanh(s.g).to(h.dtype) * s.attn(s.norm(h), kv, kv, need_weights=False)[0].to(h.dtype)

class Wrap(nn.Module):
    def __init__(s, blk):
        super().__init__(); s.blk = blk; s.ad = VAdapter(); s.v = None
    def forward(s, h, t_emb, cond):
        h = s.blk(h, t_emb, cond); return s.ad(h, s.v) if s.v is not None else h

class LoRALin(nn.Module):   # G-7: y = base(x) + (α / r) · B(A(x)). part 'q' → to_q 출력 전체, 'v' → to_kv 출력의 뒤 절반(V, TRELLIS가 [K | V] 순서로 reshape)
    def __init__(s, base, r, alpha, part):
        super().__init__(); s.base = base; s.part = part; s.sc = alpha / r
        s.lora_A = nn.Parameter(torch.empty(r, base.in_features)); nn.init.kaiming_uniform_(s.lora_A, a=5 ** 0.5)
        s.lora_B = nn.Parameter(torch.zeros(base.out_features // (2 if part == 'v' else 1), r))
    def forward(s, x):
        y = s.base(x); d = (F.linear(F.linear(x, s.lora_A), s.lora_B) * s.sc).to(y.dtype)
        return y + (torch.cat([torch.zeros_like(d), d], -1) if s.part == 'v' else d)
    def merged(s):   # 합친 가중치 (fp32)
        w = s.base.weight.detach().float().clone(); d = (s.sc * (s.lora_B.detach().float() @ s.lora_A.detach().float())).to(w.device)
        if s.part == 'v': w[w.shape[0] // 2:] += d
        else: w += d
        return w

class TokMod(nn.Module):   # G-9: [B, 1374, 1024] → 입력 + out(LN(Transformer(입력))), out = 0에서 시작 → 학습 시작점이 얼린 생성기와 정확히 같음
    def __init__(s, L, d=1024, heads=8):
        super().__init__()
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, activation='gelu', batch_first=True, norm_first=True), L, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(d); s.out = nn.Linear(d, d); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x): return x + s.out(s.norm(s.enc(x)))

class InAdapter(nn.Module):   # G-28: 조건 → LN → Linear(항등 시작, bias 0)
    def __init__(s, d=1024):
        super().__init__(); s.norm = nn.LayerNorm(d); s.lin = nn.Linear(d, d); nn.init.eye_(s.lin.weight); nn.init.zeros_(s.lin.bias)
    def forward(s, x): return s.lin(s.norm(x))

class Flow(nn.Module):   # cond = [B, 1374 (+ 390), 1024] — tokv면 뒤 390개의 앞 768차원이 V (sampler의 neg_cond = 0이면 V도 0). G-28 mixed = [B, 1542, 1024]
    def __init__(s, fm, tokv):
        super().__init__(); s.fm = fm; s.tokv = tokv
        if tokv: fm.blocks = nn.ModuleList([Wrap(b) for b in fm.blocks])
        for k in ('resolution', 'in_channels', 'out_channels'): setattr(s, k, getattr(fm, k))
    def forward(s, x, t, cond):
        if getattr(s, 'tm', None) is not None:   # G-9: 0 토큰(조건 버림 · CFG neg)은 그대로, 나머지만 보정
            k = cond.flatten(1).abs().sum(-1) > 0
            if k.any(): cond = cond.clone(); cond[k] = s.tm(cond[k]).to(cond.dtype)
        if getattr(s, 'inad', None) is not None:   # G-28: 0 조건(조건 버림 · CFG neg)은 그대로 0, 나머지만 입력 맞춤 층
            k = cond.flatten(1).abs().sum(-1) > 0
            if k.any(): cond = cond.clone(); cond[k] = s.inad(cond[k]).to(cond.dtype)
        if s.tokv:
            v = cond[:, NT:, :DV]
            for b in s.fm.blocks: b.v = v
            return s.fm(x, t, cond[:, :NT])
        return s.fm(x, t, cond)   # tok은 1374개 그대로(종전과 같음), mixed는 1542개 전부

def build(tokv, lora_r=0):
    fm = TM.from_pretrained(f'{CK}/ss_flow_img_dit_L_16l8_fp16'); fm.convert_to_fp32(); fm.use_fp16 = False; fm.dtype = torch.float32
    if lora_r > 0:   # G-7 ㉮
        for b in fm.blocks: b.cross_attn.to_q = LoRALin(b.cross_attn.to_q, lora_r, a.lora_alpha, 'q'); b.cross_attn.to_kv = LoRALin(b.cross_attn.to_kv, lora_r, a.lora_alpha, 'v')
    m = Flow(fm, tokv)
    if a.tokmod > 0: assert not tokv and lora_r == 0; m.tm = TokMod(a.tokmod, heads=a.tokmod_heads)   # G-9
    if a.adapter: assert not tokv and lora_r > 0 and a.tokmod == 0; m.inad = InAdapter()   # G-28
    m = m.to(dev)
    for n_, q in m.named_parameters(): q.requires_grad = n_.startswith('tm.') if a.tokmod > 0 else ('lora_' in n_ or n_.startswith('inad.')) if lora_r > 0 else ('cross_attn' in n_ or 'norm2' in n_ or '.ad.' in n_)
    return m

def save_ft(m, path):   # 학습한 파라미터만. LoRA면 합친 to_q · to_kv 가중치(원래 키 이름)로 + 옆에 lora_<step>.pt
    if a.lora_r > 0:
        sd = {}
        for i, b in enumerate(m.fm.blocks):
            for nm in ('to_q', 'to_kv'): sd[f'fm.blocks.{i}.cross_attn.{nm}.weight'] = getattr(b.cross_attn, nm).merged().cpu()
        torch.save(sd, path); torch.save({n_: q.detach().cpu() for n_, q in m.named_parameters() if q.requires_grad}, os.path.join(os.path.dirname(path), 'lora_' + os.path.basename(path)[3:]))
    else: torch.save({n_: q.detach().cpu() for n_, q in m.named_parameters() if q.requires_grad}, path)

CSUB = 'mixed' if a.cond == 'mixed' else 'tokens'   # G-28
def load_cond(d, u, tokv):
    if a.cond == 'mixed': return torch.from_numpy(np.load(f'{d}/mixed/{u}.npy')).float().reshape(-1, 1024)   # G-28: [6, 257, 1024] → [1542, 1024]
    c = torch.from_numpy(np.load(f'{d}/tokens/{u}.npy')).float()
    if tokv:
        v = torch.from_numpy(np.load(f'{d}/var/{u}.npy')).float(); c = torch.cat([c, F.pad(v, (0, 1024 - v.shape[1]))], 0)
    return c

if a.mode == 'train':
    torch.manual_seed(a.seed); np.random.seed(a.seed); tokv = a.cond == 'tokv'
    D = [d for d in a.data.split(',') if d]
    items = [(d, os.path.basename(f)[:-4]) for d in D for f in sorted(glob.glob(f'{d}/{CSUB}/*.npy')) if os.path.exists(f'{a.z}/{os.path.basename(f)}')]
    if tokv: items = [(d, u) for d, u in items if os.path.exists(f'{d}/var/{u}.npy')]
    VAL = []
    if a.hold > 0:   # G-1: 물체 단위로 뺌 (seed 0, 정렬한 uid 목록에서) → 같은 물체는 어느 피험자로도 학습 안 함
        uu = sorted({u for _, u in items}); hu = set(np.random.default_rng(0).permutation(uu)[: int(round(len(uu) * a.hold))].tolist())
        VAL = [(d, u) for d, u in items if u in hu]; items = [(d, u) for d, u in items if u not in hu]
        json.dump(sorted(hu), open(f'{a.out}/val_uids.json', 'w'))
    if a.train_list or a.val_list:   # G-28: 목록 파일로 학습 · 검증 물체
        assert a.hold == 0 and a.train_list, '--train_list는 --hold 없이'
        TL = {l.strip() for l in open(a.train_list) if l.strip()}; VL = {l.strip() for l in open(a.val_list) if l.strip()} if a.val_list else set()
        assert not (TL & VL), '학습 · 검증 목록이 겹침'
        VAL = [(d, u) for d, u in items if u in VL]; items = [(d, u) for d, u in items if u in TL]
        print(f'[lists] 학습 {len(items)} (목록 {len(TL)}) · 검증 {len(VAL)} (목록 {len(VL)})', flush=True)
        assert len(items) == len(TL) * len(D) and len(VAL) == len(VL) * len(D), '목록 물체 중 조건 · 정답 파일 없는 것 있음'
    ZM = {}
    if a.shuffle_in_cat >= 0:   # G-2 대조: 범주 안 derangement (섞은 뒤 한 칸 돌림 → 자기 자신 없음)
        cat = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}
        rg = np.random.default_rng(a.shuffle_in_cat); byc = {}
        for u in sorted({u for _, u in items} | {u for _, u in VAL}): byc.setdefault(cat[u], []).append(u)
        for c_, us in byc.items():
            if len(us) < 2: continue
            q = [us[i] for i in rg.permutation(len(us))]; ZM.update({q[i]: q[(i + 1) % len(q)] for i in range(len(q))})
        assert all(k != v for k, v in ZM.items()) and all(cat[k] == cat[v] for k, v in ZM.items())
        json.dump(ZM, open(f'{a.out}/shuffle_map.json', 'w')); print(f'[shuffle] 범주 안 뒤섞기 seed {a.shuffle_in_cat} · 물체 {len(ZM)} · 범주 {len(byc)} (학습 쌍만, 검증은 진짜 짝)', flush=True)
    IMG = []
    if a.mix_img:   # G-7 ㉯: 이미지 쪽 학습 물체 = fMRI 학습 쌍에 나오는 물체(검증 물체 뺀 뒤), 물체마다 한 번
        it = a.img_tok or f'{a.tgt}/dino'; IMG = sorted({u for _, u in items if os.path.exists(f'{it}/{u}.npy')}); assert IMG, '이미지 토큰 없음'
        assert a.bs >= 2 and a.shuffle_in_cat < 0 and not tokv
    m = build(tokv, a.lora_r); m.train()
    if a.grad_ckpt:
        import torch.utils.checkpoint as _ck
        for b in m.fm.blocks:
            _f = b.forward; b.forward = (lambda f: (lambda *x, **k: _ck.checkpoint(f, *x, use_reentrant=False, **k)))(_f)
    g0 = torch.Generator().manual_seed(123); VT = [(torch.sigmoid(torch.randn(1, generator=g0) + 1.0), torch.randn(1, 8, 16, 16, 16, generator=g0)) for _ in VAL[: a.val_max or None]]
    VD = {}   # G01: 마지막 검증의 폴더별 평균
    def val_loss():   # 검증 물체 최대 200쌍 · 고정 t · 고정 노이즈 · 잡음 · 조건 버림 없음
        if not VAL: return float('nan')
        m.eval(); L = []; LD = {}
        with torch.no_grad():
            for (d, u), (t, e) in zip(VAL[: a.val_max or None], VT):
                c = load_cond(d, u, tokv)[None].to(dev); x0 = torch.from_numpy(np.load(f'{a.z}/{u}.npy'))[None].float().to(dev); t = t.to(dev); e = e.to(dev); tt = t.view(-1, 1, 1, 1, 1)
                with torch.autocast('cuda', dtype=torch.bfloat16): pr = m((1 - tt) * x0 + (1e-5 + (1 - 1e-5) * tt) * e, t * 1000, c)
                L.append(F.mse_loss(pr.float(), (1 - 1e-5) * e - x0).item()); LD.setdefault(d, []).append(L[-1])
        VD.clear(); VD.update({d: float(np.mean(v)) for d, v in LD.items()})
        m.train(); return float(np.mean(L))
    isnew = lambda n_: '.ad.' in n_ or n_.startswith('tm.') or n_.startswith('inad.')   # G-9 · G-28 모듈도 새 모듈 → --lr_new
    new = [q for n_, q in m.named_parameters() if q.requires_grad and isnew(n_)]; old = [q for n_, q in m.named_parameters() if q.requires_grad and not isnew(n_)]
    fsum = lambda: float(sum(q.detach().double().abs().sum() for n_, q in m.fm.named_parameters()))   # G-9: 형상 단계 가중치가 안 바뀌었는지
    fs0 = fsum() if a.tokmod > 0 else 0.0
    groups = [{'params': old, 'lr': a.lr}] + ([{'params': new, 'lr': a.lr_new}] if new else [])
    opt = torch.optim.AdamW(groups, weight_decay=0.0); params = old + new
    TP = [(n_, q) for n_, q in m.named_parameters() if q.requires_grad]   # G-28 EMA · 저장 대상
    EMA = {n_: q.detach().clone().float() for n_, q in TP} if a.ema > 0 else None
    def swap_ema():   # G-28: 학습 파라미터 ↔ EMA 맞바꿈 (두 번 부르면 제자리)
        with torch.no_grad():
            for n_, q in TP: tmp = q.data.clone(); q.data.copy_(EMA[n_].to(q.dtype)); EMA[n_].copy_(tmp.float())
    BEST = {'step': -1, 'val': float('inf')}; step0 = 1
    if a.resume:   # G-28: 이어 학습
        st = torch.load(a.resume, map_location='cpu', weights_only=False); sd_ = dict(TP)
        with torch.no_grad():
            for n_, v in st['online'].items(): sd_[n_].data.copy_(v.to(dev))
        if EMA is not None: EMA = {n_: v.to(dev).float() for n_, v in st['ema'].items()}
        opt.load_state_dict(st['opt']); BEST = st['best']; step0 = st['step'] + 1
        torch.set_rng_state(st['rng_cpu']); torch.cuda.set_rng_state(st['rng_cuda']); np.random.set_state(st['rng_np'])
        print(f'[resume] {a.resume} → step {step0}부터 · 최저 검증 {BEST}', flush=True)
    def save_state(step):   # G-28: 이어 학습용 (online · EMA · optimizer · rng · 최저 검증)
        torch.save({'step': step, 'online': {n_: q.detach().cpu() for n_, q in TP}, 'ema': {n_: v.cpu() for n_, v in EMA.items()} if EMA is not None else None,
                    'opt': opt.state_dict(), 'best': BEST, 'rng_cpu': torch.get_rng_state(), 'rng_cuda': torch.cuda.get_rng_state(), 'rng_np': np.random.get_state(), 'args': vars(a)}, f'{a.out}/state_{step}.pt')
    def save_tag(tag):   # G-28: ft_<tag> · lora_<tag> = EMA(있으면), online_<tag> = 그대로
        torch.save({n_: q.detach().cpu() for n_, q in TP}, f'{a.out}/online_{tag}.pt')
        if EMA is not None: swap_ema()
        save_ft(m, f'{a.out}/ft_{tag}.pt')
        if EMA is not None: swap_ema()
    print(f'[train] cond {a.cond} | LoRA r {a.lora_r} α {a.lora_alpha} | 원래 조건 섞기 {a.mix_img} (이미지 물체 {len(IMG)}) | 학습 쌍 {len(items)} (폴더 {len(D)}) | 학습 파라미터 기존 {sum(q.numel() for q in old) / 1e6:.1f}M · 새 {sum(q.numel() for q in new) / 1e6:.1f}M | bs {a.bs} × 누적 {a.accum} · step {a.steps} · 검증 쌍 {len(VAL)} · lr {a.lr} / {a.lr_new} · 토큰 잡음 {a.tok_noise} · 조건 버림 {a.p_uncond}' + (f' | 입력 맞춤 층 {a.adapter} · EMA {a.ema}' if (a.adapter or a.ema) else ''), flush=True)
    SAVE = {int(x) for x in a.save.split(',') if x}; log = open(f'{a.out}/train_log.csv', 'a')
    if not a.resume: log.write('step,loss,gate_mean_abs,sec_per_step,val_loss,max_mem_gb' + (',val_ema' if EMA is not None else '') + '\n')
    if not a.resume: v0 = val_loss(); print(f'[val] step 0 {v0:.4f}', flush=True); log.write(f'0,,,,{v0:.5f},' + (f',{v0:.5f}' if EMA is not None else '') + '\n')
    perm, pi, t0, run = np.random.permutation(len(items)), 0, time.time(), []
    ip, ii = (np.random.permutation(len(IMG)), 0) if IMG else (None, 0); nf = a.bs // 2 if IMG else a.bs
    for step in range(step0, a.steps + 1):
      opt.zero_grad(set_to_none=True)
      for _acc in range(a.accum):
        if pi + nf > len(perm): perm, pi = np.random.permutation(len(items)), 0
        bt = [items[k] for k in perm[pi:pi + nf]]; pi += nf
        c = torch.stack([load_cond(d, u, tokv) for d, u in bt]).to(dev); x0 = torch.stack([torch.from_numpy(np.load(f'{a.z}/{ZM.get(u, u)}.npy')) for d, u in bt]).float().to(dev)
        if a.tok_noise > 0: tk = c[:, :NT]; c[:, :NT] = tk + torch.randn_like(tk) * (a.tok_noise * tk.norm(dim=-1, keepdim=True) / 32.0)   # G-28: 0이면 안 건드림 (종전에도 0이면 그대로)
        if IMG:   # G-7 ㉯: 뒤 절반 = 자극 프레임 0 이미지 토큰 ↔ GT (잡음 없음)
            if ii + (a.bs - nf) > len(ip): ip, ii = np.random.permutation(len(IMG)), 0
            ub = [IMG[k] for k in ip[ii:ii + a.bs - nf]]; ii += a.bs - nf; it = a.img_tok or f'{a.tgt}/dino'
            c = torch.cat([c, torch.stack([torch.from_numpy(np.load(f'{it}/{u}.npy').astype(np.float32)) for u in ub]).to(dev)], 0)
            x0 = torch.cat([x0, torch.stack([torch.from_numpy(np.load(f'{a.z}/{u}.npy')) for u in ub]).float().to(dev)], 0); bt = bt + [(None, u) for u in ub]
        drop = torch.rand(len(bt), device=dev) < a.p_uncond; c[drop] = 0
        t = torch.sigmoid(torch.randn(len(bt), device=dev) + 1.0); e = torch.randn_like(x0); tt = t.view(-1, 1, 1, 1, 1)
        xt = (1 - tt) * x0 + (1e-5 + (1 - 1e-5) * tt) * e
        with torch.autocast('cuda', dtype=torch.bfloat16): pr = m(xt, t * 1000, c)
        loss = F.mse_loss(pr.float(), (1 - 1e-5) * e - x0)
        (loss / a.accum).backward(); run.append(loss.item())
      torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
      if EMA is not None:   # G-28
        with torch.no_grad():
            for n_, q in TP: EMA[n_].mul_(a.ema).add_(q.detach().float(), alpha=1 - a.ema)
      if True:
        if step % 50 == 0 or step == a.steps:
            sp = (time.time() - t0) / (step - step0 + 1); gm = float(np.mean([abs(float(b.ad.g)) for b in m.fm.blocks])) if tokv else 0.0
            isv = VAL and (step % a.val_every == 0 or step == a.steps)
            vl = val_loss() if isv else float('nan'); mm = torch.cuda.max_memory_allocated() / 2 ** 30; ve = float('nan')
            if isv and EMA is not None: swap_ema(); ve = val_loss(); swap_ema()
            if isv and a.val_by_dir: open(f'{a.out}/val_subj.csv', 'a').write(''.join(f'{step},{d},{v:.5f}\n' for d, v in VD.items()))   # G01: EMA(있으면) 검증의 폴더별 값
            log.write(f'{step},{np.mean(run):.5f},{gm:.5f},{sp:.3f},{vl:.5f},{mm:.1f}' + (f',{ve:.5f}' if EMA is not None else '') + '\n'); log.flush()
            print(f'[train {a.cond}] step {step}/{a.steps} loss {np.mean(run):.4f} val {vl:.4f}' + (f' val_ema {ve:.4f}' if EMA is not None else '') + f' |g| {gm:.4f} {sp:.2f}s/step 메모리 {mm:.1f} GB 끝 {kst(time.time() + sp * (a.steps - step))} KST', flush=True); run = []
            vb = ve if EMA is not None else vl
            if a.save_best and isv and vb < BEST['val']:   # G-28: 검증 최저 체크포인트
                BEST = {'step': step, 'val': vb}; save_tag('best'); json.dump(BEST, open(f'{a.out}/best.json', 'w')); print(f'최저 검증 갱신 step {step} {vb:.5f} → ft_best', flush=True)
        if step in SAVE:
            if a.ema > 0 or a.save_best or a.resume: save_tag(step); save_state(step); print('저장', f'{a.out}/ft_{step}.pt · state_{step}.pt', flush=True)   # G-28
            else: save_ft(m, f'{a.out}/ft_{step}.pt'); print('저장', f'{a.out}/ft_{step}.pt', flush=True)
    if a.tokmod > 0: fs1 = fsum(); print(f'[G-9] 형상 단계 가중치 절댓값 합 시작 {fs0:.6f} → 끝 {fs1:.6f} ({"같음" if fs0 == fs1 else "다름!"})', flush=True)
    print('TRAIN_DONE', flush=True); sys.exit()

if a.mode == 'tokapply':   # G-9: 학습한 보정 모듈로 토큰 바꿈 → <out>/tokens/<uid>.npy (fp16, 학습과 같은 bf16 계산). 이후 얼린 생성기로 trellis_tools.py gen --pred <out>
    sd = torch.load(a.ckpt, map_location='cpu'); tm = TokMod(a.tokmod, heads=a.tokmod_heads); tm.load_state_dict({k[3:]: v for k, v in sd.items() if k.startswith('tm.')}); tm = tm.to(dev).eval()
    os.makedirs(f'{a.out}/tokens', exist_ok=True); U = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{a.data}/tokens/*.npy')); R = []
    for u in U:
        c = torch.from_numpy(np.load(f'{a.data}/tokens/{u}.npy')).float().to(dev)[None]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): o = tm(c).float()
        R.append(float((o - c).norm() / c.norm())); np.save(f'{a.out}/tokens/{u}.npy', o[0].half().cpu().numpy())
    print(f'TOKAPPLY_DONE {len(U)}개 · {a.ckpt} · 토큰 상대 변화 평균 {np.mean(R):.4f} · 최대 {np.max(R):.4f}', flush=True); sys.exit()

if a.mode == 'adapt':   # G-28: 학습한 입력 맞춤 층(lora_<tag>.pt 안 inad.*)을 Mixed Features에 미리 씌움 → <out>/<uid>.npy [1542, 1024] fp16 (학습과 같은 bf16 계산). 이후 trellis_tools.py gen --pred <out> --ss_ft ft_<tag>.pt (neg = 0 조건, 학습 때 조건 버림과 같음)
    sd = torch.load(a.ckpt, map_location='cpu'); ad = InAdapter(); ad.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith('inad.')}); ad = ad.to(dev).eval()
    os.makedirs(a.out, exist_ok=True); U = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{a.data}/mixed/*.npy')); R = []
    for u in U:
        c = torch.from_numpy(np.load(f'{a.data}/mixed/{u}.npy')).float().reshape(-1, 1024).to(dev)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): o = ad(c).float()
        R.append(float(o.norm(dim=-1).mean())); np.save(f'{a.out}/{u}.npy', o.half().cpu().numpy())
    print(f'ADAPT_DONE {len(U)}개 · {a.ckpt} · 출력 토큰 노름 평균 {np.mean(R):.3f}', flush=True); sys.exit()

if a.mode == 'genz':
    tokv = a.cond == 'tokv'; m = build(tokv).eval()
    if a.ckpt:   # --ckpt 없으면 원래 TRELLIS 형상 단계 그대로 (V-4b 0 step 대조행, --cond tok만)
        sd = torch.load(a.ckpt, map_location='cpu'); miss = [n_ for n_, q in m.named_parameters() if q.requires_grad and n_ not in sd]
        assert not miss, f'체크포인트에 없는 파라미터 {miss[:3]}'
        m.load_state_dict(sd, strict=False)
    else: assert not tokv, '0 step은 --cond tok만 (V 어댑터는 학습 전 문이 0이라 tok와 같음)'
    from trellis.pipelines import samplers
    SJ = json.load(open(snaps[-1]))['args']['sparse_structure_sampler']; smp = getattr(samplers, SJ['name'])(**SJ['args']); sp = SJ['params']
    U = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{a.data}/tokens/*.npy'))[: a.limit or None]; n = 0
    for u in U:
        if os.path.exists(f'{a.out}/{u}.npy'): continue
        c = load_cond(a.data, u, tokv).to(dev)[None]
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            torch.manual_seed(42); noise = torch.randn(1, 8, 16, 16, 16, device=dev)
            z = smp.sample(m, noise, cond=c, neg_cond=torch.zeros_like(c), **sp, verbose=False).samples
        np.save(f'{a.out}/{u}.npy', z[0].float().cpu().numpy()); n += 1
    print(f'GENZ_DONE {n}개 · {a.ckpt} · {a.data}', flush=True)
