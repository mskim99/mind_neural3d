# PRISM 모델 — 박사님 구조도의 분리부를 구현 (11-02 첫 구현, 11-06 박사님 새 구조도 반영). 재구성은 Tri-plane 대신 TRELLIS
#  fMRI 6프레임 → MinD-3D++ fMRI ViT(고정, 피험자별, 프레임마다 공간) → Temporal Stem(학습, 프레임 축) → SV Encoder(학습) → Mixed Features
#    → 채널 분할 S 384 / V 384 / P 256 (학습 파라미터 없음, 11-05 학습 직교 P 뺌)
#      Semantic    : 패치 토큰 → CLIP Projection(→ 1024, L_sem) → 16×16 격자 → Down Stage → ConvNeXt Block×2 → Res Encoder → Semantic Features
#      Variational : 프레임마다 [CLS; 패치 평균] → Scale · Ratio(3D 크기 비율) head (MLP×3 → LayerNorm → Linear) → Aggregate → Variational Features
#      Perceptive  : Token Pooling → Subject Projector (Linear-BN-GELU) → FiLM γ, β (+ 피험자 분류 보조)
#    → 재구성: Ⓒ[Semantic ; Variational] (+ type · frame emb.) → FiLM ⊙(1+γ)+β → Transformer Decoder(learned query 1374, Cross-Attention K·V) → TRELLIS 조건 토큰 [1374, 1024]
#  옵션 (기본값 = 11-06 구조도, train_prism.py 기본값과 같음). 이전 값은 기준선 prism_nop_feat · prism_nop_value를 읽고 다시 학습하려고 남김
#    arch      'fig' Temporal Stem = LN → + Frame Emb. → DWConv1D → GELU → Linear (잔차 없음), SV Encoder = ResMLP → LN → Linear → GELU → Linear
#              'res' 이전: Frame Emb. 먼저 더함 → Stem(잔차, 0 초기화) → ResMLP×2
#    sem_clip  'front' CLIP Projection이 Down Stage 앞 경로 안 / 'back' 이전: Res Encoder 뒤 곁가지(토큰 평균 → CLIP Projection)
#    var_heads 'sr' Scale(영상 scale, 프레임마다) + Ratio(64³ 복셀의 축별 범위, 물체마다, sigmoid) / 'csr' 이전: Center · Scale · Rotate
#    var_mode  'feat' head의 LayerNorm 특징 → Aggregate / 'value' head가 낸 값 → MLP 임베딩 (11-06 비교 결과 feat 권고)
#  피험자: ViT · Semantic · Variational은 피험자별(자기 데이터로만 학습), Temporal Stem · SV Encoder · Perceptive(FiLM) · 디코더는 공유
#  읽는 체크포인트: per_subject 1 · temporal 1 · P 없음 (c7ae1f8 이후). P가 있던 이전 체크포인트(prism_shape_ps7 등)는 못 읽음 (지표는 이미 있음)
#  11-11 P = 버리는 나머지 (사용자 제안, `.보고 자료/261112_9차보고/PRISM_분리/P나머지_설계.md`): film 0(디코더에 P 안 넣음) + 피험자 간 일치 손실 + remainder(P가 나머지 복원)
#  11-12 과적합 대책 (`.보고 자료/261112_9차보고/PRISM_개선/성능개선_가설·계획.md`, 사용자 승인): dropout p(Mixed Features · 디코더 입력 · 디코더 안),
#    lin_path(Semantic 안 원 신호 선형 경로: 프레임 평균 fMRI 65536픽셀 → Linear → 1024, 피험자별, 0 초기화, CLIP Projection 출력의 모든 패치 토큰에 더함)
#  11-13 새 구조 (사용자 승인, 피드백: patch = 뇌 조각이라 patch마다 CLIP은 의미 없음 · 256 + 6을 한 줄로 붙이면 6개에 쏠림 · 세부를 잡는 경로 없음):
#    mem 'branch'  Semantic    = S 채널 patch 256개(프레임 평균) → attention pooling(피험자별, 가중치 = out['sem_attn'] [B, 256] → 뇌 지도) → CLIP Projection → 벡터 1개 (L_sem을 이 벡터에 직접)
#                               (+ lin_path · vit_lin 선형 경로는 이 벡터에 더함) → Linear → Semantic 토큰 1개. Down Stage · ConvNeXt · Res Encoder는 안 씀
#                  Variational = 기존 head 토큰 T개(모양 정답 손실 그대로) + patch 토큰 T × 256개 (V 채널 → MLP, + 프레임 embedding + patch 위치 embedding)
#                  디코더      = 갈래별 cross-attention (층마다 Semantic용 · Variational용 따로, 결과를 더함 — IP-Adapter decoupled cross-attention 방식). 두 갈래가 한 softmax에서 경쟁하지 않음
#        'cat'     이전: [Semantic 256 ; Variational T]를 한 줄로 이어 붙여 cross-attention 하나
#    sv_enc 0      SV Encoder를 뺌 (Temporal Stem 출력을 바로 채널 분할) — 넣고 / 빼고 비교용
#    v_center 1    (branch만) patch 토큰을 "patch별 프레임 평균 256개 + 프레임별 변화량 T × 256개"로 나눠 줌 (변화량 = 값 − 프레임 평균, 따로 MLP)
#    v_pool k      (branch만) patch 토큰을 이웃 k×k끼리 평균 — 2면 프레임당 64개 (T × 64 = 384개)
#  구조도에 없어 정한 것: ConvNeXt 블록 수 2 · 채널 512, head 은닉 256, SV Encoder 뒤 MLP 은닉 1024, Perceptive 입력 방식 FiLM
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResMLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.n = nn.LayerNorm(d); self.f1 = nn.Linear(d, h); self.f2 = nn.Linear(h, d)
    def forward(self, x):
        return x + self.f2(F.gelu(self.f1(self.n(x))))


def rot6d_to_matrix(x):
    """[..., 6] → 회전 행렬 [..., 3, 3] (Zhou et al. 2019, 앞 두 열을 Gram-Schmidt)."""
    a1, a2 = x[..., :3], x[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], dim=-1)


class LN2d(nn.Module):
    """채널 LayerNorm ([B, C, H, W])."""
    def __init__(self, c):
        super().__init__(); self.n = nn.LayerNorm(c)
    def forward(self, x):
        return self.n(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    """구조도 ConvNeXt Block: SimConv(깊이별 7×7) → LayerNorm → FFN(4배, GELU) + 잔차."""
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c); self.n = nn.LayerNorm(c)
        self.f1 = nn.Linear(c, 4 * c); self.f2 = nn.Linear(4 * c, c)
    def forward(self, x):
        h = self.n(self.dw(x).permute(0, 2, 3, 1))
        return x + self.f2(F.gelu(self.f1(h))).permute(0, 3, 1, 2)


class SemanticEncoder(nn.Module):
    """구조도 Semantic: Down Stage(16×16 → 8×8) → ConvNeXt Block × N → Residual Encoder(8×8 → 16×16, 입력 잔차)."""
    def __init__(self, cin, c=512, n_blocks=2, cout=768):
        super().__init__()
        self.down = nn.Sequential(nn.Conv2d(cin, c, 2, stride=2), LN2d(c))
        self.blocks = nn.Sequential(*[ConvNeXtBlock(c) for _ in range(n_blocks)])
        self.up = nn.Sequential(nn.ConvTranspose2d(c, cout, 2, stride=2), LN2d(cout))
        self.skip = nn.Conv2d(cin, cout, 1)
    def forward(self, x):                                   # [B, cin, 16, 16] → [B, cout, 16, 16]
        return self.up(self.blocks(self.down(x))) + self.skip(x)


class GradReverse(torch.autograd.Function):
    """GRL (Ganin & Lempitsky 2015): 앞으로는 그대로, 뒤로는 기울기 × (−λ). 붙은 분류기는 맞히려 하고 앞단은 못 맞히게 학습됨."""
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class ResFFN(nn.Module):
    """11-30 S-1: 벡터용 잔차 블록 x ← x + FFN(LayerNorm(x)), FFN = Linear(d → h) · GELU · Linear(h → d), 마지막 Linear 0 초기화 (시작은 블록이 없는 것과 같음)."""
    def __init__(self, d=1024, h=2048):
        super().__init__(); self.ln = nn.LayerNorm(d); self.fc1 = nn.Linear(d, h); self.fc2 = nn.Linear(h, d)
        nn.init.zeros_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)
    def forward(self, x): return x + self.fc2(F.gelu(self.fc1(self.ln(x))))


class AppHead(nn.Module):
    """11-28 F-1 Statistic Regressor (V-10 Appearance Head를 모델 안에): Mixed Features 프레임 평균 [B, 257, d] → 질감 통계 PCA 주성분 2개.
    Linear Readout(토큰마다 Linear(d → r) → 펴서 Linear → 2, 비선형 없음) + Residual Refiner(토큰 평균 → MLP×3 → LayerNorm → Linear → 2). 두 출력층 0 초기화.
    V-10(고정 모델 위 head)은 펼친 263k에 바로 Linear를 걸었지만, 함께 학습하며 Adam 보폭이 커지는 것을 피하려고 토큰마다 r차원으로 줄인 뒤 펼침."""
    def __init__(self, d=1024, r=8, n_tok=257, h=256):
        super().__init__()
        self.n = nn.LayerNorm(d); self.red = nn.Linear(d, r); self.lin = nn.Linear(n_tok * r, 2)
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.LayerNorm(h), nn.Linear(h, 2))
        for m in (self.lin, self.mlp[-1]): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, x):
        x = self.n(x); return self.lin(self.red(x).flatten(1)) + self.mlp(x.mean(1))


class PoseHead(nn.Module):
    """구조도 Variational head (Scale · Ratio, 이전 Center · Rotate): MLP×3 → LayerNorm → Linear (+ 활성은 밖에서). 특징(LayerNorm 출력)도 돌려줌."""
    def __init__(self, d, k, h=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
        self.n = nn.LayerNorm(h); self.out = nn.Linear(h, k)
    def forward(self, x):
        f = self.n(self.mlp(x)); return self.out(f), f


class BranchDecoderLayer(nn.Module):
    """11-13 갈래별 cross-attention 디코더 층 (norm_first): self-attention → [Semantic cross-attention + Variational cross-attention] → FFN.
    두 cross-attention은 같은 입력에서 따로 계산해 더함 (IP-Adapter decoupled cross-attention 방식)."""
    def __init__(self, d, nh, ff, dropout=0.0, use_v=True):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, nh, dropout=dropout, batch_first=True)
        self.ca_s = nn.MultiheadAttention(d, nh, dropout=dropout, batch_first=True)
        if use_v: self.ca_v = nn.MultiheadAttention(d, nh, dropout=dropout, batch_first=True)   # 12-01 S-2: use_v False면 Variational cross-attention 없음 (메모리 = Semantic만)
        self.n1 = nn.LayerNorm(d); self.n2 = nn.LayerNorm(d); self.n3 = nn.LayerNorm(d)
        self.f1 = nn.Linear(d, ff); self.f2 = nn.Linear(ff, d); self.do = nn.Dropout(dropout)
    def forward(self, x, ms, mv, vb=None):                                      # x [B, Q, d], ms [B, 1, d], mv [B, M, d], vb [B, M] V 토큰별 점수 더하기 (11-20 영역 가중, 없으면 이전과 같음)
        h = self.n1(x); x = x + self.do(self.sa(h, h, h, need_weights=False)[0])
        mask = None
        if vb is not None:
            nh = self.ca_v.num_heads; mask = vb.to(h.dtype)[:, None, :].expand(-1, h.shape[1], -1).repeat_interleave(nh, 0)   # [B·heads, Q, M]
        h = self.n2(x); x = x + self.do(self.ca_s(h, ms, ms, need_weights=False)[0])
        if mv is not None: x = x + self.do(self.ca_v(h, mv, mv, attn_mask=mask, need_weights=False)[0])
        return x + self.do(self.f2(self.do(F.gelu(self.f1(self.n3(x))))))


class TemporalStem(nn.Module):
    """[B, T, N, D] → 같은 크기. 패치 위치(N)·채널(D)마다 따로 프레임 축(T) 1D conv (박사님 EEG TemporalStem의 fMRI판), 잔차."""
    def __init__(self, d, k=3):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.out = nn.Linear(d, d); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
    def forward(self, x):
        B, T, N, D = x.shape
        h = self.n(x).permute(0, 2, 3, 1).reshape(B * N, D, T)                  # 패치 위치마다 [D, T]
        h = F.gelu(self.conv(h)).reshape(B, N, D, T).permute(0, 3, 1, 2)        # [B, T, N, D]
        return x + self.out(h)


class TemporalStemFig(nn.Module):
    """11-06 구조도 Temporal Stem: LayerNorm → + Frame Emb. → DWConv1D(프레임 축, 패치 위치·채널마다) → GELU → Linear. 잔차 없음."""
    def __init__(self, d, k=3):
        super().__init__()
        self.n = nn.LayerNorm(d)
        self.conv = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.out = nn.Linear(d, d)
    def forward(self, x, femb):                                                 # x [B, T, N, D], femb [B, T, D]
        B, T, N, D = x.shape
        h = (self.n(x) + femb[:, :, None, :]).permute(0, 2, 3, 1).reshape(B * N, D, T)
        h = F.gelu(self.conv(h)).reshape(B, N, D, T).permute(0, 3, 1, 2)
        return self.out(h)


def _route(mods, idx, x):
    """샘플마다 자기 피험자 모듈로 보냄. mods: 모듈 리스트, idx: [B] 피험자 번호. 출력이 튜플이어도 됨."""
    if len(mods) == 1:
        return mods[0](x)
    outs, order = [], []
    for s in idx.unique().tolist():
        m = (idx == s).nonzero(as_tuple=True)[0]; order.append(m); outs.append(mods[s](x[m]))
    order = torch.cat(order); inv = torch.empty_like(order); inv[order] = torch.arange(len(order), device=order.device)
    if isinstance(outs[0], tuple):
        return tuple(torch.cat([o[t] for o in outs])[inv] for t in range(len(outs[0])))
    return torch.cat(outs)[inv]


class RegionCalib(nn.Module):
    """11-17 추가 논문 Perceptive 개선안: 피험자 · 뇌 영역별 입력 보정. 같은 정보라도 피험자마다 반응하는 영역 · 세기가 다르므로,
    fMRI 평면 지도(256²)의 영역 r(HCP-MMP, assets/mmp_256_regions.npy, 0 = 영역 없음)마다 피험자 s의 gain · offset: x' = (x · (1 + g[s, r]) + b[s, r]) · (x ≠ 0).
    0 초기화 → 처음엔 보정 없음. 1단계(train_calib.py)에서 같은 물체 · 다른 피험자의 ViT 특징이 가까워지게 이것만 학습, 2단계에서는 고정.
    11-18 크기 묶기 (진단: 묶지 않으면 입력이 2배 넘게 바뀌어 고정 ViT 특징의 범주 정보가 절반 이하로 줆):
      bound > 0 → gain · offset = bound · tanh(값 / bound) (|·| < bound), renorm → 보정 뒤 프레임마다 0 아닌 픽셀 기준 z-score를 다시 함 (in_norm과 같은 식)"""
    def __init__(self, n_subjects, lab=None, bound=0.0, renorm=False):
        super().__init__(); self.bound = float(bound); self.renorm = bool(renorm)
        if lab is None:
            import os, numpy as np
            lab = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'mmp_256_regions.npy'))
        lab = torch.as_tensor(lab).long(); self.register_buffer('lab', lab); R = int(lab.max()) + 1
        self.g = nn.Parameter(torch.zeros(n_subjects, R)); self.b = nn.Parameter(torch.zeros(n_subjects, R))

    def forward(self, x, subj):                                                  # x [B, T, 256, 256], subj [B]
        g, b = (self.bound * torch.tanh(self.g / self.bound), self.bound * torch.tanh(self.b / self.bound)) if self.bound > 0 else (self.g, self.b)
        m = (x != 0).to(x.dtype); G = g[subj][:, self.lab]; Bo = b[subj][:, self.lab]   # [B, 256, 256]
        x = (x * (1 + G[:, None].to(x.dtype)) + Bo[:, None].to(x.dtype)) * m
        if self.renorm:
            n = m.sum((2, 3), keepdim=True).clamp_min(1); mu = (x * m).sum((2, 3), keepdim=True) / n
            sd = (((x - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6; x = (x - mu) / sd * m
        return x


class RegionWeight(nn.Module):
    """11-20 (b) 피험자 간 공통 영역을 더 보고, 아닌 영역은 덜 보게 — Semantic · Variational이 "어디를 볼지"만 영역 단위로 조절 (입력 값은 안 바꿈, 영역을 버리지 않음).
    영역 r(HCP-MMP, assets/mmp_256_regions.npy, 0 = 영역 없음)의 가중 w[k, r] = sigmoid(a[r] + d[k, r]): a = 피험자 공통, d = 피험자별 조정(0 초기화, 학습 스크립트가 L2로 묶음).
    S용 · V용을 따로 둠. a 초기값 = 공통성 사전값(prep_region_prior.py: train 물체만으로 잰 범주 단위 피험자 간 상관, 영역 평균)을 [w_lo, w_hi]로 옮긴 것. 사전값이 없으면 0(모두 같은 가중 → 기준 모델과 같음).
    patch 가중 = 그 16×16 patch 안 픽셀의 영역 구성비 × w (patch마다 평균). 쓰는 곳: Semantic attention pooling 점수에 + log, Variational head 입력의 patch 평균을 가중 평균으로,
    Variational patch 토큰에 디코더 cross-attention 점수 + log(가중 / patch 평균)."""
    def __init__(self, n_subjects, prior=None, w_lo=0.1, w_hi=0.9):
        super().__init__()
        import os, numpy as np
        lab = torch.as_tensor(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets', 'mmp_256_regions.npy'))).long(); R = int(lab.max()) + 1
        A = F.one_hot(lab.view(16, 16, 16, 16).permute(0, 2, 1, 3).reshape(256, 256), R).float().mean(1)   # [patch 256, R] patch 안 영역 구성비 (patch = ViT 16×16 격자 순서)
        self.register_buffer('A', A)
        a0 = torch.zeros(R)
        if prior is not None:                                                    # 사전값 [R] (NaN = 정보 없음 → 가운데) → 0~1로 → w 초기 [w_lo, w_hi] → logit
            p_ = torch.as_tensor(prior).float(); ok = torch.isfinite(p_)
            q = torch.full_like(p_, 0.5); lo, hi = p_[ok].min(), p_[ok].max(); q[ok] = (p_[ok] - lo) / (hi - lo).clamp_min(1e-8)
            w0 = w_lo + (w_hi - w_lo) * q; a0 = torch.log(w0 / (1 - w0))
        self.register_buffer('a_init', a0.clone())
        self.a_s = nn.Parameter(a0.clone()); self.a_v = nn.Parameter(a0.clone())
        self.d_s = nn.Parameter(torch.zeros(n_subjects, R)); self.d_v = nn.Parameter(torch.zeros(n_subjects, R))

    def region(self, which, subj):                                              # [B, R] 영역 가중 0~1
        a, d = (self.a_s, self.d_s) if which == 's' else (self.a_v, self.d_v)
        return torch.sigmoid(a[None] + d[subj])

    def patch(self, which, subj):                                               # [B, 256] patch 가중
        return self.region(which, subj) @ self.A.t()

    def reg(self):                                                              # 피험자별 조정 크기 (L2)
        return (self.d_s ** 2).mean() + (self.d_v ** 2).mean()


class Prism(nn.Module):
    """encoder: 피험자별 fMRI ViT 리스트 (n_subjects개, 고정). ViT · Semantic · Variational은 피험자마다 따로 (각자 자기 피험자 데이터로만 학습).
    공유: Temporal Stem · SV Encoder · Perceptive(Subject Projector · 피험자 분류 · FiLM) · Transformer Decoder."""
    def __init__(self, encoder, n_classes, n_subjects, d=1024, splits=(384, 384, 256), dc=768, n_query=1374, dec_layers=2, n_frames=10,
                 sem_ch=512, sem_blocks=2, head_dim=256, var_mode='feat', arch='res', sem_clip='back', var_heads='csr', vdim=0, grl_v=False, img_head=False, film=True, remainder=False, dropout=0.0, lin_path=False, in_norm=False, feat_norm=False, vit_lin=0, mem='cat', sv_enc=True, v_center=False, v_pool=1, sem_loc=0, v_res=0, calib=False, shared_sv=False, calib_bound=0.0, calib_renorm=False, oracle_sil=False, sil_tmpl=False, lin_norm=False, csr_drop='', no_frame_emb=False, region_w=False, region_prior=None, rw_range=(0.1, 0.9), comp_sel=False, bank=0, bank_c=32, bank_lam=0.9, app_head=False, bank_temp=False, bank_in='perc', bank_in_dim=1152, app_in='all', sem_pool='attn', sem_block=0, v_patch=True, n_views=1, match_in='bank', match_in_dim=768, match_c=256, bri_head=False, g16_aux=False, g16v=''):
        super().__init__()
        assert mem in ('cat', 'branch'); self.mem = mem; self.v_center = bool(v_center) and mem == 'branch'   # 11-13 새 구조 (맨 위 설명)
        assert mem == 'cat' or sem_clip == 'front', 'mem branch는 sem_clip front에서만'
        self.feat_norm = feat_norm                                          # 11-12: 인코더 출력을 피험자 · 위치 · 차원별 train 평균 · 표준편차로 표준화 (값은 학습 스크립트가 채움, 체크포인트에 저장)
        self.lin_norm = bool(lin_norm)                                      # 11-19 C-1: lin_path 입력을 in_norm과 같은 식으로 정규화 (diag_cls.py 선형 천장과 같은 입력)
        self.in_norm = in_norm                                              # 11-12: 인코더 입력을 프레임마다 0 아닌 픽셀 기준 z-score (UKB 사전학습 인코더용, 판정용 임시)
        self.drop = nn.Dropout(dropout)                                     # 11-12: 0이면 아무 일도 안 함 (이전 체크포인트와 같음)
        self.use_film = film                                                # False: ablation — Perceptive FiLM 보정 끔 (모듈은 남기되 안 씀)
        assert sum(splits) == d
        encs = list(encoder) if isinstance(encoder, (list, tuple, nn.ModuleList)) else [encoder]   # 같은 모듈을 여러 번 넣으면 피험자 공통 인코더 (가중치 하나)
        self.encoders = nn.ModuleList([e.requires_grad_(False).eval() for e in encs])   # MinD-3D++ fMRI ViT (패치 16, 256×256 → 16×16 + CLS), 고정
        self.enc_grad = False                                          # True: 입력까지 기울기 (성분 지도용)
        K = n_subjects
        Ks = 1 if shared_sv else K                                          # 11-17 Perceptive 개선안 2단계: Semantic · Variational을 피험자 공통 한 벌로 (보정은 RegionCalib가 맡음)
        self.shared_sv = bool(shared_sv)
        if calib: self.calib = RegionCalib(K, bound=calib_bound, renorm=calib_renorm)
        if region_w:                                                       # 11-20 (b): 공통 영역 가중 (RegionWeight), 새 구조(branch)에서만
            assert mem == 'branch', 'region_w는 --mem branch에서만'
            self.rw = RegionWeight(K, prior=region_prior, w_lo=rw_range[0], w_hi=rw_range[1])
        assert len(encs) == K, f'피험자 {K}명인데 ViT {len(encs)}개'
        self.splits = splits
        if feat_norm:
            self.register_buffer('feat_mu', torch.zeros(K, 257, d)); self.register_buffer('feat_sd', torch.ones(K, 257, d))
        ds, dv, dp = splits
        self.comp_sel = bool(comp_sel)
        self.app_head = bool(app_head)
        self.bri_head = bool(bri_head)
        self.g16_aux = bool(g16_aux)
        self.g16v_mode = g16v
        if g16v:   # 12-08 G-16d · e: 고정 ViT 특징 → 조건 토큰 머리 입력 (3갈래 밖 갈래 아님, query에 더함)
            assert mem == 'branch', 'G-16d · e는 mem branch(디코더 query)에서만'
            self.register_buffer('g16v_mu', torch.zeros(K, 1024)); self.register_buffer('g16v_sd', torch.ones(K, 1024))
            self.g16v = nn.Sequential(nn.Linear(1024, dc), nn.LayerNorm(dc)); self.g16v_gate = nn.Parameter(torch.zeros(dc)); self.g16v_logT = nn.Parameter(torch.tensor(-2.659))
            if g16v == 'd': self.g16v_head = nn.Sequential(nn.Linear(dc, 1024), nn.GELU(), nn.Linear(1024, 1024))
            else:
                self.g16v_pq = nn.Linear(dc, 256); self.g16v_pg = nn.Linear(1024, 256); self.g16v_cls = nn.Parameter(torch.zeros(1, 1, 256)); self.g16v_typ = nn.Parameter(torch.randn(2, 256) * 0.02)
                self.g16v_match = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 512, 0.1, batch_first=True, norm_first=True), 2); self.g16v_out = nn.Linear(256, 1)
        if self.g16_aux: self.g16 = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, 1024)); self.g16_logT = nn.Parameter(torch.tensor(-2.659))   # 12-08 G-16: Mixed 풀링 → Uni3D 3D 형상 임베딩 (학습 보조, 추론에 안 씀), τ 처음 0.07
        if self.bri_head: self.bri = nn.Linear(768, 1)   # 12-08 A-19: Semantic 안 밝기 머리 (sem_vec 768 → 표준화한 GT 밝기 1)
        self.app_in = app_in   # 11-29 F-3: 'all' = Mixed 1024 전체(F-1) · 'v' = Variational 갈래 [384:768]만
        if self.app_head: self.app = nn.ModuleList([AppHead(d if app_in == 'all' else splits[1]) for _ in range(K)])   # 11-28 F-1: 피험자별 Statistic Regressor (질감 PC1 · PC2)
        if self.comp_sel:                                                   # 11-28 M-1 Component Selector: 갈래마다 채널 gate g_b = sigmoid(w_b) (처음 0.5) → Linear_b(g_b ⊙ Mixed) → 원래 폭 (자르기 대신)
            self.sel_w = nn.Parameter(torch.zeros(3, d)); self.sel_lin = nn.ModuleList([nn.Linear(d, w) for w in splits])
        assert arch in ('res', 'fig'); self.arch = arch
        self.frame_emb = nn.Embedding(n_frames, d)
        if arch == 'fig':                                                   # 11-06 구조도
            self.temporal = TemporalStemFig(d)
            self.shared = nn.Sequential(ResMLP(d, 2 * d), nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        else:                                                               # 이전 구현
            self.temporal = TemporalStem(d)                                 # Spatio-Temporal의 시간 부분
            self.shared = nn.Sequential(ResMLP(d, 2 * d), ResMLP(d, 2 * d))   # Semantic-Variation Encoder
        if not sv_enc: self.shared = nn.Identity()                          # 11-13: SV Encoder 빼기 (Temporal Stem 출력을 바로 채널 분할)
        # Semantic (피험자별 K벌)
        assert sem_clip in ('back', 'front'); self.sem_clip = sem_clip
        if mem == 'branch':                                                 # 11-13: attention pooling → CLIP Projection → 벡터 1개 → 토큰 1개
            assert sem_pool in ('attn', 'mean'); self.sem_pool_mode = sem_pool   # 11-30 F-4: 'mean' = 파라미터 없는 패치 평균 (attention pooling 대신)
            if sem_pool == 'attn': self.sem_pool = nn.ModuleList([nn.Sequential(nn.LayerNorm(ds), nn.Linear(ds, 1)) for _ in range(Ks)])   # patch마다 점수 → softmax = 어느 뇌 조각을 볼지
            else: assert not region_w, 'sem_pool mean은 region_w 없이만'
            self.sem_clip_proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(ds), nn.Linear(ds, 1024), nn.GELU(), nn.Linear(1024, 1024)) for _ in range(Ks)])
            self.sem_tok = nn.ModuleList([nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, dc)) for _ in range(Ks)])
            if sem_block: self.sem_blk = nn.ModuleList([nn.Sequential(*[ResFFN(1024, 2048) for _ in range(int(sem_block))]) for _ in range(Ks)])   # 11-30 S-1: (+) 뒤 잔차 블록 × N → sem_tok(Res Encoder 자리). L_sem은 블록 앞 벡터 그대로
        elif sem_clip == 'front':                                           # CLIP Projection이 경로 안 (Down Stage 앞)
            self.sem_clip_proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(ds), nn.Linear(ds, 1024), nn.GELU(), nn.Linear(1024, 1024)) for _ in range(Ks)])
            self.sem_enc = nn.ModuleList([SemanticEncoder(1024, sem_ch, sem_blocks, dc) for _ in range(Ks)])
        else:
            self.sem_enc = nn.ModuleList([SemanticEncoder(ds, sem_ch, sem_blocks, dc) for _ in range(Ks)])
            self.sem_proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(dc), nn.Linear(dc, 1024), nn.GELU(), nn.Linear(1024, 1024)) for _ in range(Ks)])   # 학습 감독용
        if lin_path:                                                        # 11-12: Semantic 안 원 신호 선형 경로 (피험자별, 0 초기화 → 처음엔 기준과 같음)
            assert sem_clip == 'front', 'lin_path는 sem_clip front에서만'
            self.sem_lin = nn.ModuleList([nn.Linear(256 * 256, 1024) for _ in range(Ks)])
            for m in self.sem_lin: nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        if vit_lin:                                                         # 11-12: Semantic 안 ViT 출력 선형 읽기 (위치 유지, 피험자별): 패치마다 Linear(d → r) → 256 × r 펴서 Linear → 1024, 비선형 없음, 0 초기화
            assert sem_clip == 'front', 'vit_lin은 sem_clip front에서만'
            self.sem_vred = nn.ModuleList([nn.Linear(d, vit_lin) for _ in range(Ks)]); self.sem_vlin = nn.ModuleList([nn.Linear(256 * vit_lin, 1024) for _ in range(Ks)])
            for m in self.sem_vlin: nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.register_buffer('prototypes', torch.zeros(n_classes, 1024))
        if img_head:                                                        # 11-10 A안: Semantic 안 이미지 임베딩 head (CLIP Projection 출력 평균 → OpenCLIP ViT-H 이미지 임베딩 1024, unCLIP 입력)
            assert sem_clip == 'front', 'img_head는 sem_clip front에서만'
            self.sem_img = nn.ModuleList([nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024)) for _ in range(Ks)])
        # Variational (피험자별 K벌)
        assert var_heads in ('csr', 'sr', 'sil', 'view', 'shape', 'none'); self.var_heads = var_heads   # 11-30 F-4 'none': Variational head(Shape Head) · 그 손실 · Aggregate 없음, patch 토큰만 (--mem branch)
        if var_heads == 'none': assert mem == 'branch' and not region_w and not v_res and not grl_v, "var_heads none은 --mem branch에서만 (region_w · v_res · GRL 없이)"
        self.csr_drop = set(csr_drop) if var_heads == 'csr' else set()      # 11-19 성분 소거 (csr만): 'c' · 's' · 'r' 중 뺄 head — head · 손실 · Aggregate 입력에서 모두 빠짐
        assert self.csr_drop <= set('csr') and len(self.csr_drop) < 3, 'csr_drop은 c · s · r 중 최대 2개'
        self.no_frame_emb = bool(no_frame_emb)                              # 11-19: Frame Embedding · time embedding을 0으로 (프레임 번호를 모델에 알려 주지 않음)
        if var_heads in ('sil', 'view', 'shape'):           # shape (11-09): 범주 안 개체 형상 차이 (물체마다 고정, 프레임마다 같은 정답)                                    # 11-09: V = 변하는 정보 (물체 평균 · 프레임 평균을 뺀 실루엣 / 시점 특징), head 하나
            assert vdim > 0, 'sil · view · shape는 vdim 필요'
            self.vhead = nn.ModuleList([PoseHead(2 * dv, vdim, head_dim) for _ in range(Ks)])
        elif 's' not in self.csr_drop and var_heads != 'none':
            self.scale = nn.ModuleList([PoseHead(2 * dv, 1, head_dim) for _ in range(Ks)])
        if var_heads == 'csr':
            if 'c' not in self.csr_drop: self.center = nn.ModuleList([PoseHead(2 * dv, 2, head_dim) for _ in range(Ks)])
            if 'r' not in self.csr_drop: self.rotate = nn.ModuleList([PoseHead(2 * dv, 6, head_dim) for _ in range(Ks)])
        elif var_heads == 'sr':
            self.ratio = nn.ModuleList([PoseHead(2 * dv, 3, head_dim) for _ in range(Ks)])
        assert var_mode in ('feat', 'value'); self.var_mode = var_mode
        nh, nv = {'csr': (3, 12), 'sr': (2, 4)}.get(var_heads, (1, vdim))
        if self.csr_drop: nh, nv = 3 - len(self.csr_drop), sum(n_ for k_, n_ in (('c', 2), ('s', 1), ('r', 9)) if k_ not in self.csr_drop)
        agg_in = nh * head_dim if var_mode == 'feat' else nv
        if var_heads != 'none': self.aggregate = nn.ModuleList([nn.Sequential(nn.Linear(agg_in, dc), nn.GELU(), nn.LayerNorm(dc)) if var_mode == 'feat' else
                                        nn.Sequential(nn.Linear(agg_in, head_dim), nn.GELU(), nn.Linear(head_dim, dc), nn.GELU(), nn.LayerNorm(dc)) for _ in range(Ks)])
        # Perceptive (공유)
        self.grl_lam = 0.0                                                  # GRL 세기 (학습 스크립트가 스텝마다 정함)
        if grl_v:                                                           # 11-09: V에서 범주 정보 빼기 — Variational Features로 범주를 맞히는 분류기를 GRL 뒤에 붙임 (공유)
            self.v_adv = nn.Sequential(nn.Linear(dc, 256), nn.GELU(), nn.Linear(256, n_classes))
        self.subj_proj = nn.Sequential(nn.Linear(dp, 256), nn.BatchNorm1d(256), nn.GELU())
        self.bank_K = int(bank or 0)
        if self.bank_K:   # 11-28 P-5 박사님 설계 (Perceptive_Branch_국문.docx): Bank · Match to Bank · Peer Contrast → 피험자 코드 z_B → FiLM
            #  F_B = Perceptive 채널(dp) patch 토큰 256개 → Linear(dp → bank_c) · BN → 프레임 평균 → 펼침 [D = 256 × bank_c]
            #  Bank h[s, k] (기준 객체 K개 = train 전부, EMA λ, 기울기 없음) → 평균 중심화 · 단위 길이 U_s
            #  r_k = u_{s,k}ᵀ q, w = softmax(r) (온도 없음 — 원문대로), 학습 중 자기 기준 객체 k*는 뺌
            #  p = Σ w_k ΔS_s[k] = (wᵀU_s)U_sᵀ − mean_{r≠s} (wᵀU_r)U_rᵀ,  z_B = GELU(BN(Linear(p))) → 기존 FiLM · 피험자 분류 보조 그대로
            self.bank_lam = float(bank_lam); self.bank_c = int(bank_c)
            self.bank_in = bank_in; assert bank_in in ('perc', 'sv')   # 12-07 P-9: 'sv' = Bank 입력을 [Semantic 출력 sem_vec ; Appearance 출력 var_vec](기울기 끊음, 피험자별 표준화) → Linear · BN → [bank_c]
            self.bank_lin = nn.Linear(dp if bank_in == 'perc' else int(bank_in_dim), self.bank_c); self.bank_bn = nn.BatchNorm1d(self.bank_c)
            if bank_in == 'sv': self.register_buffer('sv_mu', torch.zeros(n_subjects, int(bank_in_dim))); self.register_buffer('sv_sd', torch.ones(n_subjects, int(bank_in_dim)))
            self.register_buffer('bank_h', torch.zeros(n_subjects, self.bank_K, (256 * self.bank_c) if bank_in == 'perc' else self.bank_c)); self.register_buffer('bank_ok', torch.zeros(n_subjects, self.bank_K, dtype=torch.bool))
            self.subj_proj = nn.Sequential(nn.Linear(self.bank_K, 256), nn.BatchNorm1d(256), nn.GELU())   # Subject Projector (입력 = Profile 가중합 p ∈ R^K)
            self.match_in = match_in; assert match_in in ('bank', 'sem')   # 12-07 P-10: 'sem' = Match to Bank(r_k, w_k)만 따로 '고르기 Bank' — Semantic 출력 sem_vec(기울기 끊음) → 피험자별 표준화 → Linear · BN [match_c]. Bank U_s · ΔS · Profile · z_B · FiLM은 bank_in 그대로
            if match_in == 'sem':
                self.match_lin = nn.Linear(int(match_in_dim), int(match_c)); self.match_bn = nn.BatchNorm1d(int(match_c))
                self.register_buffer('sm_mu', torch.zeros(n_subjects, int(match_in_dim))); self.register_buffer('sm_sd', torch.ones(n_subjects, int(match_in_dim)))
                self.register_buffer('match_h', torch.zeros(n_subjects, self.bank_K, int(match_c))); self.register_buffer('match_ok', torch.zeros(n_subjects, self.bank_K, dtype=torch.bool))
            if bank_temp: self.bank_t = nn.Parameter(torch.tensor(-2.659260036932778))   # P-5b (사용자 11-28 16:11, 원문에 없음): w = softmax(r / τ), τ = exp(t) 학습, 처음 0.07, 0.01 ~ 1로 자름
        self.subj_cls = nn.Linear(256, max(n_subjects, 1))
        self.film = nn.Linear(256, 2 * dc); nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)   # 처음엔 보정 없음
        if remainder:                                                       # 11-11 P = 나머지: 고정 ViT 특징 중 S · V로 설명 안 되는 부분을 P가 복원 (sep_losses.rem_losses)
            self.rem_g = nn.Sequential(nn.Linear(2 * dc, 1024), nn.GELU(), nn.Linear(1024, d))   # [S ; V](기울기 끊음) → 인코더 특징
            self.rem_r = nn.Sequential(nn.Linear(dp, 1024), nn.GELU(), nn.Linear(1024, d))       # P → 나머지
        # 재구성 (TRELLIS 조건 토큰, 공유)
        self.time_emb = nn.Embedding(n_frames, dc)
        self.query = nn.Parameter(torch.randn(1, n_query, dc) * 0.02)
        self.n_views = int(n_views)   # 12-07 G-12: > 1이면 조건 토큰을 뷰마다 냄 — learned query에 뷰 번호 임베딩(0 초기화)을 더해 같은 메모리로 디코더를 뷰 수만큼 돌림 → [B, V, 1374, 1024]. 1 = 종전 그대로
        if self.n_views > 1: self.view_emb = nn.Parameter(torch.zeros(self.n_views, dc))
        if mem == 'branch':
            self.type_emb = nn.Parameter(torch.zeros(4, dc))             # Semantic / Variational head 토큰 / patch 토큰 / (v_center) 변화량 토큰
            self.v_patch = bool(v_patch)                                    # 12-01 S-2: False면 Variational patch 토큰 · V cross-attention 없음 (디코더 메모리 = Semantic만, V 조각은 Statistic Regressor만)
            if not self.v_patch: assert var_heads == 'none' and not v_center and not region_w and not oracle_sil and not sil_tmpl, 'v_patch 0은 var_heads none에서만 (v_center · region_w · oracle_sil 없이)'
            vt = lambda: nn.Sequential(nn.LayerNorm(dv), nn.Linear(dv, dc), nn.GELU(), nn.Linear(dc, dc))
            if self.v_patch: self.var_tok = nn.ModuleList([vt() for _ in range(Ks)])         # V 채널 patch 토큰 → dc (피험자별)
            if self.v_center: self.var_tok_r = nn.ModuleList([vt() for _ in range(Ks)])   # 프레임별 변화량용
            assert sem_loc in (0, 1, 2, 4, 8, 16); self.sem_loc = sem_loc      # 11-15 A: Semantic 위치 토큰 g×g개 (0 = 끔, 토큰 1개만)
            if sem_loc:                                                     # 고정 ViT patch 토큰(프레임 평균) → LN · Linear(d → dc) (피험자별) → 이웃 평균으로 g×g → + 위치 embedding
                self.sem_loc_proj = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, dc)) for _ in range(Ks)])
                self.sem_loc_pos = nn.Parameter(torch.randn(sem_loc * sem_loc, dc) * 0.02)
            assert v_pool in (1, 2, 4, 8); self.v_pool = v_pool           # 11-13: patch 토큰을 이웃 k×k끼리 평균 (2 → 프레임당 64개), 토큰 수 줄이기
            if self.v_patch: self.var_pos = nn.Parameter(torch.randn(256 // v_pool ** 2, dc) * 0.02)      # patch(뇌 조각) 위치 embedding, 공유 (피험자 모두 같은 평면 지도)
            self.sil_tmpl = bool(sil_tmpl)                                      # 11-19 V-T: 범주 평균 실루엣(train) 13장을 Semantic 예측 범주 확률로 섞어 같은 자리에 (정답 안 씀)
            if self.sil_tmpl: self.register_buffer('cat_sil', torch.zeros(n_classes, 32, 32)); oracle_sil = True
            self.oracle_sil = bool(oracle_sil)                                  # 11-18 V-0 (진단 전용, 상한): 정답 실루엣 지도(영상 10프레임 평균 32×32)를 4×4 조각 64개 토큰으로 V 메모리에 붙임 (공통, 평가 입력으로 못 씀)
            if self.oracle_sil:
                self.osil_proj = nn.Sequential(nn.Linear(16, dc), nn.GELU(), nn.Linear(dc, dc))
                self.osil_pos = nn.Parameter(torch.randn(64, dc) * 0.02); self.osil_type = nn.Parameter(torch.zeros(dc))
            self.dec = nn.ModuleList([BranchDecoderLayer(dc, 12, 4 * dc, dropout, use_v=self.v_patch) for _ in range(dec_layers)])
        else:
            self.type_emb = nn.Parameter(torch.zeros(2, dc))             # Semantic / Variational 토큰 구분
            layer = nn.TransformerDecoderLayer(dc, 12, 4 * dc, dropout=dropout, batch_first=True, norm_first=True)
            self.dec = nn.TransformerDecoder(layer, dec_layers)
        self.tok_out = nn.Sequential(nn.LayerNorm(dc), nn.Linear(dc, 1024))
        # 11-17 추가 논문 개선안 (Variational 임시 실험): 조건 토큰 = 디코더 출력 + 범주 평균 토큰(Semantic 범주 확률로 섞음) + Variational 잔차(PCA 기저 v_res개)
        #  Variational 정답 = (GT 토큰 − 범주 평균)의 PCA 계수 (표준화). 기저 · 범주 평균은 prep_vres_basis.py가 만들고 train_prism.py --v_res_basis로 채움 (체크포인트에 같이 저장)
        self.v_res = v_res
        if v_res:
            assert var_heads == 'shape' and vdim == v_res, 'v_res는 --var_heads shape · 정답 차원(vdim) = 기저 개수일 때만'
            self.register_buffer('res_mean', torch.zeros(n_classes, 1374, 1024, dtype=torch.float16))
            self.register_buffer('res_U', torch.zeros(v_res, 1374, 1024, dtype=torch.float16)); self.register_buffer('res_sd', torch.ones(v_res))

    def train(self, mode=True):
        super().train(mode); self.encoders.eval(); return self

    def bank_cur(self, p, subj=None):
        """P-5: F_B(Perceptive patch 토큰) → Linear · BN → 프레임 평균 → 펼친 벡터 [B, 256 × bank_c] (float32). P-9 'sv': p = [sem_vec ; var_vec] → 표준화 → Linear · BN [B, bank_c]"""
        if getattr(self, 'bank_in', 'perc') == 'sv':
            with torch.autocast('cuda', enabled=False): return self.bank_bn(self.bank_lin((p.float() - self.sv_mu[subj]) / self.sv_sd[subj]))
        with torch.autocast('cuda', enabled=False):
            B, T = p.shape[:2]; x = self.bank_lin(p[:, :, 1:].float())              # [B, T, 256, C] (0번 = cls 토큰 제외)
            x = self.bank_bn(x.flatten(0, 2)).view(B, T, -1, self.bank_c).mean(1)
            return x.flatten(1)

    def match_cur(self, s, subj):
        """P-10: 고르기 Bank 입력 — sem_vec(기울기 끊음) → 피험자별 표준화 → Linear · BN [B, match_c]"""
        with torch.autocast('cuda', enabled=False): return self.match_bn(self.match_lin((s.float() - self.sm_mu[subj]) / self.sm_sd[subj]))

    def _bank(self, p, subj, bank_idx, sm=None):
        """P-5 Match to Bank · Peer Contrast → (z_B 입력 p [B, K], 기록용 dict). Bank는 기울기 없음, 학습 중이면 EMA로 누적."""
        cn = lambda x: F.normalize(x - x.mean(-1, keepdim=True), dim=-1)
        hc = self.bank_cur(p, subj)
        with torch.autocast('cuda', enabled=False):
            q = cn(hc); U = cn(self.bank_h.float()); S, K, D = U.shape; B = q.shape[0]
            if sm is None: r = (q @ U.reshape(S * K, D).t()).view(B, S, K)[torch.arange(B, device=q.device), subj]   # [B, K] Pearson 상관
            else:   # P-10: r_k = 고르기 Bank M_s,k · q′ (Semantic 출력 공간), ΔS · Profile은 아래에서 U(bank_in) 그대로
                hm = self.match_cur(sm, subj); qm = cn(hm); Um = cn(self.match_h.float())
                r = (qm @ Um.reshape(S * K, -1).t()).view(B, S, K)[torch.arange(B, device=q.device), subj]
            tau = self.bank_t.exp().clamp(0.01, 1.0) if hasattr(self, 'bank_t') else None
            r_mean = r.mean().detach(); lg = r / tau if tau is not None else r                 # P-5b: 나누기는 가리기 전에 (−inf / τ의 기울기가 nan이 되지 않게)
            own = None
            if bank_idx is not None:
                own = (bank_idx >= 0) & (bank_idx < K)
                if own.any(): lg = lg.masked_fill(F.one_hot(bank_idx.clamp(0, K - 1), K).bool() & own[:, None], float('-inf'))   # w_{k*} = 0
            w = torch.softmax(lg, -1)
            A = torch.einsum('bk,skd->bsd', w, U); Sv = torch.einsum('bsd,skd->bsk', A, U)   # Sv[b, s'] = (wᵀU_s')U_s'ᵀ
            mine = Sv[torch.arange(B, device=q.device), subj]
            pv = mine - (Sv.sum(1) - mine) / max(S - 1, 1) if S > 1 else mine         # Σ_k w_k ΔS_s[k]
            ent = -(w * torch.log(w.clamp_min(1e-30))).sum(-1)
            info = {'bank_w_ent': ent.mean(), 'bank_w_max': w.max(-1).values.mean(), 'bank_r_mean': r_mean, 'bank_w_ent_b': ent, 'bank_w_max_b': w.max(-1).values, 'bank_tau': (tau.detach() if tau is not None else torch.ones((), device=q.device))}
        if self.training and own is not None and own.any():                         # Accum: EMA h ← λh + (1 − λ)sg(h_cur)
            with torch.no_grad():
                s_, k_ = subj[own], bank_idx[own]; new = hc[own].detach().float(); old = self.bank_h[s_, k_]
                self.bank_h[s_, k_] = torch.where(self.bank_ok[s_, k_][:, None], self.bank_lam * old + (1 - self.bank_lam) * new, new); self.bank_ok[s_, k_] = True
                if sm is not None:   # P-10: 고르기 Bank도 같은 EMA
                    nm = hm[own].detach().float(); om = self.match_h[s_, k_]
                    self.match_h[s_, k_] = torch.where(self.match_ok[s_, k_][:, None], self.bank_lam * om + (1 - self.bank_lam) * nm, nm); self.match_ok[s_, k_] = True
        return pv, info

    def _res_tokens(self, out):
        """범주 평균 토큰(Semantic 범주 확률로 섞음, 기울기 안 보냄) + Variational 잔차 → [B, 1374, 1024]. out['res_base'] · out['res_var']도 남김."""
        pr = torch.softmax(out['sem_clip'].float() @ self.prototypes.t().float() / 0.07, -1).detach()
        base = (pr @ self.res_mean.flatten(1).float()).view(-1, 1374, 1024)
        z = out['vt'].float().mean(1) * self.res_sd                                  # 프레임 평균 → 원래 계수 크기
        rv = (z @ self.res_U.flatten(1).float()).view(-1, 1374, 1024)
        out['res_base'] = base; out['res_var'] = rv
        return base + rv

    def trainable_state_dict(self):
        """저장용: 고정 ViT(피험자마다 약 1 GB)는 빼고 저장. 불러올 때 ViT는 enc_paths에서 다시 읽음.
        unfreeze_encoder로 푼 ViT 블록은 같이 저장 (불러올 때 enc_paths 가중치 위에 덮임)."""
        tuned = {n for n, q in self.named_parameters() if q.requires_grad and n.startswith('encoders.')}
        return {k: v for k, v in self.state_dict().items() if not k.startswith('encoders.') or k in tuned}

    def unfreeze_encoder(self, n):
        """11-12: 피험자별 ViT의 마지막 n개 블록 + 마지막 norm을 학습 (앞 블록은 고정 그대로, dropout은 꺼진 채). 반환: 푼 파라미터 목록."""
        ps = []
        for e in {id(e): e for e in self.encoders}.values():             # 피험자 공통 인코더면 한 번만
            for m in list(e.blocks)[-n:] + [e.norm]:
                m.requires_grad_(True); ps += list(m.parameters())
        self.enc_grad = True
        return ps

    def _vit(self, e, x):
        B, T = x.shape[:2]
        return e.forward_encoder_wo_pred(x.reshape(B * T, 1, 256, 256)).view(B, T, 257, -1)

    def g16v_feat(self, v, subj):   # 12-08 G-16d · e: enc_vec [B, 1024] → 피험자별 train 표준화 → f [B, dc]
        return self.g16v(((v.float() - self.g16v_mu[subj]) / self.g16v_sd[subj]).to(self.g16v[0].weight.dtype))

    def g16v_match_logit(self, q, g):   # e: [cls, query, GT 형상] self-attention → 같은 물체 로짓
        t = torch.stack([q + self.g16v_typ[0], g + self.g16v_typ[1]], 1); t = torch.cat([self.g16v_cls.expand(len(q), -1, -1), t], 1)
        return self.g16v_out(self.g16v_match(t)[:, 0]).squeeze(-1)

    def encode_frames(self, fmri, subj):
        """fmri [B, T, 256, 256] → ViT 토큰 [B, T, 257, 1024] (피험자마다 자기 ViT)."""
        if self.in_norm:
            m = (fmri != 0).to(fmri.dtype); n = m.sum((2, 3), keepdim=True).clamp_min(1); mu = (fmri * m).sum((2, 3), keepdim=True) / n
            sd = (((fmri - mu) ** 2 * m).sum((2, 3), keepdim=True) / n).sqrt() + 1e-6; fmri = (fmri - mu) / sd * m
        cg = hasattr(self, 'calib') and self.calib.g.requires_grad
        if hasattr(self, 'calib'): fmri = self.calib(fmri, subj)                   # 11-17: 피험자 · 영역별 입력 보정 (in_norm 뒤)
        with torch.set_grad_enabled((self.enc_grad or cg) and torch.is_grad_enabled()):   # 보정을 학습할 때는 고정 ViT를 거쳐 입력까지 기울기
            if len(self.encoders) == 1:
                return self._vit(self.encoders[0], fmri)
            outs, order = [], []
            for s in subj.unique().tolist():
                m = (subj == s).nonzero(as_tuple=True)[0]; order.append(m); outs.append(self._vit(self.encoders[s], fmri[m]))
            order = torch.cat(order); inv = torch.empty_like(order); inv[order] = torch.arange(len(order), device=order.device)
            return torch.cat(outs)[inv]

    def forward(self, fmri, frame_idx, subj=None, perceptive_override=None, sem_override=None, var_override=None, sil=None, bank_idx=None, bank_init=False, view_idx=None, match_override=None):   # view_idx [B]: G-12 학습에서 표본마다 뷰 하나만 (None이면 n_views 전부)
        """fmri [B, T, 256, 256], frame_idx [B, T] (fMRI 프레임 번호, 0~9), subj [B] 피험자 번호 (없으면 0).
        perceptive_override: 평가 때 Perceptive 벡터를 바꿔 끼우기 ('mean' → 배치 평균 = 사실상 버리기, 텐서 → 그 값).
        sem_override · var_override (11-12 판정 2): 디코더에 들어가는 Semantic Features [B, 256, dc] · Variational Features [B, T, dc]를 바꿔 끼우기
          ('mean' → 배치 평균, 텐서 → 그 값). sem_vec · var_vec 등 다른 출력은 원래 값 그대로. 기본(None)은 이전과 같음."""
        if subj is None:
            subj = torch.zeros(fmri.shape[0], dtype=torch.long, device=fmri.device)
        tok = self.encode_frames(fmri, subj).float()
        if self.feat_norm: tok = (tok - self.feat_mu[subj][:, None]) / self.feat_sd[subj][:, None]
        B, T, N, D = tok.shape
        enc_vec = tok.mean((1, 2)).detach()                                          # 고정 ViT 특징 (프레임 · 패치 평균), 나머지 복원 정답
        if self.arch == 'fig':
            x = self.temporal(tok, self.frame_emb(frame_idx) * (0.0 if self.no_frame_emb else 1.0))   # LN → + Frame Emb. → 프레임 축 conv
        else:
            x = self.temporal(tok + (self.frame_emb(frame_idx) * (0.0 if self.no_frame_emb else 1.0))[:, :, None, :])        # 이전: Frame Emb. 더한 뒤 Stem (잔차)
        mixed = self.drop(self.shared(x))                                                    # Mixed Features [B, T, 257, D]
        out = {}
        if self.g16_aux: out['mix_vec'] = mixed.float().mean((1, 2)); out['g16'] = self.g16(out['mix_vec']); out['g16_tau'] = self.g16_logT.exp().clamp_min(0.01)   # 12-08 G-16
        if self.comp_sel:                                                            # 11-28 M-1: 세 갈래 모두 Mixed 전체를 받고 gate로 성분을 고름
            g = torch.sigmoid(self.sel_w); out['sel_gate'] = g
            s, v, p = (lin(mixed * g[i].to(mixed.dtype)) for i, lin in enumerate(self.sel_lin))
        else:
            s, v, p = mixed.split(self.splits, dim=-1)                              # 채널 분할 (학습 파라미터 없음)
        if self.app_head: out['app'] = _route(self.app, subj, (mixed if self.app_in == 'all' else v).mean(1))   # 11-28 F-1: 자르기 전 Mixed 전체 / 11-29 F-3 'v': Variational 갈래만 → 질감 PC1 · PC2 [B, 2]
        if bank_init and getattr(self, 'bank_in', 'perc') == 'perc' and getattr(self, 'match_in', 'bank') == 'bank': return {'bank_cur': self.bank_cur(p)}                         # P-5: Bank 채우기용 (학습 전 한 번)
        # Semantic (피험자별): 프레임 평균(정적 성분) → (front) CLIP Projection → 패치 16×16 격자 → ConvNeXt식 encoder → Semantic Features [B, 256, dc]
        st = s[:, :, 1:].mean(1)                                                     # [B, 256, ds]
        if self.mem == 'branch':                                                     # 11-13: attention pooling → CLIP Projection → 벡터 1개
            sl = _route(self.sem_pool, subj, st).squeeze(-1).float() if self.sem_pool_mode == 'attn' else torch.zeros(st.shape[:2], device=st.device)   # F-4 mean: 점수 0 → softmax = 균등 1/256
            if hasattr(self, 'rw'): pw_s = self.rw.patch('s', subj); sl = sl + torch.log(pw_s + 1e-4); out['rw_s'] = pw_s   # 11-20 (b): 공통 영역 가중
            aw = torch.softmax(sl, -1); out['sem_attn'] = aw   # [B, 256] 어느 뇌 조각을 보나
            sv = _route(self.sem_clip_proj, subj, (aw[..., None].to(st.dtype) * st).sum(1))                     # [B, 1024]
            if hasattr(self, 'sem_lin'):
                xl = fmri
                if self.lin_norm:
                    m_ = (xl != 0).to(xl.dtype); n_ = m_.sum((2, 3), keepdim=True).clamp_min(1); mu_ = (xl * m_).sum((2, 3), keepdim=True) / n_
                    xl = (xl - mu_) / ((((xl - mu_) ** 2 * m_).sum((2, 3), keepdim=True) / n_).sqrt() + 1e-6) * m_
                sv = sv + _route(self.sem_lin, subj, xl.mean(1).flatten(1).to(sv.dtype))
            if hasattr(self, 'sem_vlin'): sv = sv + _route(self.sem_vlin, subj, _route(self.sem_vred, subj, tok[:, :, 1:].mean(1)).flatten(1))
            out['sem_clip'] = F.normalize(sv, dim=-1)
            if hasattr(self, 'sem_img'): out['sem_img'] = _route(self.sem_img, subj, sv)
            sem_feat = _route(self.sem_tok, subj, _route(self.sem_blk, subj, sv) if hasattr(self, 'sem_blk') else sv)[:, None]   # Semantic Features [B, 1, dc] (S-1: 블록 × N 뒤)
            out['sem_vec'] = sem_feat[:, 0]
            if self.sem_loc:                                                         # 11-15 A: + 위치 토큰 g×g개 → [B, 1 + g², dc] (디코더 Semantic cross-attention이 위치마다 다른 곳을 볼 수 있게)
                g = self.sem_loc; k = 16 // g; lt = _route(self.sem_loc_proj, subj, tok[:, :, 1:].mean(1))   # [B, 256, dc]
                lt = lt.reshape(B, g, k, g, k, -1).mean((2, 4)).flatten(1, 2) + self.sem_loc_pos
                sem_feat = torch.cat([sem_feat, lt], 1)
        elif self.sem_clip == 'front':
            st = _route(self.sem_clip_proj, subj, st)                                # CLIP 공간 [B, 256, 1024]
            if hasattr(self, 'sem_lin'): st = st + _route(self.sem_lin, subj, fmri.mean(1).flatten(1).to(st.dtype))[:, None]   # 원 신호 선형 경로
            if hasattr(self, 'sem_vlin'): st = st + _route(self.sem_vlin, subj, _route(self.sem_vred, subj, tok[:, :, 1:].mean(1)).flatten(1))[:, None]   # ViT 출력 선형 읽기 (탐침과 같은 입력: 프레임 평균 패치 토큰)
            out['sem_clip'] = F.normalize(st.mean(1), dim=-1)
            if hasattr(self, 'sem_img'): out['sem_img'] = _route(self.sem_img, subj, st.mean(1))   # [B, 1024] (정규화 전)
        if self.mem != 'branch': sem_feat = _route(self.sem_enc, subj, st.transpose(1, 2).reshape(B, -1, 16, 16)).flatten(2).transpose(1, 2)
        if 'sem_vec' not in out: out['sem_vec'] = sem_feat.mean(1)
        if self.bri_head: out['bri'] = self.bri(out['sem_vec'].float()).squeeze(-1)   # 12-08 A-19
        if self.sem_clip == 'back':
            out['sem_clip'] = F.normalize(_route(self.sem_proj, subj, out['sem_vec']), dim=-1)
        # Variational (피험자별): 프레임마다 [CLS; 패치 평균] → Scale · Ratio (csr: Center · Scale · Rotate) → Aggregate → Variational Features [B, T, dc]
        if self.var_heads == 'none': var_feat = None                                  # 11-30 F-4: head 없음 → 아래 branch에서 patch 토큰만
        elif hasattr(self, 'rw'):                                                       # 11-20 (b): patch 평균 → 영역 가중 평균
            pw_v = self.rw.patch('v', subj); out['rw_v'] = pw_v; wn = (pw_v / pw_v.sum(-1, keepdim=True))[:, None, :, None].to(v.dtype)
            vin = torch.cat([v[:, :, 0], (v[:, :, 1:] * wn).sum(2)], -1)
        else:
            vin = torch.cat([v[:, :, 0], v[:, :, 1:].mean(2)], -1)
        if self.var_heads == 'none': pass
        elif self.var_heads in ('sil', 'view', 'shape'):
            q, fq = _route(self.vhead, subj, vin); out['vt'] = q                    # [B, T, vdim] 표준화된 변화량
            feats = [fq]; vals = [q]
        elif hasattr(self, 'scale'):
            sc, fs = _route(self.scale, subj, vin); out['scale'] = F.softplus(sc).squeeze(-1)
        if self.var_heads == 'csr':                                                  # 뺀 성분(csr_drop)은 head · 값 · 특징 모두 없음
            feats, vals = [], []
            if hasattr(self, 'center'): c, fc = _route(self.center, subj, vin); out['center'] = torch.tanh(c); feats.append(fc); vals.append(out['center'])
            if hasattr(self, 'scale'): feats.append(fs); vals.append(out['scale'][..., None])
            if hasattr(self, 'rotate'): r, fr = _route(self.rotate, subj, vin); out['rot6d'] = r; feats.append(fr); vals.append(rot6d_to_matrix(r).flatten(-2))
        elif self.var_heads == 'sr':
            q, fq = _route(self.ratio, subj, vin); out['ratio'] = torch.sigmoid(q)  # [B, T, 3] 크기 비율 (가장 긴 변 = 1)
            feats = [fs, fq]; vals = [out['scale'][..., None], out['ratio']]                         # 실제 값 1+3
        if self.var_heads != 'none':
            agg_in = torch.cat(feats if self.var_mode == 'feat' else vals, -1)          # feat: LayerNorm 특징 head 수×256
            var_feat = _route(self.aggregate, subj, agg_in)
            out['var_vec'] = var_feat.mean(1)
        if self.mem == 'branch' and not getattr(self, 'v_patch', True):              # 12-01 S-2: patch 토큰 없음 → V 메모리 없음 (V 조각은 Statistic Regressor만)
            var_feat = None; out['var_vec'] = v[:, :, 1:].mean((1, 2))
        elif self.mem == 'branch':                                                     # 11-13: head 토큰 T개 + patch 토큰 (평균 안 냄) → Variational Features [B, T + T·256 (v_center: + 256), dc]
            vp = v[:, :, 1:]; te = self.time_emb(frame_idx) * (0.0 if self.no_frame_emb else 1.0)   # [B, T, 256, dv], [B, T, dc]
            if self.v_pool > 1:                                                      # 이웃 patch k×k 평균 (16×16 → (16/k)²)
                k = self.v_pool; vp = vp.reshape(B, T, 16 // k, k, 16 // k, k, -1).mean((3, 5)).flatten(2, 3)
            if self.v_center:
                vm = vp.mean(1)                                                      # patch별 프레임 평균 [B, 256, dv]
                pt = torch.cat([_route(self.var_tok, subj, vm) + self.var_pos + self.type_emb[2],
                                (_route(self.var_tok_r, subj, vp - vm[:, None]) + self.var_pos + te[:, :, None] + self.type_emb[3]).flatten(1, 2)], 1)
            else:
                pt = (_route(self.var_tok, subj, vp) + self.var_pos + te[:, :, None] + self.type_emb[2]).flatten(1, 2)
            if var_feat is None: var_feat = pt; out['var_vec'] = pt.mean(1)            # F-4: head 토큰 T개 없이 patch 토큰만
            else: var_feat = torch.cat([var_feat + self.type_emb[1] + te, pt], 1)
            if hasattr(self, 'rw'):                                                  # 11-20 (b): V patch 토큰마다 디코더 cross-attention 점수에 더할 log(가중 / patch 평균), head 토큰은 0
                k = self.v_pool; pp = out['rw_v'].reshape(B, 16 // k, k, 16 // k, k).mean((2, 4)).flatten(1)   # [B, (16/k)²]
                lb = torch.log(pp / pp.mean(-1, keepdim=True) + 1e-4)
                nrep = (pt.shape[1] // lb.shape[1])
                vbias = torch.cat([torch.zeros(B, T, device=lb.device), lb.repeat(1, nrep)], 1)   # v_center: 평균 토큰 + 프레임별 / 아니면 프레임 T개 × patch (프레임 바깥 순서)
            if getattr(self, 'sil_tmpl', False):                                     # V-T: 예측 범주 확률(기울기 안 보냄, _res_tokens와 같은 식) × 범주 평균 지도
                pr = torch.softmax(out['sem_clip'].float() @ self.prototypes.t().float() / 0.07, -1).detach()
                sil = (pr @ self.cat_sil.flatten(1).float()).view(B, 32, 32)
            if getattr(self, 'oracle_sil', False):                                   # V-0: [B, 32, 32] → 8×8 격자 · 조각 4×4 → [B, 64, dc]
                assert sil is not None, 'oracle_sil 모델은 sil(정답 실루엣 지도) 필요'
                m = sil.float().reshape(B, 8, 4, 8, 4).permute(0, 1, 3, 2, 4).reshape(B, 64, 16).to(var_feat.dtype)
                var_feat = torch.cat([var_feat, self.osil_proj(m) + self.osil_pos + self.osil_type], 1)
                if hasattr(self, 'rw'): vbias = torch.cat([vbias, torch.zeros(B, 64, device=vbias.device)], 1)
        if hasattr(self, 'v_adv'):
            out['v_adv_logit'] = self.v_adv(GradReverse.apply(out['var_vec'], float(self.grl_lam)))
        # Perceptive (공유): Token Pooling → Subject Projector
        pv = p.mean((1, 2))
        if perceptive_override is not None:
            pv = pv.mean(0, keepdim=True).expand_as(pv) if isinstance(perceptive_override, str) else perceptive_override
        if self.bank_K:                                                              # P-5: Match to Bank · Peer Contrast → z_B
            src = p if getattr(self, 'bank_in', 'perc') == 'perc' else torch.cat([out['sem_vec'], out['var_vec']], -1).detach().float()   # P-9: 기울기 끊음
            sm = out['sem_vec'].detach().float() if getattr(self, 'match_in', 'bank') == 'sem' else None   # P-10: 고르기만 Semantic 출력 (기울기 끊음)
            if sm is not None and match_override is not None: sm = match_override.float().expand_as(sm)   # 12-10 AB-3 −Semantic: 고르기 입력을 상수(train 평균 sem_vec)로 → 물체마다 같은 Bank 가중
            if bank_init: return {'bank_cur': self.bank_cur(src, subj), 'sv_raw': src if sm is None else sm, **({'match_cur': self.match_cur(sm, subj)} if sm is not None else {})}
            pb, binfo = self._bank(src, subj, bank_idx, sm); out.update(binfo)
            if perceptive_override is not None: pb = pb.mean(0, keepdim=True).expand_as(pb) if isinstance(perceptive_override, str) else perceptive_override
            with torch.autocast('cuda', enabled=False): h = self.subj_proj(pb.float())
            out['z_B'] = h; out['bank_p'] = pb
        else:
            h = self.subj_proj(pv)
        out['subj_logit'] = self.subj_cls(h); out['perc_vec'] = pv
        if hasattr(self, 'rem_g'):
            out['enc_vec'] = enc_vec; out['rem_sv'] = self.rem_g(torch.cat([out['sem_vec'], out['var_vec']], -1).detach()); out['rem_p'] = self.rem_r(pv)
        out['sem_feat'] = sem_feat; out['var_feat'] = var_feat                    # 바꿔 끼우기용 (판정 2)
        if sem_override is not None:
            sem_feat = sem_feat.mean(0, keepdim=True).expand_as(sem_feat) if isinstance(sem_override, str) else sem_override.to(sem_feat.dtype)
        if var_override is not None and var_feat is not None:
            var_feat = var_feat.mean(0, keepdim=True).expand_as(var_feat) if isinstance(var_override, str) else var_override.to(var_feat.dtype)
        if self.mem == 'branch':                                                     # 재구성 (공유): 갈래별 cross-attention, FiLM은 두 갈래에 같은 γ, β
            ms = self.drop(sem_feat + self.type_emb[0]); mv = self.drop(var_feat) if var_feat is not None else None   # S-2: V 메모리 없으면 None
            if self.use_film:
                gamma, beta = self.film(h).chunk(2, -1)
                ms = ms * (1 + gamma[:, None]) + beta[:, None]
                if mv is not None: mv = mv * (1 + gamma[:, None]) + beta[:, None]
            x = self.query.expand(B, -1, -1)
            if self.g16v_mode: f16 = self.g16v_feat(enc_vec, subj); out['g16v_f'] = f16; x = x + (self.g16v_gate * f16.to(self.g16v_gate.dtype))[:, None]   # 12-08 G-16d · e (gate 0 → P-10 그대로에서 시작)
            vb = vbias if hasattr(self, 'rw') and var_override is None else None
            V = self.n_views if (self.n_views > 1 and view_idx is None) else 1
            if self.n_views > 1:   # G-12: 뷰 번호 임베딩 (뷰 전부 = 메모리를 V번 되풀이, 표본마다 하나 = 그 뷰 임베딩만)
                assert not self.v_res, 'n_views > 1은 v_res 0에서만'
                if V > 1:
                    x = (self.query + self.view_emb[:, None]).repeat(B, 1, 1)   # [B·V, Q, dc], 순서 (b0 v0 … v5, b1 …)
                    ms = ms.repeat_interleave(V, 0); mv = mv.repeat_interleave(V, 0) if mv is not None else None; vb = vb.repeat_interleave(V, 0) if vb is not None else None
                else: x = x + self.view_emb[view_idx][:, None]
            for l in self.dec: x = l(x, ms, mv, vb)
            out['cond_tokens'] = self.tok_out(x)                                     # [B, 1374, 1024]
            if V > 1: out['cond_tokens'] = out['cond_tokens'].unflatten(0, (B, V))   # G-12: [B, V, 1374, 1024]
            if self.v_res: out['cond_tokens'] = out['cond_tokens'] + self._res_tokens(out)
            return out
        # 재구성 (공유): [Semantic ; Variational] Features (Perceptive FiLM 보정) → 조건 토큰
        mem =torch.cat([sem_feat + self.type_emb[0], var_feat + self.type_emb[1] + self.time_emb(frame_idx) * (0.0 if self.no_frame_emb else 1.0)], 1)   # [B, 256 + T, dc]
        mem = self.drop(mem)
        if self.use_film:
            gamma, beta = self.film(h).chunk(2, -1)
            mem = mem * (1 + gamma[:, None]) + beta[:, None]
        out['cond_tokens'] = self.tok_out(self.dec(self.query.expand(B, -1, -1), mem))   # [B, 1374, 1024]
        if self.v_res: out['cond_tokens'] = out['cond_tokens'] + self._res_tokens(out)
        return out


def load_encoder(path, cfg):
    """MinD-3D++ 가중치(.pt, 전체 또는 인코더만) → fMRI_Encoder (fmri_encoder.* 키). 실행 위치 $W/run (src 필요)."""
    from src.encoder.autoencoder2 import fMRI_Encoder
    e = fMRI_Encoder(cfg.model.params.fmri_encoder_config); sd = torch.load(path, map_location='cpu'); sd = sd.get('model', sd)
    r = e.load_state_dict({k[len('fmri_encoder.'):]: v for k, v in sd.items() if k.startswith('fmri_encoder.')}, strict=False)
    miss = [k for k in r.missing_keys if k.split('.')[0] not in ('clip_norm', 'aggregation')]   # 사전학습 파일(UKB)에는 이 두 층이 없음 — PRISM은 안 씀
    assert not miss, f'{path}: 인코더 키 {len(miss)}개 없음'
    return e


def build_from_ckpt(ck, repo):
    """체크포인트 → Prism. ViT는 enc_paths(피험자별 공개 가중치)에서 다시 읽음. args에 없는 옵션은 이전 값(res · back · csr · feat)으로."""
    import os
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(os.path.join(repo, 'configs', 'mind3d_pp.yaml'))
    args = ck.get('args') or {}
    assert args.get('per_subject', 0) and args.get('temporal', 1), '피험자별 ViT · Temporal Stem 체크포인트만 읽음 (11-04 이전 구조는 지원 안 함)'
    _c = {}; encs = [_c.setdefault(pth, load_encoder(pth, cfg)) if pth not in _c else _c[pth] for pth in ck['enc_paths']]   # 같은 경로는 한 번만 읽음 (피험자 공통 인코더)
    model = Prism(encs, n_classes=len(ck['classes']), n_subjects=len(ck['subs']),
                  var_mode=args.get('var_mode', 'feat'), arch=args.get('arch', 'res'),
                  sem_clip=args.get('sem_clip', 'back'), var_heads=args.get('var_heads', 'csr'),
                  vdim=int(args.get('vdim', 0) or 0), grl_v=float(args.get('lam_vadv', 0) or 0) > 0,
                  img_head=float(args.get('lam_img', 0) or 0) > 0 or float(args.get('lam_img_nce', 0) or 0) > 0,
                  film=bool(int(args.get('film', 1))), remainder=float(args.get('lam_rem', 0) or 0) > 0,
                  dropout=float(args.get('dropout', 0) or 0), lin_path=bool(int(args.get('lin_path', 0) or 0)), in_norm=bool(int(args.get('in_norm', 0) or 0)), feat_norm=bool(int(args.get('feat_norm', 0) or 0)), vit_lin=int(args.get('vit_lin', 0) or 0),
                  mem=args.get('mem', 'cat') or 'cat', sv_enc=bool(int(args.get('sv_enc', 1))), v_center=bool(int(args.get('v_center', 0) or 0)), v_pool=int(args.get('v_pool', 1) or 1), sem_loc=int(args.get('sem_loc', 0) or 0), v_res=int(args.get('v_res', 0) or 0),
                  calib=bool(int(args.get('calib', 0) or 0)), shared_sv=bool(int(args.get('shared_sv', 0) or 0)),
                  calib_bound=float(args.get('calib_bound', 0) or 0), calib_renorm=bool(int(args.get('calib_renorm', 0) or 0)), oracle_sil=bool(args.get('oracle_sil', '') or ''), sil_tmpl=bool(args.get('sil_tmpl', '') or ''), lin_norm=bool(int(args.get('lin_norm', 0) or 0)), csr_drop=args.get('csr_drop', '') or '', no_frame_emb=bool(int(args.get('no_frame_emb', 0) or 0)), region_w=bool(int(args.get('region_w', 0) or 0)), comp_sel=bool(int(args.get('comp_sel', 0) or 0)),
                  bank=int(ck['model']['bank_h'].shape[1]) if 'bank_h' in ck['model'] else 0, bank_c=int(args.get('bank_c', 32) or 32), bank_lam=float(args.get('bank_lam', 0.9) or 0.9),
                  app_head=float(args.get('lam_app', 0) or 0) > 0, bank_temp=bool(int(args.get('bank_temp', 0) or 0)), bank_in=args.get('bank_in', 'perc') or 'perc', app_in=args.get('app_in', 'all') or 'all', sem_pool=args.get('sem_pool', 'attn') or 'attn', sem_block=int(args.get('sem_block', 0) or 0), v_patch=bool(int(args.get('v_patch', 1))), n_views=int(args.get('tok_views', 1) or 1), match_in=args.get('match_in', 'bank') or 'bank', bri_head=float(args.get('lam_bri', 0) or 0) > 0, g16_aux=float(args.get('lam_3d', 0) or 0) > 0 and not args.get('g16v', ''), g16v=args.get('g16v', '') or '')
    check_load(model, ck['model'])
    return model


def check_load(model, sd):
    """고정 ViT를 뺀 체크포인트 불러오기: ViT(encoders.*) 말고 빠지거나 남는 키가 있으면 멈춤 (구조 옵션이 안 맞을 때)."""
    r = model.load_state_dict(sd, strict=False)
    bad = [k for k in r.missing_keys if not k.startswith('encoders.')]
    assert not r.unexpected_keys and not bad, f'체크포인트와 구조가 안 맞음: 남는 키 {r.unexpected_keys[:5]} · 빠진 키 {bad[:5]}'
    return r


def prism_losses(out, batch, proto_temp=0.07):
    """L_tok (MSE · 1 − cos) · L_sem (CLIP 텍스트 프로토타입 CE) · L_var (scale · ratio | center · scale · rot) · L_sub (피험자 CE). 없는 항은 0."""
    L = {}
    out = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in out.items()}   # bf16 → fp32
    tgt = batch['cond_tokens'].float()
    L['tok_mse'] = F.mse_loss(out['cond_tokens'], tgt)
    L['tok_cos'] = (1 - F.cosine_similarity(out['cond_tokens'], tgt, dim=-1)).mean()
    logits = out['sem_clip'] @ batch['prototypes'].t() / proto_temp
    L['proto'] = F.cross_entropy(logits, batch['cls']); L['proto_acc'] = (logits.argmax(-1) == batch['cls']).float().mean()
    z = torch.zeros((), device=tgt.device)
    L['scale'] = F.mse_loss(out['scale'], batch['scale']) if 'scale' in out else z
    L['center'] = F.mse_loss(out['center'], batch['center']) if 'center' in out else z
    L['rot'] = F.mse_loss(rot6d_to_matrix(out['rot6d']), batch['rot']) if 'rot6d' in out else z
    if 'ratio' in out:                                                               # 물체 정답을 프레임마다 맞춤, 복셀 없는 물체는 뺌
        m = batch['ratio_ok'].float()[:, None, None]
        L['ratio'] = ((out['ratio'] - batch['ratio'][:, None]) ** 2 * m).sum() / (m.sum() * out['ratio'][0].numel()).clamp_min(1)
    else:
        L['ratio'] = z
    if 'vt' in out:                                                                  # 변하는 정보 (표준화), 정답 없는 물체는 뺌
        m = batch['vt_ok'].float()[:, None, None]
        L['vt'] = ((out['vt'] - batch['vt']) ** 2 * m).sum() / (m.sum() * out['vt'][0].numel()).clamp_min(1)
    else:
        L['vt'] = z
    if 'v_adv_logit' in out:                                                         # GRL 뒤 분류기 (V로 범주 맞히기) — 정확도가 우연(1/13)에 가까울수록 V에 범주가 적음
        L['v_adv'] = F.cross_entropy(out['v_adv_logit'], batch['cls']); L['v_adv_acc'] = (out['v_adv_logit'].argmax(-1) == batch['cls']).float().mean()
    else:
        L['v_adv'] = z; L['v_adv_acc'] = z
    if 'sem_img' in out and 'img_emb' in batch:                                     # 11-10 A안: 이미지 임베딩 (1 − cos) + 배치 InfoNCE (양방향, 온도 0.07)
        e = F.normalize(out['sem_img'], dim=-1); t = F.normalize(batch['img_emb'].float(), dim=-1)
        L['img_cos'] = (1 - (e * t).sum(-1)).mean()
        lg = e @ t.t() / 0.07; y = torch.arange(len(e), device=e.device)
        L['img_nce'] = (F.cross_entropy(lg, y) + F.cross_entropy(lg.t(), y)) / 2; L['img_r1'] = (lg.argmax(-1) == y).float().mean()
    else:
        L['img_cos'] = z; L['img_nce'] = z; L['img_r1'] = z
    if 'app' in out and 'app' in batch:                                              # 11-28 F-1 L_app: 질감 PC1 · PC2 L2, 정답 없는 물체는 뺌
        m = batch['app_ok'].float()[:, None]; L['app'] = ((out['app'] - batch['app'].float()) ** 2 * m).sum() / (m.sum() * 2).clamp_min(1)
    else:
        L['app'] = z
    if 'g16' in out and 't3d' in batch:                                              # 12-08 G-16 L_3D = 1 − cos + 대칭 InfoNCE (정답 없는 물체 빼고, 같은 물체끼리는 음성에서 뺌)
        m = batch['t3d_ok'].bool()
        if m.sum() >= 2:
            e = F.normalize(out['g16'][m].float(), dim=-1); t = F.normalize(batch['t3d'][m].float(), dim=-1); ob = batch['obj'][m]
            lg = e @ t.t() / out['g16_tau']; same = (ob[:, None] == ob[None]) & ~torch.eye(len(ob), dtype=torch.bool, device=ob.device); lg = lg.masked_fill(same, -1e4); y = torch.arange(len(e), device=e.device)
            L['g16_cos'] = (1 - (e * t).sum(-1)).mean(); L['g16_nce'] = (F.cross_entropy(lg, y) + F.cross_entropy(lg.t(), y)) / 2; L['g16_acc'] = (lg.argmax(-1) == y).float().mean()
        else: L['g16_cos'] = z; L['g16_nce'] = z; L['g16_acc'] = z
    else:
        L['g16_cos'] = z; L['g16_nce'] = z; L['g16_acc'] = z
    if 'bri' in out and 'bri' in batch:                                              # 12-08 A-19 L_bri: 표준화한 GT 밝기 MSE, 정답 없는 물체는 뺌
        m = batch['bri_ok'].float(); L['bri'] = ((out['bri'].float() - batch['bri'].float()) ** 2 * m).sum() / m.sum().clamp_min(1)
    else:
        L['bri'] = z
    L['sel'] = out['sel_gate'].mean(1).sum() if 'sel_gate' in out else z            # 11-28 M-1 희소 손실 (세 갈래 gate 평균의 합)
    if out['subj_logit'].shape[-1] > 1:
        L['subj'] = F.cross_entropy(out['subj_logit'], batch['subj']); L['subj_acc'] = (out['subj_logit'].argmax(-1) == batch['subj']).float().mean()
    else:
        L['subj'] = out['subj_logit'].sum() * 0; L['subj_acc'] = torch.zeros(())
    return L
