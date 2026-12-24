# PRISM 학습 (fMRI-Shape, 다피험자) — 구조는 prism.py (기본값 = 11-06 박사님 구조도: --arch fig --sem_clip front --var_heads sr --var_mode feat)
#  MinD-3D++ venv, 실행 위치 $W/run (src → MinD-3D/src). 실행은 scripts/run_*.sh
#  정답 (prep_shape_targets.py + scripts/dino.sh): <tgt>/targets/<uid>.npz (영상 방위·center·scale), <tgt>/dino/<uid>.npy (TRELLIS 조건 토큰, 영상 프레임 0),
#    <tgt>/voxels/<uid>.npy (64³, 가장 긴 변 = 1 → 크기 비율 = 축별 차 있는 범위 / 64, probe_split.py와 같음, --var_heads sr일 때만)
#  fMRI 프레임 k ↔ 영상 프레임 round(19.2k) (MinD-3D 전처리가 BOLD 지연 6초를 이미 반영). 쓰는 fMRI 프레임 2~7
#  피험자별 ViT(<enc_dir>/subNN_encoder.pt) · Semantic · Variational + 공유 Temporal Stem · SV Encoder · Perceptive · 디코더, 배치마다 피험자 같은 수, 저장에서 ViT 제외
#  손실 = λ_tok·(MSE + (1−cos)) + λ_proto·CE(범주 텍스트 프로토타입) + λ_var·(scale + ratio | center + scale + rot) + λ_subj·CE(피험자). 저장: model_latest.pt · model_final.pt
#  --var_heads sil|view (11-09): V = 변하는 정보. build_view_targets.py가 만든 --view_tgt npz(물체 평균 · 프레임별 train 평균을 빼고 train 표준편차로 나눈 값)를 프레임마다 맞춤
#  --fold k/n (11-09, 토큰 prior용 교차 학습): train 목록(annotations 순서)에서 i % n == k인 물체를 학습에서 뺌 → infer_prism.py --split train --fold k/n로 그 물체의 '안 본' 예측을 만듦
#  11-12 과적합 대책 (사용자 승인, `.보고 자료/261112_9차보고/PRISM_개선/성능개선_가설·계획.md`): --holdout n (train에서 범주마다 목록 끝 n개를 떼어 [hold]로만 평가 — 설정 · 스텝 수 고르기용,
#    [val] = test는 기록만 하고 고르는 데 쓰지 않음) · --dropout · --wd · --lin_path (Semantic 안 원 신호 선형 경로) · --save_steps (model_step<N>.pt)
#  이전 기준선(prism_nop_feat · value)을 다시 학습하려면 --arch res --sem_clip back --var_heads csr
import os, sys, math, time, argparse, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, '.'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from omegaconf import OmegaConf
from prism import Prism, prism_losses, load_encoder, check_load
from polite import Throttle

CLASSES = {'02691156': 'airplane', '02828884': 'bench', '02933112': 'cabinet', '02958343': 'car', '03001627': 'chair', '03211117': 'display',
           '03636649': 'lamp', '03691459': 'loudspeaker', '04090263': 'rifle', '04256520': 'sofa', '04379243': 'table', '04401088': 'telephone',
           '04530566': 'watercraft'}
SYN = sorted(CLASSES)
FRAMES = list(range(2, 8))

p = argparse.ArgumentParser()
p.add_argument('--repo', required=True); p.add_argument('--data_root', required=True); p.add_argument('--tgt', required=True)
p.add_argument('--subs', default='sub-0001,sub-0002'); p.add_argument('--out_dir', required=True)
p.add_argument('--init_ckpt', default='')   # 쓰지 않음 (예전 공유 ViT용, 이전 스크립트가 넘겨도 되게 남김)
p.add_argument('--bs', type=int, default=8); p.add_argument('--max_step', type=int, default=20000); p.add_argument('--lr', type=float, default=1e-4)
p.add_argument('--warmup', type=int, default=500); p.add_argument('--workers', type=int, default=8)
p.add_argument('--lam_tok', type=float, default=1.0); p.add_argument('--lam_proto', type=float, default=1.0)
p.add_argument('--lam_var', type=float, default=1.0); p.add_argument('--lam_subj', type=float, default=0.1)
p.add_argument('--film', type=int, default=1, choices=[0, 1])   # 0: ablation — Perceptive FiLM 끔 (P 빼기 = --lam_subj 0 --film 0)
p.add_argument('--print_every', type=int, default=20); p.add_argument('--val_every', type=int, default=1000); p.add_argument('--save_every', type=int, default=2000)
p.add_argument('--limit', type=int, default=0); p.add_argument('--resume', action='store_true')
p.add_argument('--var_mode', default='feat', choices=['feat', 'value'])   # Variational → Aggregate 입력: LayerNorm 특징 / 실제 값 임베딩
p.add_argument('--sem_clip', default='front', choices=['front', 'back'])   # front: CLIP Projection이 Semantic 경로 앞 (11-06 구조도) / back: 이전 곁가지
p.add_argument('--sem_pool', default='attn', choices=['attn', 'mean'])
p.add_argument('--v_patch', type=int, default=1)   # 12-01 S-2: 0이면 디코더 메모리에서 Variational patch 토큰 빼기 (V cross-attention 없음, --var_heads none과 같이)
p.add_argument('--front', default='full', choices=['full', 'none', 'branch'])   # A40: 앞단(Temporal Stem · SV Encoder) 빼기
p.add_argument('--sem_read', default='both', choices=['both', 'lin', 'cnx', 'dcv', 'dcvg'])   # A70 · A71: Semantic 읽기 (prism.set_sem_read)
p.add_argument('--sem_block', type=int, default=0)   # 11-30 S-1: Semantic (+) 뒤 벡터 잔차 블록 개수 (LN → FFN, 마지막 0 초기화), 0이면 지금 그대로   # 11-30 F-4: mean = Semantic attention pooling 대신 파라미터 없는 패치 평균
p.add_argument('--var_heads', default='sr', choices=['sr', 'csr', 'sil', 'view', 'shape', 'none'])   # 11-30 F-4: none = Variational head(Shape Head) · L_var · Aggregate 없음   # sr: Scale + 3D 크기 비율 (11-06) / csr: 이전 Center · Scale · Rotate / sil · view: 변하는 정보 (11-09)
p.add_argument('--view_tgt', default='')      # sil · view 정답 npz (build_view_targets.py)
p.add_argument('--arch', default='fig', choices=['fig', 'res'])   # fig: 11-06 구조도 Temporal Stem · SV Encoder / res: 이전 구현
p.add_argument('--per_subject', type=int, default=1, choices=[1])   # 피험자별 ViT · S · V만 지원 (11-04 사용자 결정). 기록용으로 args에 남김 (build_from_ckpt가 확인)
p.add_argument('--temporal', type=int, default=1, choices=[1])     # Temporal Stem 항상 사용. 기록용
p.add_argument('--fold', default='')       # 'k/n': train에서 i % n == k 물체를 뺌 (교차 학습). 비우면 전부
p.add_argument('--enc_path', default='')                # 11-12: 피험자 공통 인코더 파일 하나 (UKB 사전학습 등). 주면 --enc_dir 대신 씀
p.add_argument('--feat_norm', type=int, default=0, choices=[0, 1])   # 인코더 출력 표준화 (피험자 · 위치 · 차원별, 학습 물체 통계)
p.add_argument('--in_norm', type=int, default=0, choices=[0, 1])   # 인코더 입력 프레임별 z-score
p.add_argument('--enc_dir', default='')               # <enc_dir>/subNN_encoder.pt (MinD-3D++ 피험자별 공개 가중치의 인코더)
p.add_argument('--holdout', type=int, default=0)        # 11-12: > 0이면 train 범주마다 목록 끝 n개를 학습에서 빼고 [hold]로 평가
p.add_argument('--dropout', type=float, default=0.0)    # Mixed Features · 디코더 입력 · 디코더 안
p.add_argument('--wd', type=float, default=0.01)        # AdamW weight decay (이전 값 0.01)
p.add_argument('--lin_path', type=int, default=0, choices=[0, 1])   # Semantic 안 원 신호 선형 경로
p.add_argument('--vit_lin', type=int, default=0)   # Semantic 안 ViT 출력 선형 읽기 (위치 유지), 값 = 패치당 줄인 차원 r (0 = 끔)
p.add_argument('--mem', default='cat', choices=['cat', 'branch'])   # 11-13: branch = Semantic attention pooling 벡터 1개 + Variational patch 토큰 + 갈래별 cross-attention (prism.py 맨 위)
p.add_argument('--sv_enc', type=int, default=1, choices=[0, 1])     # 0: SV Encoder 빼기
p.add_argument('--v_center', type=int, default=0, choices=[0, 1])   # 1: (branch) patch 토큰을 프레임 평균 + 프레임별 변화량으로 나눠 줌
p.add_argument('--sem_loc', type=int, default=0, choices=[0, 1, 2, 4, 8, 16])   # 11-15 A: (branch) Semantic 위치 토큰 g×g개를 토큰 1개에 더해 줌 (0 = 끔)
p.add_argument('--lam_nce', type=float, default=0.0)    # 11-15 C: > 0이면 출력 토큰 물체 간 대비 손실 (배치 InfoNCE, 유사도 = 토큰마다 cos 평균, 같은 물체 다른 표본은 음성에서 뺌)
p.add_argument('--nce_temp', type=float, default=0.02)
p.add_argument('--v_pool', type=int, default=1, choices=[1, 2, 4, 8])   # (branch) patch 토큰을 이웃 k×k끼리 평균 (2 → 프레임당 64개)
p.add_argument('--stop_step', type=int, default=0)            # A28 12-21: >0이면 학습률 스케줄은 max_step 기준 그대로 두고 이 step에서 멈춤 (model_final = 그 step)
p.add_argument('--save_steps', default='')              # '5000,10000': 그 스텝에서 model_step<N>.pt (학습 가중치만)
p.add_argument('--lin_norm', type=int, default=0, choices=[0, 1])   # 11-19 C-1: --lin_path 입력을 프레임마다 0 아닌 픽셀 z-score (in_norm과 같은 식)
p.add_argument('--polite', type=float, default=0)   # 11-17: > 0이면 같은 GPU 다른 사람 SM%를 이 값 이상으로 유지하게 스텝 사이 쉼 (polite.py)
p.add_argument('--region_w', type=int, default=0, choices=[0, 1])   # 11-20 (b): 공통 영역 가중 (prism.RegionWeight) — S · V가 피험자 간 공통 영역을 더 보게
p.add_argument('--region_prior', default='')   # 11-20: prep_region_prior.py 출력 npz (영역별 공통성 사전값, train 물체만). 없으면 모든 영역 같은 가중에서 시작
p.add_argument('--rw_lo', type=float, default=0.3); p.add_argument('--rw_hi', type=float, default=0.7)   # 11-20: 사전값을 옮길 초기 가중 범위 (사용자 승인: 0.3 ~ 0.7, 사전값은 방향만)
p.add_argument('--lam_rw', type=float, default=0.01)   # 11-20: 피험자별 조정 d의 L2 (클수록 피험자 공통 가중에 묶임)
p.add_argument('--tok_views', type=int, default=1); p.add_argument('--tok_dir', default=''); p.add_argument('--tok_view_sample', type=int, default=0, choices=[0, 1]); p.add_argument('--g12_init', default='')   # 12-07 G-12: 정답 토큰 = <tok_dir>/v2 ~ v7/<uid>.npy 6뷰(영상 프레임 38 ~ 134) · 뷰 번호 임베딩 · 1이면 표본마다 뷰 하나를 뽑음(0 = 6뷰 전부의 손실 평균) · 이 체크포인트 전체에서 시작해 디코더 · 출력층 · query · type_emb · 뷰 임베딩만 학습. 기본 = 종전
p.add_argument('--match_in', default='bank', choices=['bank', 'sem'])   # 12-07 P-10: sem = Match to Bank만 Semantic 출력 공간(고르기 Bank), Bank · ΔS · Profile · FiLM은 --bank_in 그대로. --p9_init이면 S-3의 bank_lin · bank_bn을 살리고 고정, 고르기 투영 · τ 등 P-9 범위만 학습
p.add_argument('--bank_in', default='perc', choices=['perc', 'sv']); p.add_argument('--p9_init', default=''); p.add_argument('--p9_freeze', type=int, default=0, choices=[0, 1])   # 12-07 P-9: Bank 입력 = [Semantic 출력 ; Appearance 출력](sv) · 이 체크포인트에서 시작(bank_* 빼고) · Perceptive 단 + 디코더만 학습(FiLM 0에서 다시)
p.add_argument('--bank', type=int, default=0, choices=[0, 1]); p.add_argument('--bank_c', type=int, default=32); p.add_argument('--bank_lam', type=float, default=0.9); p.add_argument('--bank_temp', type=int, default=0, choices=[0, 1])   # P-5b: 학습되는 온도 τ (처음 0.07, weight decay 없음)   # 11-28 P-5 Perceptive Bank (기준 객체 = train 전부)
p.add_argument('--lam_app', type=float, default=0.0)   # 11-28 F-1: > 0이면 Statistic Regressor(prism.AppHead) + L_app 가중치
p.add_argument('--app_in', default='all', choices=['all', 'v', 'vit'])   # 12-21 A28: vit = ViT 다음 토큰
#   # 11-29 F-3: Statistic Regressor 입력 (all = Mixed 1024, v = Variational 384)
p.add_argument('--lam_bri', type=float, default=0.0); p.add_argument('--bri_tgt', default=''); p.add_argument('--a19_init', default='')   # 12-08 A-19: Semantic 밝기 머리 가중치 · 정답 npz(keys · bri(표준화) · ok) · 이 체크포인트 전체에서 시작(밝기 머리만 새로, FiLM 그대로)
p.add_argument('--app_tgt', default='')   # F-1 정답 npz (prep_app_target.py: keys · app [N, 2] · ok)
p.add_argument('--comp_sel', type=int, default=0, choices=[0, 1])   # 11-28 M-1: 갈래별 채널 gate(Component Selector)로 성분 고르기 (자르기 대신)
p.add_argument('--lam_sel', type=float, default=1e-3)   # M-1 희소 손실 λ · mean(g)
p.add_argument('--seed', type=int, default=-1)   # 11-10: ≥ 0이면 torch · numpy · random 시드 고정 (반복 실험용), -1이면 이전처럼 고정 안 함
a = p.parse_args()
if a.seed >= 0:
    import random; random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
os.makedirs(a.out_dir, exist_ok=True)
VT, a.vdim = {}, 0
if a.var_heads in ('sil', 'view', 'shape'):                                          # uid → ([6, vdim], ok)
    _z = np.load(a.view_tgt); _y = _z[a.var_heads].astype(np.float32); _ok = _z[a.var_heads + '_ok']
    VT = {str(k).split('/')[-1]: (_y[i], bool(_ok[i])) for i, k in enumerate(_z['keys'])}; a.vdim = int(_y.shape[-1])
    print(f'[view] {a.var_heads} 정답 {len(VT)}개 (정상 {int(_ok.sum())}), vdim {a.vdim}', flush=True)
APP = {}
if a.lam_app > 0:                                                                    # 11-28 F-1: uid → (질감 PC1 · PC2, ok)
    _z = np.load(a.app_tgt); APP = {str(k).split('/')[-1]: (_z['app'][i].astype(np.float32), bool(_z['ok'][i])) for i, k in enumerate(_z['keys'])}
    print(f'[app] 질감 PC 정답 {len(APP)}개 (정상 {int(_z["ok"].sum())})', flush=True)
BRI = {}
if a.lam_bri > 0:                                                                    # 12-08 A-19: uid → (표준화한 GT 밝기, ok)
    _z = np.load(a.bri_tgt); BRI = {str(k).split('/')[-1]: (np.float32(_z['bri'][i]), bool(_z['ok'][i])) for i, k in enumerate(_z['keys'])}
    print(f'[bri] 밝기 정답 {len(BRI)}개 (정상 {int(_z["ok"].sum())})', flush=True)
dev = 'cuda'
SUBS = a.subs.split(',')


def rot_target(az_deg, elev_deg=30.0):
    """영상 카메라 자세 → 물체 회전(카메라 기준): Rx(고도) · Rz(−방위)."""
    t, e = math.radians(-az_deg), math.radians(elev_deg)
    Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(e), -math.sin(e)], [0, math.sin(e), math.cos(e)]])
    return (Rx @ Rz).astype(np.float32)


def ratio_target(uid):
    f = f'{a.tgt}/voxels/{uid}.npy'
    if not os.path.exists(f): return np.zeros(3, np.float32), False                  # 복셀 없는 물체 (소파 1개) → 손실에서 뺌
    occ = np.unpackbits(np.load(f))[:64 ** 3].reshape(64, 64, 64)
    ext = [(lambda nz: (nz.max() - nz.min() + 1) / 64 if len(nz) else 0.0)(np.nonzero(occ.any(axis=tuple(j for j in range(3) if j != ax)))[0]) for ax in range(3)]
    return np.array(ext, np.float32), True


def tok_target(uid):   # G-12: 6뷰 정답 [V, 1374, 1024], tok_view_sample이면 표본마다 뷰 하나 [1374, 1024] + view_idx
    if a.tok_view_sample:
        j = int(np.random.randint(a.tok_views)); return {'cond_tokens': torch.from_numpy(np.load(f'{a.tok_dir}/v{j + 2}/{uid}.npy')), 'view_idx': j}
    return {'cond_tokens': torch.from_numpy(np.stack([np.load(f'{a.tok_dir}/v{j + 2}/{uid}.npy') for j in range(a.tok_views)]))}


OBJ = {}   # 물체 이름 → 번호 (Bank 기준 객체 번호, ShapeSet이 작업자를 띄우기 전에 채움)


def load_item(si, k):
    syn, uid = k.split('/')
    x = np.load(os.path.join(a.data_root, SUBS[si], 'npy_data', k + '.npy')).astype(np.float32)[FRAMES]
    t = np.load(f'{a.tgt}/targets/{uid}.npz'); vf = [min(191, round(19.2 * f)) for f in FRAMES]
    return {'fmri': torch.from_numpy(x), 'frame_idx': torch.tensor(FRAMES), 'cls': SYN.index(syn), 'subj': si, 'obj': OBJ[k],
            **(tok_target(uid) if a.tok_views > 1 else {'cond_tokens': torch.from_numpy(np.load(f'{a.tgt}/dino/{uid}.npy'))}),
            'center': torch.from_numpy(np.stack([t['cx'][vf], t['cy'][vf]], -1)), 'scale': torch.from_numpy(t['scale'][vf]),
            'rot': torch.from_numpy(np.stack([rot_target(float(t['az_deg'][j])) for j in vf])), 'name': k,
            **(lambda r: {'ratio': torch.from_numpy(r[0]), 'ratio_ok': r[1]})(ratio_target(uid) if a.var_heads == 'sr' else (np.zeros(3, np.float32), False)),
            **(lambda v: {'vt': torch.from_numpy(v[0]), 'vt_ok': v[1]})(VT.get(uid, (np.zeros((len(FRAMES), max(a.vdim, 1)), np.float32), False))),
            **({'app': torch.from_numpy(APP.get(uid, (np.zeros(2, np.float32), False))[0]), 'app_ok': APP.get(uid, (None, False))[1]} if APP else {}),
            **({'bri': torch.tensor(BRI.get(uid, (np.float32(0), False))[0]), 'bri_ok': BRI.get(uid, (None, False))[1]} if BRI else {})}


class ShapeSet(Dataset):
    def __init__(self, split):
        src = 'train' if split == 'hold' else split
        ids = [l.strip() for l in open(os.path.join(a.data_root, 'annotations', f'core_{src}_list.txt')) if l.strip()]
        if a.holdout > 0 and src == 'train':                                         # 범주마다 목록 끝 n개 = 검증 물체 (학습에서 뺌)
            by = {}
            for k in ids: by.setdefault(k.split('/')[0], []).append(k)
            H = {k for v in by.values() for k in v[-a.holdout:]}
            ids = [k for k in ids if (k in H) == (split == 'hold')]
        if split == 'train' and a.fold:
            fk, fn = map(int, a.fold.split('/')); ids = [k for i, k in enumerate(ids) if i % fn != fk]   # 목록 순서 기준 (infer_prism.py --fold와 같음)
        ids = [k for k in ids if os.path.exists(f'{a.tgt}/dino/{k.split("/")[1]}.npy')]
        ids = ids[:a.limit] if a.limit else ids
        for k in ids: OBJ.setdefault(k, len(OBJ))
        self.items = [(si, k) for si, s in enumerate(SUBS) for k in ids
                      if os.path.exists(os.path.join(a.data_root, s, 'npy_data', k + '.npy'))]
        print(f'[{split}] {len(ids)} objects × {len(SUBS)} subjects = {len(self.items)}', flush=True)
        have = {si for si, _ in self.items}
        assert len(have) == len(SUBS), f'[{split}] fMRI 데이터가 없는 피험자: {[s for i, s in enumerate(SUBS) if i not in have]}'
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return load_item(*self.items[i])


@torch.no_grad()
def build_prototypes():
    import open_clip
    m, _, _ = open_clip.create_model_and_transforms('ViT-H-14', pretrained='laion2b_s32b_b79k')
    tok = open_clip.get_tokenizer('ViT-H-14')
    m = m.to(dev).eval()
    f = m.encode_text(tok([f'a 3D object of {CLASSES[s]}' for s in SYN]).to(dev)).float()
    del m; torch.cuda.empty_cache()
    return torch.nn.functional.normalize(f, dim=-1)


cfg = OmegaConf.load(os.path.join(a.repo, 'configs', 'mind3d_pp.yaml'))
assert a.enc_path or a.enc_dir, '--enc_dir 또는 --enc_path'
ENC_PATHS = [a.enc_path] * len(SUBS) if a.enc_path else [f'{a.enc_dir}/sub{s[-2:]}_encoder.pt' for s in SUBS]
enc = [load_encoder(a.enc_path, cfg)] * len(SUBS) if a.enc_path else [load_encoder(pth, cfg) for pth in ENC_PATHS]
print(f'[init] 피험자별 encoder {len(enc)}개: {ENC_PATHS}', flush=True)
if a.bank:
    assert a.holdout == 0 and not a.fold and not a.limit, 'P-5 Bank는 기준 객체 = train 전부 (holdout · fold · limit 없이)'
    BANK_K = len([k for k in (l.strip() for l in open(os.path.join(a.data_root, 'annotations', 'core_train_list.txt'))) if k and os.path.exists(f'{a.tgt}/dino/{k.split("/")[1]}.npy')])
else: BANK_K = 0
model = Prism(enc, n_classes=len(SYN), n_subjects=len(SUBS), var_mode=a.var_mode, arch=a.arch, sem_clip=a.sem_clip, var_heads=a.var_heads,
              vdim=a.vdim, film=bool(a.film), dropout=a.dropout, lin_path=bool(a.lin_path), in_norm=bool(a.in_norm), feat_norm=bool(a.feat_norm), vit_lin=a.vit_lin, mem=a.mem, sv_enc=bool(a.sv_enc), v_center=bool(a.v_center), v_pool=a.v_pool, sem_loc=a.sem_loc, lin_norm=bool(a.lin_norm), region_w=bool(a.region_w), region_prior=(np.load(a.region_prior)['prior'] if a.region_prior else None), rw_range=(a.rw_lo, a.rw_hi), comp_sel=bool(a.comp_sel), bank=BANK_K, bank_c=a.bank_c, bank_lam=a.bank_lam, app_head=a.lam_app > 0, bank_temp=bool(a.bank_temp), bank_in=a.bank_in, app_in=a.app_in, sem_pool=a.sem_pool, sem_block=a.sem_block, v_patch=bool(a.v_patch), n_views=a.tok_views, match_in=a.match_in, bri_head=a.lam_bri > 0); model.set_front(a.front); model.set_sem_read(a.sem_read); model = model.to(dev)
STATE = lambda: model.trainable_state_dict()
model.prototypes.copy_(build_prototypes())
P9_TRAIN = (('match_lin.', 'match_bn.') if a.match_in == 'sem' else ('bank_lin.', 'bank_bn.')) + ('bank_t', 'subj_proj.', 'subj_cls.', 'film.', 'dec.', 'tok_out.', 'query', 'type_emb') + (('bri.',) if a.lam_bri > 0 else ())   # P-9 학습 범위 (나머지 고정)
if a.p9_init:   # P-9: 최종 인코더에서 시작. bank_* · sv_*는 새 입력이라 새로, FiLM은 0에서 다시
    _sd = torch.load(a.p9_init, map_location='cpu', weights_only=False)['model']; _sd = {k: v for k, v in _sd.items() if not k.startswith(('bank_', 'sv_') if a.match_in != 'sem' else ('bank_t', 'match_', 'sm_'))}   # P-10: perceptive Bank(bank_lin · bank_bn · bank_h)는 S-3 그대로
    _r = model.load_state_dict(_sd, strict=False); _miss = [k for k in _r.missing_keys if not k.startswith(('encoders.', 'bank_', 'sv_', 'match_', 'sm_'))]
    assert not _miss and not _r.unexpected_keys, f'P-9 불러오기: 없음 {_miss[:5]} · 남음 {_r.unexpected_keys[:5]}'
    with torch.no_grad(): torch.nn.init.zeros_(model.film.weight); torch.nn.init.zeros_(model.film.bias)
    print(f'[P-9] {a.p9_init}에서 시작 (bank_* 새로, FiLM 0) · Bank 입력 {a.bank_in}', flush=True)
if a.a19_init:   # 12-08 A-19: P-10 체크포인트 전체에서 시작 (밝기 머리만 새로)
    assert not a.p9_init and a.p9_freeze, '--a19_init은 --p9_freeze 1과, --p9_init 없이'
    _r = model.load_state_dict(torch.load(a.a19_init, map_location='cpu', weights_only=False)['model'], strict=False); _miss = [k for k in _r.missing_keys if not k.startswith(('encoders.', 'bri.'))]
    assert not _miss and not _r.unexpected_keys, f'A-19 불러오기: 없음 {_miss[:5]} · 남음 {_r.unexpected_keys[:5]}'
    print(f'[A-19] {a.a19_init}에서 시작 (밝기 머리만 새로)', flush=True)
if a.p9_freeze:
    for n_, q in model.named_parameters(): q.requires_grad = n_.startswith(P9_TRAIN)
    _FROZEN = [m for n_, m in model.named_children() if not n_.startswith(P9_TRAIN)]
    _tr0 = model.train
    def _train(mode=True):   # 고정 모듈은 늘 평가 모드 (BN 통계 · dropout 그대로)
        _tr0(mode)
        for m in _FROZEN: m.eval()
        return model
    model.train = _train
    P9SUM = lambda: float(sum(q.detach().double().abs().sum() for n_, q in model.named_parameters() if not n_.startswith(P9_TRAIN)))
    _p9s0 = P9SUM(); print(f'[P-9] 학습 {sum(q.numel() for q in model.parameters() if q.requires_grad) / 1e6:.1f}M · 고정 가중치 절댓값 합 {_p9s0:.6f}', flush=True)
G12_TRAIN = ('dec.', 'tok_out.', 'query', 'type_emb', 'view_emb')   # G-12 학습 범위 (Transformer Decoder · 출력층 + 뷰 임베딩, 나머지 P-9 그대로 고정)
if a.g12_init:
    assert not a.p9_init and not a.p9_freeze, '--g12_init은 --p9_init · --p9_freeze 없이'
    _r = model.load_state_dict(torch.load(a.g12_init, map_location='cpu', weights_only=False)['model'], strict=False)
    _miss = [k for k in _r.missing_keys if not k.startswith('encoders.') and k != 'view_emb']
    assert not _miss and not _r.unexpected_keys, f'G-12 불러오기: 없음 {_miss[:5]} · 남음 {_r.unexpected_keys[:5]}'
    for n_, q in model.named_parameters(): q.requires_grad = n_.startswith(G12_TRAIN)
    _FROZEN = [m for n_, m in model.named_children() if not n_.startswith(G12_TRAIN)]
    _tr0 = model.train
    def _train(mode=True):   # 고정 모듈은 늘 평가 모드
        _tr0(mode)
        for m in _FROZEN: m.eval()
        return model
    model.train = _train
    P9SUM = lambda: float(sum(q.detach().double().abs().sum() for n_, q in model.named_parameters() if not n_.startswith(G12_TRAIN)))
    _p9s0 = P9SUM(); print(f'[G-12] {a.g12_init}에서 시작 · 학습 {sum(q.numel() for q in model.parameters() if q.requires_grad) / 1e6:.1f}M · 고정 가중치 절댓값 합 {_p9s0:.6f} · 정답 {a.tok_views}뷰 {a.tok_dir} (뷰 하나씩 {a.tok_view_sample})', flush=True)
params = [q for q in model.parameters() if q.requires_grad]
rw_params = [q for n_, q in model.named_parameters() if n_.startswith('rw.')]   # 11-20: 영역 가중은 weight decay 없이 (사전값이 decay로 지워지지 않게, 피험자별 조정은 lam_rw로 묶음)
if rw_params:
    params = [q for q in params if all(q is not r_ for r_ in rw_params)]
    _w = model.rw.region('s', torch.arange(len(SUBS), device=dev))[0]; print(f'[region_w] 공통 영역 가중 (S · V 따로, 피험자별 조정 L2 {a.lam_rw:g}) | 사전값 {a.region_prior or "없음"} | 초기 가중 범위 {float(_w.min()):.2f} ~ {float(_w.max()):.2f}', flush=True)
nd_params = [q for n_, q in model.named_parameters() if n_ == 'bank_t']   # P-5b: 온도는 weight decay 없이 (decay가 t를 0, τ를 1로 끌지 않게)
if nd_params: params = [q for q in params if all(q is not r_ for r_ in nd_params)]
print(f'trainable {sum(q.numel() for q in params) / 1e6:.1f}M, subjects {SUBS}, bs {a.bs}, steps {a.max_step}', flush=True)
opt = torch.optim.AdamW([{'params': params}] + ([{'params': rw_params, 'weight_decay': 0.0}] if rw_params else []) + ([{'params': nd_params, 'weight_decay': 0.0}] if nd_params else []), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1, s / a.max_step))))
class BalancedBatches(torch.utils.data.Sampler):
    """배치마다 피험자를 같은 수로 (bs / 피험자 수). 한 바퀴 = 가장 적은 피험자 기준."""
    def __init__(self, items, bs):
        self.by = {}
        for i, (si, _) in enumerate(items): self.by.setdefault(si, []).append(i)
        assert bs % len(self.by) == 0, f'bs {bs}는 피험자 수 {len(self.by)}의 배수여야 함'
        self.per = bs // len(self.by); self.n = min(len(v) for v in self.by.values()) // self.per
    def __len__(self): return self.n
    def __iter__(self):
        perm = {s: np.random.permutation(v) for s, v in self.by.items()}
        for b in range(self.n):
            yield [int(i) for s in sorted(perm) for i in perm[s][b * self.per:(b + 1) * self.per]]



train_set = ShapeSet('train')
tl = DataLoader(train_set, batch_sampler=BalancedBatches(train_set.items, a.bs), num_workers=a.workers, persistent_workers=True)
vl = DataLoader(ShapeSet('test'), batch_size=a.bs, shuffle=False, num_workers=a.workers)
hl = DataLoader(ShapeSet('hold'), batch_size=1, shuffle=False, num_workers=a.workers) if a.holdout > 0 else None
SAVE_STEPS = {int(x) for x in a.save_steps.split(',') if x.strip()}
step = 0; latest = f'{a.out_dir}/model_latest.pt'
if a.resume and os.path.exists(latest):
    ck = torch.load(latest, map_location='cpu'); check_load(model, ck['model'])   # 구조 옵션이 다르면 멈춤
    opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); step = ck['step']; print('resumed', step, flush=True)
if a.feat_norm and step == 0 and not a.p9_init and not a.g12_init and not a.a19_init:                                                        # 학습 물체(검증 물체 뺀 것)로 인코더 출력 평균 · 표준편차 (프레임 2~7 각각을 표본으로)
    with torch.no_grad():
        for si in range(len(SUBS)):
            ks = [k for s_, k in train_set.items if s_ == si]; n = 0; s1 = torch.zeros(257, 1024, device=dev, dtype=torch.float64); s2 = torch.zeros_like(s1)
            for i in range(0, len(ks), 16):
                x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, SUBS[si], 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in ks[i:i + 16]])).to(dev)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    t = model.encode_frames(x, torch.full((len(x),), si, dtype=torch.long, device=dev)).float().flatten(0, 1).double()
                s1 += t.sum(0); s2 += (t * t).sum(0); n += len(t)
            mu = s1 / n; model.feat_mu[si] = mu.float(); model.feat_sd[si] = ((s2 / n - mu * mu).clamp_min(0).sqrt() + 1e-6).float()
            print(f'[feat_norm] {SUBS[si]} 표본 {n} · 평균 |mu| {float(mu.abs().mean()):.3f} · 평균 sd {float(model.feat_sd[si].mean()):.3f}', flush=True)
if a.bank and step == 0:                                                             # P-5 Bank 시작: 원문 '첫 관측에서 초기화, 모두 찬 뒤 사용'을 학습 앞으로 모음 — (피험자, 기준 객체) 전부를 처음 파라미터로 한 번 통과
    assert max(OBJ[k] for _, k in train_set.items) == BANK_K - 1, 'train 물체 번호가 Bank 순서와 다름'
    model.train(); _t = time.time()
    if a.bank_in == 'sv' or a.match_in == 'sem':   # P-9: Bank 입력 (P-10: 고르기 Bank 입력 sem_vec) [sem_vec ; var_vec]의 피험자별 평균 · 표준편차 (train 물체)
        with torch.no_grad():
            for si in range(len(SUBS)):
                ks = [k for s_, k in train_set.items if s_ == si]; R_ = []
                for i in range(0, len(ks), 16):
                    x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, SUBS[si], 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in ks[i:i + 16]])).to(dev)
                    fi = torch.tensor(FRAMES, device=dev).expand(len(x), -1)
                    with torch.autocast('cuda', dtype=torch.bfloat16): R_.append(model(x, fi, torch.full((len(x),), si, dtype=torch.long, device=dev), bank_init=True)['sv_raw'].float())
                R_ = torch.cat(R_); (model.sm_mu if a.match_in == 'sem' else model.sv_mu)[si] = R_.mean(0); (model.sm_sd if a.match_in == 'sem' else model.sv_sd)[si] = R_.std(0) + 1e-6
        _mu, _sd_ = (model.sm_mu, model.sm_sd) if a.match_in == 'sem' else (model.sv_mu, model.sv_sd); print(f'[P-9/P-10] Bank(고르기) 입력 표준화 통계 · 평균 |mu| {float(_mu.abs().mean()):.3f} · 평균 sd {float(_sd_.mean()):.3f}', flush=True)
    with torch.no_grad():
        for si in range(len(SUBS)):
            ks = [k for s_, k in train_set.items if s_ == si]
            for i in range(0, len(ks), 16):
                x = torch.from_numpy(np.stack([np.load(os.path.join(a.data_root, SUBS[si], 'npy_data', k + '.npy')).astype(np.float32)[FRAMES] for k in ks[i:i + 16]])).to(dev)
                fi = torch.tensor(FRAMES, device=dev).expand(len(x), -1)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    _o = model(x, fi, torch.full((len(x),), si, dtype=torch.long, device=dev), bank_init=True); hc = _o['bank_cur']
                idx = torch.tensor([OBJ[k] for k in ks[i:i + 16]], device=dev); model.bank_h[si, idx] = hc.float(); model.bank_ok[si, idx] = True
                if 'match_cur' in _o: model.match_h[si, idx] = _o['match_cur'].float(); model.match_ok[si, idx] = True   # P-10
    _ok = model.bank_ok.float().mean(1).tolist()
    print(f'[bank] 기준 객체 {BANK_K} × 피험자 {len(SUBS)} 채움 (D {model.bank_h.shape[-1]}, λ {a.bank_lam}) · 피험자별 찬 비율 {[round(v, 3) for v in _ok]} · {time.time() - _t:.0f}s · 균등 w 엔트로피 = ln K = {math.log(BANK_K):.3f}, 균등 최댓값 = 1/K = {1 / BANK_K:.5f}', flush=True)
W = dict(tok=a.lam_tok, proto=a.lam_proto, var=a.lam_var, subj=a.lam_subj)
KEYS = ['tok_mse', 'tok_cos', 'proto', 'proto_acc', 'center', 'scale', 'rot', 'ratio', 'vt', 'subj', 'subj_acc']
if a.lam_nce > 0: KEYS += ['tok_nce', 'tok_nce_acc']
if a.comp_sel: KEYS += ['sel']
if a.lam_app > 0: KEYS += ['app']
if a.lam_bri > 0: KEYS += ['bri']
if a.bank: KEYS += ['w_ent', 'w_max', 'r_mean', 'tau']
log = open(f'{a.out_dir}/train_log.csv', 'a')
if os.path.getsize(f'{a.out_dir}/train_log.csv') == 0:
    log.write('step,split,total,' + ','.join(KEYS) + ',lr\n')


def to_dev(b):
    out = {k: (v.to(dev, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b.items()}
    out['prototypes'] = model.prototypes; return out


TERMS = {'tok': lambda L: W['tok'] * (L['tok_mse'] + L['tok_cos']), 'sem': lambda L: W['proto'] * L['proto'],
         'var': lambda L: W['var'] * (L['center'] + L['scale'] + L['rot'] + L['ratio'] + L['vt']), 'subj': lambda L: W['subj'] * L['subj'],
         'nce': lambda L: a.lam_nce * L.get('tok_nce', 0.0),
         'app': lambda L: a.lam_app * L.get('app', 0.0),   # 11-28 F-1
         'bri': lambda L: a.lam_bri * L.get('bri', 0.0),   # 12-08 A-19
         'sel': lambda L: (a.lam_sel * L.get('sel', 0.0)) if a.comp_sel else 0.0}   # 11-28 M-1


def tok_nce(out, b):
    """11-15 C: 예측 i와 정답 j의 유사도 = 토큰마다 cos 평균 → 온도 τ로 CE (정답 = 자기 물체). 같은 물체의 다른 표본(다른 피험자)은 음성에서 뺌.
    평균(범주 템플릿)에 가까운 출력은 같은 범주 다른 물체와 구분이 안 돼 손실이 큼 → 물체마다 다른 출력을 내게 함"""
    p = torch.nn.functional.normalize(out['cond_tokens'].float(), dim=-1).flatten(1); g = torch.nn.functional.normalize(b['cond_tokens'].float(), dim=-1).flatten(1)
    S = p @ g.t() / out['cond_tokens'].shape[1]; o = b['obj']; o = o if torch.is_tensor(o) else torch.tensor([hash(x) for x in o], device=S.device)
    eye = torch.eye(len(S), dtype=torch.bool, device=S.device); S = S.masked_fill((o[:, None] == o[None]).to(S.device) & ~eye, -1e4)
    lg = S / a.nce_temp; y = torch.arange(len(S), device=S.device)
    return torch.nn.functional.cross_entropy(lg, y), (lg.argmax(-1) == y).float().mean()



def total_loss(L):
    return sum(f(L) for f in TERMS.values())


def write(split, L, tot):
    log.write(f'{step},{split},{tot:.5f},' + ','.join(f'{float(L.get(k, 0.0)):.5f}' for k in KEYS) + f',{sched.get_last_lr()[0]:.3e}\n'); log.flush()


@torch.no_grad()
def validate(loader=None, tag='val'):
    loader = loader or vl; model.eval(); acc = {}; per = {}; rows = []   # A39: hold는 물체 하나씩 → 물체별 값 저장
    for bi, b in enumerate(loader):
        b = to_dev(b)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(b['fmri'], b['frame_idx'], b['subj'], view_idx=b.get('view_idx'))
        L = prism_losses(out, b)
        if a.bank: L['w_ent'], L['w_max'], L['r_mean'], L['tau'] = out['bank_w_ent'], out['bank_w_max'], out['bank_r_mean'], out['bank_tau']
        if a.lam_nce > 0 and len(b['cls']) > 1: L['tok_nce'], L['tok_nce_acc'] = tok_nce(out, b)
        for k, v in L.items(): acc.setdefault(k, []).append(float(v))
        hit = ((out['sem_clip'].float() @ model.prototypes.t()).argmax(-1) == b['cls']).float()
        for si in b['subj'].unique().tolist(): per.setdefault(si, []).extend(hit[b['subj'] == si].tolist())
        if tag == 'hold':   # A39
            assert len(b['cls']) == 1; k_ = loader.dataset.items[bi][1]; rows.append(f"{step},{k_},{float(L['tok_mse']):.6f},{float(L['tok_cos']):.6f},{float(L['proto']):.6f},{int(hit[0])}\n")
    L = {k: float(np.mean(v)) for k, v in acc.items()}
    tot = float(total_loss(L)); write(tag, L, tot)
    if rows:   # A39
        f_ = f'{a.out_dir}/hold_perobj.csv'; new_ = not os.path.exists(f_)
        with open(f_, 'a') as h_: h_.write(('step,key,tok_mse,tok_cos,proto,hit\n' if new_ else '') + ''.join(rows))
    print(f'[{tag}] step {step} total {tot:.4f} tok_cos {L["tok_cos"]:.4f} proto_acc {L["proto_acc"]:.3f} '
          f'rot {L["rot"]:.4f} ratio {L["ratio"]:.4f} vt {L["vt"]:.4f} subj_acc {L["subj_acc"]:.3f} '
          + (f'w_ent {L["w_ent"]:.3f} w_max {L["w_max"]:.5f} r {L["r_mean"]:.3f} tau {L["tau"]:.4f} ' if a.bank else '')
          + '| 피험자별 범주 ' + ' '.join(f'{SUBS[k][-2:]}:{np.mean(v):.3f}' for k, v in sorted(per.items())), flush=True)
    model.train(); return L


def validate_all():
    validate()
    if hl is not None: validate(hl, 'hold')



th = Throttle(a.polite); t0 = time.time(); model.train(); done = step >= a.max_step; ep = step // max(1, len(tl))
while not done:
    ep += 1
    for b in tl:
        b = to_dev(b)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(b['fmri'], b['frame_idx'], b['subj'], bank_idx=b['obj'] if a.bank else None, view_idx=b.get('view_idx'))
        L = prism_losses(out, b)
        if a.bank: L['w_ent'], L['w_max'], L['r_mean'], L['tau'] = out['bank_w_ent'].detach(), out['bank_w_max'].detach(), out['bank_r_mean'].detach(), out['bank_tau']
        if a.lam_nce > 0: L['tok_nce'], L['tok_nce_acc'] = tok_nce(out, b)
        tot = total_loss(L)
        if rw_params: tot = tot + a.lam_rw * model.rw.reg()
        opt.zero_grad(set_to_none=True); tot.backward(); torch.nn.utils.clip_grad_norm_(params + rw_params + nd_params, 1.0); opt.step(); sched.step(); step += 1; th.step()
        if step % a.print_every == 0:
            write('train', L, float(tot))
            print(f'[ep {ep}] step {step}/{a.max_step} total {float(tot):.4f} tok_mse {float(L["tok_mse"]):.4f} tok_cos {float(L["tok_cos"]):.4f} '
                  f'proto {float(L["proto"]):.3f} proto_acc {float(L["proto_acc"]):.3f} rot {float(L["rot"]):.4f} ratio {float(L["ratio"]):.4f} '
                  f'vt {float(L["vt"]):.4f} '
                  f'subj_acc {float(L["subj_acc"]):.3f} ' + (f'w_ent {float(L["w_ent"]):.3f} w_max {float(L["w_max"]):.5f} r {float(L["r_mean"]):.3f} tau {float(L["tau"]):.4f} ' if a.bank else '') + f'lr {sched.get_last_lr()[0]:.2e} mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB {time.time() - t0:.0f}s {th.tag()}', flush=True)
        if step % a.val_every == 0: validate_all()
        if step in SAVE_STEPS:
            torch.save({'model': STATE(), 'step': step, 'args': vars(a), 'subs': SUBS, 'classes': SYN, 'enc_paths': ENC_PATHS}, f'{a.out_dir}/model_step{step}.pt'); print(f'saved model_step{step}.pt', flush=True)
        if a.stop_step and step >= a.stop_step: done = True
        if a.save_every > 0 and (step % a.save_every == 0 or step >= a.max_step or done):   # A71: --save_every 0이면 model_latest를 안 씀 (model_final만, 디스크 여유가 적을 때)
            torch.save({'model': STATE(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step, 'args': vars(a),
                        'subs': SUBS, 'classes': SYN, 'enc_paths': ENC_PATHS}, latest + '.tmp')
            os.replace(latest + '.tmp', latest); print(f'saved step {step}', flush=True)
        if step >= a.max_step or done: done = True; break
validate_all()
torch.save({'model': STATE(), 'step': step, 'args': vars(a), 'subs': SUBS, 'classes': SYN, 'enc_paths': ENC_PATHS}, f'{a.out_dir}/model_final.pt')
if rw_params:                                                                      # 11-20: 영역 가중 정성 · 정량 자동 저장 (사용자 요구)
    try:
        from dump_region_w import dump; dump(f'{a.out_dir}/model_final.pt')
    except Exception as e: print('[region_w] 저장 실패:', e, flush=True)
if a.p9_freeze or a.g12_init: _p9s1 = P9SUM(); print(f'[P-9] 고정 가중치 절댓값 합 시작 {_p9s0:.6f} → 끝 {_p9s1:.6f} ({"같음" if _p9s0 == _p9s1 else "다름!"})', flush=True)
print(f'TRAIN_DONE step {step} {time.time() - t0:.0f}s', flush=True)
