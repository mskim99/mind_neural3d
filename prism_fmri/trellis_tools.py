# PRISM TRELLIS 도구 (meshgen_tools venv, Pro6000 GPU 1). 실행 위치 /home/oem/jhj/meshgen_tools
#  dino : 자극 영상 프레임 → TRELLIS 자체 전처리(preprocess_image: alpha bbox × 1.2 crop, 518², 검은 배경) + get_cond
#         → 조건 토큰 [1374, 1024] (DINOv2 ViT-L/14-reg x_prenorm + layer_norm) → <tgt>/dino/<uid>.npy (fp16)
#         흰 배경 영상이라 rembg 대신 min(RGB) < 235 를 alpha로 넣음
#  gen  : 예측 조건 토큰 <pred>/<name>.npy → TRELLIS 1·2단계 flow (이미지 인코딩 대신 예측 토큰) → GLB
#       sampler는 TRELLIS 기본값 그대로 (25 steps, cfg 5.0, neg_cond = 0 토큰)
#  gscheck: gen과 같은 생성(같은 seed) 후 TRELLIS 내부 Gaussian 렌더 색 vs to_glb가 구운 텍스처 색 비교 → <out>/gscheck.jsonl + <out>/<name>_gs.png
#         (GLB 굽는 단계에서 색이 어두워지는지 확인용, 10-30)
#  --slat_pred <폴더>: 외형 단계 분리 (11-09). 1단계(형상, SS)는 --pred 토큰, 2단계(외형, SLat)는 이 폴더의 같은 이름 토큰을 조건으로 씀 (gen · gscheck)
#  --slat_t0 t (0 < t < 1, --slat_pred와 같이): 외형 단계 SDEdit (11-09, prior 0단계). 예측 토큰으로 만든 SLat을 정규화 공간에서 시점 t까지 노이즈를 넣고
#       (x_t = (1 − t)·x0 + (σmin + (1 − σmin)·t)·ε, TRELLIS FlowEulerSampler와 같은 식) --slat_pred 조건으로 t → 0까지 같은 sampler(sample_once, 같은 step 표 · cfg)로 되돌림
#       t = 1이면 보통 외형 분리와 같음. t가 작을수록 예측 SLat을 더 남김
#  --slat_text <json> (11-09, 외형 = 텍스트판): 1단계(형상, SS)는 --pred 토큰, 2단계(외형, SLat)는 TRELLIS 텍스트판(--text_model)의 SLat flow가
#       json의 문장({이름: "a chair"})을 CLIP 텍스트 조건으로 생성. 디코더는 이미지판 것 (텍스트판도 image-large의 VAE를 씀 → 시작할 때 정규화 · 디코더 일치 확인)
#  ss    (11-10 B안 3단계): 조건 토큰 → TRELLIS 1단계(형상) flow만 → SS 잠재 z [8, 16³] → <out>/z/<name>.npy (fp16)
#         + 디코더 점유 64³ (> 0) → <out>/occ/<name>.npy (np.packbits). 배치 --bs, 나눠 돌리기 --shard i/n
#  ssdec : <pred>/*.npy의 SS 잠재 → 디코더 점유 → <out>/occ/<name>.npy (prior 생성물 확인용)
#  yawsel (11-11, GT 없이 방향 고르기): <frames>/<이름>/{0..n-1}.png = 생성물을 자극 카메라(거리 1.5 · FOV 56 · 고도 30)로 방위 0 · 360/n · …에서 렌더(RGBA)
#         → dino와 같은 전처리 · get_cond → <pred>/<이름>.npy(예측 토큰 = 자극 프레임 0 DINO 흉내)와 토큰별 cos 평균 → 가장 비슷한 방위 φ
#         → 고칠 수평 회전 = −φ (render.py 카메라 방위는 반시계, yaw_check.py 각도와 같은 방향) → <out>/yawsel.json
#  sm_120에서 xformers 기본 커널(FA3)이 오류 → op 미지정 호출만 CUTLASS로 보냄 (run_trellis.py와 같은 처리, 계산식 동일)
# 사용: python trellis_tools.py dino --frames <tgt>/frames --out <tgt>/dino [--view 0]
#       python trellis_tools.py gen --pred <tokens 폴더> --out <glb 폴더> [--seed 42]
#       python trellis_tools.py gscheck --pred <tokens 폴더> --out <폴더> [--names <uid 목록 txt>]
import os, sys, glob, time, argparse
import numpy as np
p = argparse.ArgumentParser()
p.add_argument('mode', choices=['dino', 'gen', 'gscheck', 'ss', 'ssdec', 'yawsel'])
p.add_argument('--nview', type=int, default=12)   # yawsel: 방위 0 · 360/n · … 렌더 개수
p.add_argument('--bs', type=int, default=8); p.add_argument('--shard', default='0/1')   # ss
p.add_argument('--frames'); p.add_argument('--pred'); p.add_argument('--out', required=True)
p.add_argument('--view', type=int, default=0); p.add_argument('--seed', type=int, default=42); p.add_argument('--limit', type=int, default=0)
p.add_argument('--trellis_repo', default='/home/oem/jhj/meshgen_tools/repo/third_party/TRELLIS')
p.add_argument('--slat_pred', default='')   # 비우면 두 단계 모두 --pred 토큰
p.add_argument('--slat_t0', type=float, default=1.0)   # < 1이면 외형 단계 SDEdit
p.add_argument('--names', default='')   # gscheck: 이 목록의 이름만
p.add_argument('--slat_text', default='')   # 외형 = 텍스트판, {이름: 문장} json
p.add_argument('--text_model', default='microsoft/TRELLIS-text-base')
p.add_argument('--txt_ft', default='')   # 12-16 A11: 텍스트판 2단계 외형 flow(slat_flow_txt_dit_B)에 LoRA 합친 가중치(a11_train.py ft_*.pt, 키 blocks.N.cross_attn.to_q · to_kv.weight) 덮어씀. 기본 = 원래 가중치
p.add_argument('--slat_mix', default='')   # 12-03 A-7 (받은 문서 Appearance 방식): {이름: {"plus": 문장, "minus": 문장, "w": π⁺ − π⁻}} → 외형 단계 조건 = m + w·d (m = (c⁺ + c⁻)/2, d = (c⁺ − c⁻)/2, c = 텍스트 인코더 토큰열 77개 그대로), neg_cond는 TRELLIS 그대로(null_cond). --slat_text와 같이, 없는 이름은 종전 문장
p.add_argument('--slat_steer', default='')   # 11-28 V-8 ㉥ (SemanticSlider3D식 속도 차이 조향, --slat_text와 같이): {이름: {"plus": 문장, "minus": 문장, "alpha": α}}
p.add_argument('--ss_ft', default='')   # 12-01 G-1b: 형상 flow(sparse_structure_flow_model)에 미세조정 가중치(v4_train.py ft_*.pt, cross-attention + norm2) 덮어씀. 기본 = 원래 가중치
p.add_argument('--ss_thr', type=float, default=0.0)   # 12-02 G-5: 1단계 구조 디코더 점유 문턱 (logit > 문턱, 기본 0 = TRELLIS 그대로). gen(--pred 경로) · ss · ssdec · gen --ss_z에 적용
p.add_argument('--ss_cfg', type=float, default=None)   # 12-02 G-5: 1단계(형상 flow) CFG 세기 덮어쓰기 (기본 None = pipeline.json 값 그대로 5.0, 구간 · step은 그대로)
p.add_argument('--ss_ft_mix', type=float, default=1.0)   # 12-01 G-1c: 미세조정한 키만 θ = (1 − m) · θ원래 + m · θ미세조정 (1.0 = 지금 동작)
p.add_argument('--ss_guide', default='ft', choices=['ft', 'uncond_frz', 'guide_frz'])   # 12-03 G-6: 형상 CFG에서 얼린 가중치를 쓸 곳. ft = 지금 동작(전부 미세조정) / uncond_frz = v조건(미세) + s·[v조건(미세) − v무조건(얼린)] / guide_frz = v조건(미세) + s·[v조건(얼린) − v무조건(얼린)]. --ss_ft와 같이
#   외형 단계 스텝마다 v = v_CFG(기준 문장) + α · [v(plus) − v(minus)] (차이에는 CFG 배율을 곱하지 않음, 모든 스텝). α = 0이거나 이름이 없으면 기준 그대로
p.add_argument('--steer_runs', default='')   # 11-30 V-18: 한 번 띄워 여러 조향 세트 생성 {태그: {이름: 조향}} → <out>/<태그>/<이름>/<이름>.glb (--slat_text와 같이, --slat_steer 대신)
#   조향 항목은 {"plus", "minus", "alpha"} 하나 또는 {"branches": [{"plus", "minus", "alpha"}, …]} (V-18 여러 갈래: v = v_CFG + Σ_k α_k · [v(plus_k) − v(minus_k)])
#   11-30 V-18b 이미지 쌍 갈래: {"img_plus": [[png, op], …], "img_minus": [[png, op], …], "alpha": α, "scale": s} (op = raw · sharp · blur)
#     d_img = 평균_i [v_img(x_t, t, c⁺_i) − v_img(x_t, t, c⁻_i)], v_img = 이미지판(image-large) 외형 flow, c = dino 모드와 같은 전처리(흰 배경 문턱값 alpha) + get_cond
#     → v = v_CFG(텍스트판) + α · s · d_img (이미지판 · 텍스트판 v를 섞는 것은 원 논문에 없는 조합 — 두 판의 SLat 정규화 · 디코더가 같은 것은 시작할 때 확인)
#   STEER_NORM_LOG=<jsonl>: 스텝 · 갈래마다 ‖차이‖(α · s 곱하기 전) 기록 (V-18b 짧은 확인: ‖d_img‖ / ‖d_text‖ 비)
p.add_argument('--snap', default='')   # gen (12-07 Q-1): 비우면 지금 동작. 예 '0,45' → 생성물 Gaussian을 그 방위들(도)에서 렌더해 <out>/<이름>/{0,1}.png
p.add_argument('--snap_els', default=''); p.add_argument('--snap_alpha', type=int, default=0)   # 12-09 A-21: 뷰마다 고도(쉼표, 비우면 --snap_el) · 1이면 알파 포함 RGBA 저장(흰 · 검은 배경 두 번 렌더)
p.add_argument('--snap_el', type=float, default=30); p.add_argument('--snap_r', type=float, default=1.5); p.add_argument('--snap_fov', type=float, default=56)   # 자극 카메라(거리 1.5 · FOV 56 · 고도 30, yawsel 설명과 같은 값)
p.add_argument('--save_occ', type=int, default=0)   # gen (12-07 G-11): 1이면 1단계 구조 점유도 <out>/<이름>/occ.npy로 저장. --pred 토큰이 [N, 1374, 1024](N > 1)면 형상 단계 다중 이미지(stochastic)
p.add_argument('--gen_names', default='')   # gen: 이 목록(줄마다 이름)의 것만 생성
p.add_argument('--pool', type=int, default=0)   # dino: 1이면 토큰 [1374, 1024] 대신 token_util.pool 요약 [54, 1024]만 저장 (V 시점 특징 정답용, 11-09)
p.add_argument('--thr', type=int, default=235)   # dino: 물체 알파 문턱값 min(RGB) < thr (11-28 V-8 ㉣: 16×16 흐릿한 그림은 물체가 옅어 245)
p.add_argument('--alpha_frames', default='')   # 12-07 A-14: dino에서 물체 알파(min RGB < thr)를 이 폴더의 같은 그림(예: 원본 컬러 프레임)으로 잼 — 흑백으로 바꾼 그림도 원본과 같은 물체 영역. 비우면 지금 동작
p.add_argument('--rembg', type=int, default=0)   # dino: 1이면 흰 배경 문턱값 대신 TRELLIS preprocess_image의 rembg로 배경 제거 (unCLIP 생성 이미지용, 11-09)
p.add_argument('--ss_init', default='')   # 12-08 G-14 · N-1 (5090: 같은 출발점 위 seed 여러 개): {이름: {"z": 형상 잠재 [8,16³] npy, "t0": t0}} — 그 물체는 형상 flow를 z_t0 = (1 − t0) z + (σ_min + (1 − σ_min) t0) ε에서 시작해 t0 → 0만 원래 조건 · CFG · step 비율로 적분 (sdedit와 같은 시간 정의). 없는 이름은 종전 그대로
p.add_argument('--ss_g3d', default='')   # 12-09 G-19: {이름: 목표 Uni3D 임베딩 npy} — 1단계 표본화 중 스텝마다 ẑ0 → g → 1 − cos(g(ẑ0), 목표) 기울기로 z_t 이동(앞 ss_guide_frac 스텝만, 기울기 표준편차로 정규화)
p.add_argument('--ss_g3d_g', default=''); p.add_argument('--ss_g3d_s', type=float, default=0.0); p.add_argument('--ss_g3d_frac', type=float, default=0.6)
p.add_argument('--ss_only', type=int, default=0)   # 12-08 G-14 t0 고르기: 1이면 gen에서 1단계만 → <out>/<이름>/occ.npy (외형 · GLB 없음)
p.add_argument('--ss_z', default='')   # gen (11-10, B 3단계): 1단계(형상)를 건너뛰고 이 폴더의 형상 잠재 z [8,16³] → 디코더 > 0 → coords. 외형은 --slat_text 필수, 각 z 옆 흰 배경 스냅샷 png도 저장
p.add_argument('--ss_noise', default='cuda', choices=['cuda', 'cpu'])   # ss (11-12, 판정 1c): cpu면 TRELLIS sample_sparse_structure처럼 CPU에서 noise를 뽑아 옮김 → bs 1 · 같은 seed면 gen의 1단계 z와 같음
p.add_argument('--z32', type=int, default=0)   # ss: 1이면 z를 fp16으로 줄이지 않고 그대로 저장 (V-4c, --pred 경로와 같은 점유를 얻으려고)
p.add_argument('--seed_map', default='')   # 12-09 G-20s: {이름: seed} json — 그 물체는 이 seed로 시작(없는 이름은 --seed)
p.add_argument('--occ_in', default='')   # 12-09 G-20s: <폴더>/<이름>.npy(packbits 64³ 점유, --save_occ 형식)가 있으면 1단계를 돌리지 않고 그 점유를 좌표로 써서 외형 단계만
p.add_argument('--slat_dense_noise', type=int, default=0)   # 12-12 G-30: 1이면 외형 단계 noise를 물체 seed의 조밀한 noise [C, 64, 64, 64](CPU Generator)에서 칸 위치로 뽑음 → 좌표 종류가 달라도 같은 칸은 같은 noise (텍스트판 --slat_text 경로만)
p.add_argument('--save_raw', type=int, default=0)   # 12-12 G-30: 1이면 to_glb 전 메시 디코더 출력 그대로(같은 z-up → y-up 회전만)를 <od>/<이름>_raw.ply로도 저장
p.add_argument('--app_seed', type=int, default=-1)   # 12-09 G-20s: ≥ 0이면 1단계가 끝난 뒤 외형 단계 직전에 torch.manual_seed(app_seed) 후 1단계 크기 CPU noise [1, C, R³]를 한 번 뽑아 버림 → 외형 noise가 'seed = app_seed로 처음부터 돌린 생성'과 같은 무작위 수에서 시작
p.add_argument('--a14_film', default='')   # 12-18 A14 S3: 텍스트판 외형 flow에 A14 FiLM(a14_s1_train.py film_best.pt) — 외형 단계 v = (TRELLIS CFG 그대로) + s_A · (v_c,A켬 − v_c,A끔), a = --a14_a의 그 물체 [s₁, s₂] (a14_s1_eval.py와 같은 조건별 CFG). 조향과 같이 쓰지 않음
p.add_argument('--a14_a', default=''); p.add_argument('--a14_sA', type=float, default=4.0)
p.add_argument('--snap_only', type=int, default=0)   # 12-18 A14 S3: 1이면 GLB 내보내기(to_glb) 없이 --snap 그림 · 점유만 (끝난 표시 = <od>/snap.done)
p.add_argument('--ss_rng', type=int, default=0)   # gen --ss_z (11-25, V-4c): 1이면 seed 뒤에 형상 단계가 쓰는 CPU noise [1, 8, 16³]를 한 번 뽑아 버림 → 외형 단계 noise가 --pred 경로와 같은 무작위 수에서 시작
p.add_argument('--img_sigma', type=float, default=3.0)   # V-18b op: blur = 가우시안 σ px, sharp = unsharp mask (같은 σ, 150 %) — 원본 1024² 프레임에서 (추정 기본값)
p.add_argument('--model', default='')   # 비우면 HF 캐시의 TRELLIS-image-large 스냅샷 폴더를 직접 씀 (오프라인)
a = p.parse_args()

if a.mode == 'gen':   # 11-28: 생성(약 18 GB)과 평가 텍스처 지표(LPIPS 약 13 GB)를 GPU 0에서 한 번에 하나만 — 같은 잠금 파일 + 잠근 뒤 남은 메모리 확인 (메모리만 보면 둘이 동시에 시작해 OOM)
    import fcntl, subprocess
    _lk = open(os.environ.get('GEN_LOCK', '/home/oem/jhj/MinD-3D++/gpu_heavy.lock' if os.environ.get('CUDA_VISIBLE_DEVICES', '0') in ('', '0') else f"/home/oem/jhj/MinD-3D++/gpu_heavy_gpu{os.environ['CUDA_VISIBLE_DEVICES']}.lock"), 'w'); fcntl.flock(_lk, fcntl.LOCK_EX)   # 11-30 V-18 갈래 동시 실행: GEN_LOCK로 갈래마다 다른 잠금 파일 (Pro6000 96 GB, 남은 메모리 확인은 그대로)  # 12-19 A19: GPU 0 말고는 GPU별 잠금 (두 GPU 생성이 서로 기다리지 않게)
    _dev = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    while int(subprocess.check_output(['nvidia-smi', '-i', _dev, '--query-gpu=memory.free', '--format=csv,noheader,nounits']).split()[0]) < 19000: time.sleep(20)

os.environ.setdefault('SPCONV_ALGO', 'native')
# 서버 meshgen venv에는 flash_attn이 없음 → TRELLIS attention 백엔드를 xformers로 (기본값 flash_attn이면 모델 로드 실패)
os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import torch
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
sys.path.insert(0, a.trellis_repo)
# torch.hub.load('facebookresearch/dinov2', …)는 캐시가 있어도 GitHub에 브랜치를 물어봄 → 가끔 HTTP 504로 GLB 0개 (11-09 sub-0008)
#  → 캐시 폴더가 있으면 source='local'로 (같은 코드 · 같은 가중치 캐시, 네트워크 안 씀)
_hub_load = torch.hub.load
def _hub_load_local(repo, model, *args, **kw):
    d = os.path.join(torch.hub.get_dir(), repo.replace('/', '_') + '_main')
    if isinstance(repo, str) and not os.path.isdir(repo) and os.path.isdir(d) and kw.get('source', 'github') == 'github':
        kw.pop('trust_repo', None); kw.pop('force_reload', None); kw.pop('skip_validation', None); kw['source'] = 'local'
        return _hub_load(d, model, *args, **kw)
    return _hub_load(repo, model, *args, **kw)
torch.hub.load = _hub_load_local
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline

if not a.model:
    snaps = sorted(glob.glob(os.path.join(os.environ.get('HF_HOME', ''), 'hub', 'models--microsoft--TRELLIS-image-large', 'snapshots', '*', 'pipeline.json')))
    a.model = os.path.dirname(snaps[-1]) if snaps else 'microsoft/TRELLIS-image-large'
print('model', a.model, flush=True)
pipe = TrellisImageTo3DPipeline.from_pretrained(a.model)
if a.mode == "yawsel": pipe.models = {"image_cond_model": pipe.models["image_cond_model"]}   # 12-11 AB-3p/P-12: yawsel은 DINO 조건만 씀 → 생성과 같은 GPU에서 돌 때 메모리 줄임(결과 같음)
pipe.cuda()
if a.ss_ft:   # G-1b: 키 'fm.blocks.N....'(v4_train Flow 래퍼) → 'blocks.N....', 원래 dtype으로
    _fm = pipe.models['sparse_structure_flow_model']; _sd = _fm.state_dict(); _ft = torch.load(a.ss_ft, map_location='cpu'); _hit = {}
    if a.ss_guide != 'ft': import copy; SS_FRZ = copy.deepcopy(_fm).eval()   # G-6: 미세조정 덮어쓰기 전 얼린 형상 flow 사본
    for _k, _v in _ft.items():
        _kk = _k[3:] if _k.startswith('fm.') else _k
        assert _kk in _sd and _sd[_kk].shape == _v.shape, f'형상 flow에 없는 키 / 모양 다름: {_k}'
        _hit[_kk] = (_sd[_kk].float().cpu() * (1 - a.ss_ft_mix) + _v.float() * a.ss_ft_mix).to(_sd[_kk].dtype)
    assert _hit, '미세조정 키가 하나도 안 맞음'
    _d0 = sum(float((_sd[k].float().cpu() - v.float()).abs().mean()) for k, v in _hit.items()) / len(_hit)
    _fm.load_state_dict(_hit, strict=False)
    print('형상 flow 미세조정', a.ss_ft, '| 섞기', a.ss_ft_mix, '| 바꾼 키', len(_hit), '/', len(_sd), '| 예:', sorted(_hit)[:2], '| 원래와 평균 차', round(_d0, 6), flush=True)
if a.ss_guide != 'ft':   # G-6: 형상 sampler(guidance 구간 mixin)의 _inference_model만 바꿈 — 구간 밖은 지금처럼 v조건(미세조정)
    assert a.ss_ft, '--ss_guide는 --ss_ft와 같이'
    from trellis.pipelines.samplers.flow_euler import FlowEulerSampler
    _smp = pipe.sparse_structure_sampler; assert _smp is not pipe.slat_sampler and hasattr(_smp, '_inference_model')
    def _ss_inf(model, x_t, t, cond, neg_cond, cfg_strength, cfg_interval, **kw):
        v = lambda m, c: FlowEulerSampler._inference_model(_smp, m, x_t, t, c, **kw)
        pc = v(model, cond)
        if not (cfg_interval[0] <= t <= cfg_interval[1]): return pc
        if a.ss_guide == 'uncond_frz': return (1 + cfg_strength) * pc - cfg_strength * v(SS_FRZ, neg_cond)
        return pc + cfg_strength * (v(SS_FRZ, cond) - v(SS_FRZ, neg_cond))
    _smp._inference_model = _ss_inf; print('형상 CFG 갈래', a.ss_guide, '(얼린 사본 사용)', flush=True)
if a.ss_cfg is not None:   # G-5: 형상 단계 CFG 세기만 바꿈
    pipe.sparse_structure_sampler_params = {**pipe.sparse_structure_sampler_params, 'cfg_strength': a.ss_cfg}; print('형상 CFG 세기 덮어씀', a.ss_cfg, flush=True)
for f in ('preprocess_image', 'get_cond', 'sample_sparse_structure', 'sample_slat', 'decode_slat'):
    assert hasattr(pipe, f), f'TRELLIS API에 {f} 없음'
print('기본 sampler', pipe.sparse_structure_sampler_params, pipe.slat_sampler_params, type(pipe.slat_sampler).__name__, flush=True)
TP, PROMPT = None, {}
if a.slat_text:
    import json
    from trellis.pipelines import TrellisTextTo3DPipeline
    PROMPT = json.load(open(a.slat_text, encoding='utf-8'))
    TP = TrellisTextTo3DPipeline.from_pretrained(a.text_model); TP.cuda()
    if a.txt_ft:   # A11: 텍스트판 외형 flow에 범주 LoRA 합친 가중치
        _ft = TP.models['slat_flow_model']; _sdt = _ft.state_dict(); _w = torch.load(a.txt_ft, map_location='cpu'); _hit = {}
        for _k, _v in _w.items():
            assert _k in _sdt and _sdt[_k].shape == _v.shape, f'텍스트판 외형 flow에 없는 키 / 모양 다름: {_k}'
            _hit[_k] = _v.to(_sdt[_k].dtype)
        _dt = sum(float((_sdt[k].float().cpu() - v.float()).abs().mean()) for k, v in _hit.items()) / len(_hit)
        _ft.load_state_dict(_hit, strict=False); print('A11 텍스트판 외형 LoRA', a.txt_ft, '| 바꾼 키', len(_hit), '/', len(_sdt), '| 원래와 평균 차', round(_dt, 6), flush=True)
    same = {k: bool(np.allclose(np.array(pipe.slat_normalization[k]), np.array(TP.slat_normalization[k]))) for k in ('mean', 'std')}
    dec = {k: bool(all(torch.equal(x, y) for x, y in zip(pipe.models[k].state_dict().values(), TP.models[k].state_dict().values()))) for k in pipe.models if k.startswith('slat_decoder') and k in TP.models}
    print('텍스트판', a.text_model, '| SLat 정규화 같음', same, '| 디코더 같음', dec, '| sampler', TP.slat_sampler_params, '| 문장', len(PROMPT), flush=True)
    assert all(same.values()) and dec and all(dec.values()), '텍스트판과 이미지판의 SLat 공간이 다름 → 외형만 바꿔 끼울 수 없음'
if a.slat_t0 < 1: assert a.slat_pred and hasattr(pipe.slat_sampler, 'sample_once') and hasattr(pipe.slat_sampler, 'sigma_min'), 'SDEdit은 --slat_pred와 FlowEuler sampler 필요'
STEER = {}; CUR = {'name': None}
import json; SSI = json.load(open(a.ss_init, encoding='utf-8')) if a.ss_init else {}   # 12-08 G-14
SSG = json.load(open(a.ss_g3d, encoding='utf-8')) if a.ss_g3d else {}
SEEDMAP = {k: int(v) for k, v in json.load(open(a.seed_map, encoding='utf-8')).items()} if a.seed_map else {}   # 12-09 G-20s   # 12-09 G-19
if SSG:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from g19_g import load_g; G19 = load_g(a.ss_g3d_g); print('G-19 가이던스', len(SSG), '| s', a.ss_g3d_s, '| 앞', a.ss_g3d_frac, flush=True)
import json
MIX = json.load(open(a.slat_mix, encoding='utf-8')) if a.slat_mix else {}
if MIX: assert a.slat_text and not (a.slat_steer or a.steer_runs), '--slat_mix는 --slat_text와 같이, 조향과는 따로'; print('A-7 임베딩 보간', len(MIX), flush=True)
def mix_cond(name):   # A-7: c = m + w·d = π⁺c⁺ + π⁻c⁻ (π⁺ + π⁻ = 1일 때)
    e = MIX.get(name)
    if e is None: return None
    cp, cm = TP.encode_text([e['plus']]), TP.encode_text([e['minus']]); w = float(e['w'])
    return {'cond': (cp + cm) * 0.5 + (cp - cm) * (0.5 * w), 'neg_cond': TP.text_cond_model['null_cond']}
RUNS = None
if a.slat_steer or a.steer_runs:
    import json as _js
    if a.steer_runs: RUNS = _js.load(open(a.steer_runs, encoding='utf-8')); STEER = {'_': 1}
    else: STEER = _js.load(open(a.slat_steer, encoding='utf-8'))
    assert a.slat_text, '--slat_steer · --steer_runs는 --slat_text와 같이'
    from trellis.pipelines.samplers import FlowEulerSampler as _FES
    _smp = TP.slat_sampler; _base_inf = type(_smp)._inference_model
    print('조향', len(STEER), '| sampler', type(_smp).__name__, flush=True)
A14F = None
if a.a14_film:   # 12-18 A14 S3
    import json as _js, torch.nn as _nn
    assert TP is not None and not (a.slat_steer or a.steer_runs or MIX or a.txt_ft), '--a14_film은 --slat_text와 같이, 조향 · 섞기 · txt_ft 없이'
    from trellis.pipelines.samplers import FlowEulerSampler as _FES
    _ck = torch.load(a.a14_film, map_location='cpu'); _hid = _ck['args'].get('hid', 128)
    A14F = _nn.ModuleList([_nn.Sequential(_nn.Linear(2, _hid), _nn.SiLU(), _nn.Linear(_hid, 2 * 768)) for _ in _ck['blocks']]); A14F.load_state_dict({k[4:]: v for k, v in _ck['film'].items()}); A14F.cuda().eval()
    A14A = _js.load(open(a.a14_a)); A14C = {'gb': None}; _fl = TP.models['slat_flow_model']
    def _a14_hook(j):
        def hook(mod, inp, out):
            gb = A14C['gb']
            if gb is None: return out
            g, b = gb[j].chunk(2, -1); return out.replace(out.feats * (1 + g.to(out.feats.dtype)) + b.to(out.feats.dtype))
        return hook
    for _j, _bi in enumerate(_ck['blocks']): _fl.blocks[_bi].register_forward_hook(_a14_hook(_j))
    _smp = TP.slat_sampler; _a14_base = type(_smp)._inference_model
    print('A14 FiLM', a.a14_film, '| 블록', _ck['blocks'], '| s_A', a.a14_sA, '| a', len(A14A), '| sampler', type(_smp).__name__, flush=True)
def set_a14(name):
    if A14F is None: return
    _smp.__dict__.pop('_inference_model', None)
    assert name in A14A, f'A14 a 없음 {name}'
    with torch.no_grad(): gb = [m(torch.tensor(A14A[name], dtype=torch.float32, device='cuda')[None]) for m in A14F]
    def inf(model, x_t, t, cond, **kw):
        v = _a14_base(_smp, model, x_t, t, cond, **kw)
        kw2 = {k: x for k, x in kw.items() if k not in ('neg_cond', 'cfg_strength', 'cfg_interval')}
        vc = _FES._inference_model(_smp, model, x_t, t, cond, **kw2)
        A14C['gb'] = gb
        try: vca = _FES._inference_model(_smp, model, x_t, t, cond, **kw2)
        finally: A14C['gb'] = None
        return v + (vca - vc) * a.a14_sA
    _smp._inference_model = inf
import json
NLOG = open(os.environ['STEER_NORM_LOG'], 'a') if os.environ.get('STEER_NORM_LOG') else None
IMGC = {}
def img_cond(path, op):   # V-18b: 학습 물체 자극 프레임 → (가공) → dino 모드와 같은 전처리 → 이미지판 조건 (같은 것은 한 번만)
    if (path, op) not in IMGC:
        from PIL import ImageFilter
        im = Image.open(path).convert('RGB'); rgb0 = np.asarray(im)
        if op == 'blur': im = im.filter(ImageFilter.GaussianBlur(a.img_sigma))
        elif op == 'sharp': im = im.filter(ImageFilter.UnsharpMask(radius=a.img_sigma, percent=150, threshold=0))
        else: assert op == 'raw', op
        alpha = ((rgb0.min(2) < 235) * 255).astype(np.uint8)
        img = pipe.preprocess_image(Image.fromarray(np.dstack([np.asarray(im), alpha]), 'RGBA'))
        if len(IMGC) < 8: os.makedirs(f'{_out_root}/_pairs', exist_ok=True); img.save(f"{_out_root}/_pairs/{os.path.basename(os.path.dirname(path))}_{os.path.basename(path)[:-4]}_{op}.png")
        with torch.no_grad(): IMGC[(path, op)] = pipe.get_cond([img])['cond']
    return IMGC[(path, op)]
def set_steer(name):
    if not STEER: return
    st = STEER.get(name); _smp.__dict__.pop('_inference_model', None)
    if not st: return
    br = [b for b in (st['branches'] if 'branches' in st else [st]) if 'plus' in b or 'img_plus' in b]
    _need = {int(b['ortho_to']) for b in br if 'ortho_to' in b}   # 12-08 A-18: ortho_to(같은 branches 목록의 번호)가 가리키는 갈래는 α = 0이어도 방향 계산용으로 남김
    _oi = {id(b): i for i, b in enumerate(br)}
    br = [b for i, b in enumerate(br) if float(b.get('alpha', 0)) != 0 or b.get('part_alpha') or i in _need]   # V-18: 갈래 여러 개 (하나면 종전과 같은 계산) / A-1: part_alpha 있으면 alpha 없어도 됨
    _pos = {_oi[id(b)]: j for j, b in enumerate(br)}; ORTH = [(_pos[int(b['ortho_to'])] if 'ortho_to' in b else None) for b in br]
    PP = [TP.encode_text([x]) for x in st.get('part_prompts', [])]   # A-1 ⓓ: 부위마다 기본 문장 (위 칸부터), 속도를 부위 마스크로 섞음
    if not br and not PP: return
    BR = [(('img', [img_cond(*x) for x in b['img_plus']], [img_cond(*x) for x in b['img_minus']]) if 'img_plus' in b else ('txt', TP.encode_text([b['plus']]), TP.encode_text([b['minus']])),
           float(b.get('alpha', 1.0)) * float(b.get('scale', 1.0)), b.get('part_alpha')) for b in br]
    FMI = pipe.models['slat_flow_model']
    def part_idx(x_t, P):   # A-1: SLat 복셀을 높이(좌표 z = 위, TRELLIS to_glb가 z-up → y-up)로 P칸, 0 = 맨 위 칸 (a1_targets.py 칸 순서와 같음). 경계는 딱 자름
        z = x_t.coords[:, 3].float(); lo, hi = z.min(), z.max() + 1
        return (P - 1) - ((z - lo) / (hi - lo) * P).long().clamp(0, P - 1)
    def inf(model, x_t, t, cond, **kw):
        if PP:
            bi = part_idx(x_t, len(PP)); vs = [_base_inf(_smp, model, x_t, t, c_p, **kw) for c_p in PP]
            v = vs[0].replace(sum(vs[q].feats * (bi == q).to(vs[q].feats.dtype)[:, None] for q in range(len(PP))))
        else:
            v = _base_inf(_smp, model, x_t, t, cond, **kw)
        kw2 = {k: x for k, x in kw.items() if k not in ('neg_cond', 'cfg_strength', 'cfg_interval')}
        DD = []
        for j, ((kind, cp, cm), al, pa) in enumerate(BR):
            if kind == 'txt': d = _FES._inference_model(_smp, model, x_t, t, cp, **kw2) - _FES._inference_model(_smp, model, x_t, t, cm, **kw2)
            else:   # SparseTensor는 0 + 와 나누기를 피함 (기존 코드가 쓰는 − · × 만)
                d = None
                for p_, m_ in zip(cp, cm):
                    e = _FES._inference_model(_smp, FMI, x_t, t, p_, **kw2) - _FES._inference_model(_smp, FMI, x_t, t, m_, **kw2); d = e if d is None else d + e
                d = d * (1.0 / len(cp))
            DD.append(d)
        for j, ((kind, cp, cm), al, pa) in enumerate(BR):
            d = DD[j]; _cos = None
            if ORTH[j] is not None:   # 12-08 A-18: 이 갈래 방향에서 ORTH[j] 갈래 방향 성분을 뺌 (step마다, 복셀 · 채널 전체를 펼친 벡터 기준)
                _s, _b = d.feats.float(), DD[ORTH[j]].feats.float(); _sb = (_s * _b).sum(); _cos = float(_sb / (_s.norm() * _b.norm() + 1e-12))
                d = d.replace((_s - _sb / (_b * _b).sum().clamp_min(1e-12) * _b).to(d.feats.dtype))
            if al == 0 and not pa: continue   # 방향 계산용으로만 남긴 갈래
            if NLOG is not None:
                NLOG.write(json.dumps({'tag': CUR.get('tag'), 'name': name, 'br': j, 'kind': kind, 't': round(float(t), 4), 'd': float(d.feats.float().norm()), 'v': float(v.feats.float().norm()), **({'cos': round(_cos, 4)} if _cos is not None else {})}) + chr(10)); NLOG.flush()
            if pa:   # A-1 ⓒ: 부위마다 α (위 칸부터) — v = v₀ + Σ_p M(p) α_p (v⁺ − v⁻)
                w = torch.tensor(pa, dtype=d.feats.dtype, device=d.feats.device)[part_idx(x_t, len(pa))]
                v = v.replace(v.feats + d.feats * (w * al)[:, None])
            else:
                v = v + d * al
        return v
    _smp._inference_model = inf


def make_cond(c):
    return {'cond': c, 'neg_cond': torch.zeros_like(c[:1])}   # c [N, 1374, 1024]: N = 1 종전 그대로, N > 1 = G-11 다중 이미지(neg_cond는 한 장, TRELLIS run_multi_image와 같음)      # TRELLIS get_cond와 같은 형식 (neg_cond = 0)


def sdedit(slat0, cond2, t0):   # 정규화 공간에서 t0까지 노이즈 → cond2로 t0 → 0 Euler (TRELLIS sampler 그대로)
    fm, smp = pipe.models['slat_flow_model'], pipe.slat_sampler; prm = dict(pipe.slat_sampler_params)
    std = torch.tensor(pipe.slat_normalization['std'])[None].to(slat0.feats.device); mean = torch.tensor(pipe.slat_normalization['mean'])[None].to(slat0.feats.device)
    s = smp.sigma_min; x0 = (slat0.feats - mean) / std
    x = slat0.replace((1 - t0) * x0 + (s + (1 - s) * t0) * torch.randn_like(x0))
    steps, rt = prm.pop('steps', 50), prm.pop('rescale_t', 1.0)          # 없으면 FlowEulerSampler.sample 기본값
    ts = np.linspace(1, 0, steps + 1); ts = rt * ts / (1 + (rt - 1) * ts); ts = [t0] + [float(t) for t in ts if t < t0]
    for t, tp in zip(ts[:-1], ts[1:]):
        x = smp.sample_once(fm, x, t, tp, **cond2, **prm).pred_x_prev
    return x.replace(x.feats * std + mean)


def generate(cond, cond2, z=None):
    _occf = f'{a.occ_in}/{CUR.get("name")}.npy' if a.occ_in else ''
    if _occf and os.path.exists(_occf):   # G-20s: 주어진 1단계 점유 그대로
        _o = np.unpackbits(np.load(_occf))[: 64 ** 3].reshape(64, 64, 64).astype(bool); _c = torch.from_numpy(np.argwhere(_o)).int()
        coords = torch.cat([torch.zeros(len(_c), 1, dtype=torch.int32), _c], 1).cuda()
    elif z is not None:   # TRELLIS sample_sparse_structure의 마지막 줄과 같은 식
        coords = torch.argwhere(pipe.models['sparse_structure_decoder'](z) > a.ss_thr)[:, [0, 2, 3, 4]].int()
        if len(coords) == 0: return None   # 빈 형상 (prior 생성 z) → 호출한 쪽에서 건너뜀
    elif SSG.get(CUR.get('name')):   # 12-09 G-19: 1단계를 TRELLIS sample과 같은 시간표로 직접 돌리며 가이던스 (s = 0이면 기준과 같음)
        fm_ = pipe.models['sparse_structure_flow_model']; r_ = fm_.resolution; smp_ = pipe.sparse_structure_sampler
        tg = torch.nn.functional.normalize(torch.from_numpy(np.load(SSG[CUR['name']])).float().to(pipe.device).flatten(), dim=0)
        x = torch.randn(1, fm_.in_channels, r_, r_, r_).to(pipe.device); prm = dict(pipe.sparse_structure_sampler_params); steps, rt = prm.pop('steps', 50), prm.pop('rescale_t', 1.0)
        ts = np.linspace(1, 0, steps + 1); ts = rt * ts / (1 + (rt - 1) * ts); GL = []
        for k_, (t, tp) in enumerate(zip(ts[:-1], ts[1:])):
            o_ = smp_.sample_once(fm_, x, float(t), float(tp), **cond, **prm); x = o_.pred_x_prev
            with torch.enable_grad():
                z0 = o_.pred_x_0.detach().float().requires_grad_(True); cs = (G19(z0)[0] * tg).sum(); gr, = torch.autograd.grad(1 - cs, z0)
            GL.append(round(float(cs), 4))
            if a.ss_g3d_s > 0 and k_ < a.ss_g3d_frac * steps: x = x - a.ss_g3d_s * (gr / (gr.std() + 1e-8)).to(x.dtype)
        with torch.no_grad(): cf = float((G19(x.float())[0] * tg).sum())
        CUR['guide'] = {'cos_step': GL, 'cos_final': round(cf, 4), 's': a.ss_g3d_s, 'frac': a.ss_g3d_frac}
        coords = torch.argwhere(pipe.models['sparse_structure_decoder'](x) > a.ss_thr)[:, [0, 2, 3, 4]].int()
        if len(coords) == 0: return None
    elif SSI.get(CUR.get('name')):   # 12-08 G-14: 검색한 train 물체 GT 구조 잠재를 출발점으로 (ε는 TRELLIS sample_sparse_structure와 같이 CPU에서 뽑아 옮김)
        e_ = SSI[CUR['name']]; fm_ = pipe.models['sparse_structure_flow_model']; r_ = fm_.resolution; smp_ = pipe.sparse_structure_sampler; t0 = float(e_['t0'])
        z0 = torch.from_numpy(np.load(e_['z'])).float().to(pipe.device)[None]; eps = torch.randn(1, fm_.in_channels, r_, r_, r_).to(pipe.device); s_ = smp_.sigma_min
        x = (1 - t0) * z0 + (s_ + (1 - s_) * t0) * eps; prm = dict(pipe.sparse_structure_sampler_params); steps, rt = prm.pop('steps', 50), prm.pop('rescale_t', 1.0)
        ts = np.linspace(1, 0, steps + 1); ts = rt * ts / (1 + (rt - 1) * ts); ts = [t0] + [float(t) for t in ts if t < t0]
        for t, tp in zip(ts[:-1], ts[1:]): x = smp_.sample_once(fm_, x, t, tp, **cond, **prm).pred_x_prev
        coords = torch.argwhere(pipe.models['sparse_structure_decoder'](x) > a.ss_thr)[:, [0, 2, 3, 4]].int()
        if len(coords) == 0: return None
    elif a.ss_thr == 0 and cond['cond'].shape[0] > 1:   # 12-07 G-11: 토큰 [N, 1374, 1024] → 형상 단계만 TRELLIS run_multi_image 기본(stochastic: step k에 그림 k mod N)
        with pipe.inject_sampler_multi_image('sparse_structure_sampler', cond['cond'].shape[0], pipe.sparse_structure_sampler_params['steps'], mode='stochastic'):
            coords = pipe.sample_sparse_structure(cond, 1)
    elif a.ss_thr == 0:
        coords = pipe.sample_sparse_structure(cond, 1)
    else:   # G-5: TRELLIS sample_sparse_structure와 같은 식(CPU noise → device, 같은 sampler · params), 마지막 문턱만 a.ss_thr
        fm_ = pipe.models['sparse_structure_flow_model']; r_ = fm_.resolution
        noise_ = torch.randn(1, fm_.in_channels, r_, r_, r_).to(pipe.device)
        z_ = pipe.sparse_structure_sampler.sample(fm_, noise_, **cond, **pipe.sparse_structure_sampler_params, verbose=False).samples
        coords = torch.argwhere(pipe.models['sparse_structure_decoder'](z_) > a.ss_thr)[:, [0, 2, 3, 4]].int()
    CUR['coords'] = coords
    if a.ss_only: return {'ss_only': True}
    if a.app_seed >= 0:   # G-20s
        torch.manual_seed(a.app_seed); _fm2 = pipe.models['sparse_structure_flow_model']; torch.randn(1, _fm2.in_channels, _fm2.resolution, _fm2.resolution, _fm2.resolution)
    if TP is not None:
        if a.slat_dense_noise:   # G-30: TRELLIS sample_slat과 같은 식, noise만 조밀 noise에서 칸 위치로
            from trellis.modules import sparse as _sp
            _fmS = TP.models['slat_flow_model']; _g = torch.Generator().manual_seed(SEEDMAP.get(CUR['name'], a.seed))
            _D = torch.randn(_fmS.in_channels, 64, 64, 64, generator=_g); _cc = coords[:, 1:].long().cpu()
            _nz = _sp.SparseTensor(feats=_D[:, _cc[:, 0], _cc[:, 1], _cc[:, 2]].T.contiguous().to(TP.device), coords=coords)
            _s = TP.slat_sampler.sample(_fmS, _nz, **(mix_cond(CUR['name']) or TP.get_cond([cond2])), **TP.slat_sampler_params, verbose=False).samples
            return pipe.decode_slat(_s * torch.tensor(TP.slat_normalization['std'])[None].to(_s.device) + torch.tensor(TP.slat_normalization['mean'])[None].to(_s.device), ['mesh', 'gaussian'])
        slat = TP.sample_slat(mix_cond(CUR['name']) or TP.get_cond([cond2]), coords)   # cond2 = 문장 (A-7 --slat_mix면 두 문장 임베딩 보간)
    elif a.slat_pred and a.slat_t0 < 1:
        slat = sdedit(pipe.sample_slat(cond, coords), cond2, a.slat_t0)
    else:
        slat = pipe.sample_slat(cond2, coords)
    return pipe.decode_slat(slat, ['mesh', 'gaussian'])


def load_conds(name):   # (형상 조건, 외형 조건). --slat_pred 없으면 같은 것, 외형 토큰이 없으면 None
    ld = lambda f: make_cond((lambda t: t if t.ndim == 3 else t[None])(torch.from_numpy(np.load(f)).float().cuda()))   # [1374, 1024] → [1, …] 종전, [N, 1374, 1024]는 그대로 (G-11)
    c1 = ld(f'{a.pred}/{name}.npy')
    if a.slat_text: return c1, PROMPT.get(name)
    if not a.slat_pred: return c1, c1
    f2 = f'{a.slat_pred}/{name}.npy'
    return (c1, ld(f2)) if os.path.exists(f2) else (c1, None)


os.makedirs(a.out, exist_ok=True); t0 = time.time()

if a.mode == 'dino':
    dirs = sorted(d for d in os.listdir(a.frames) if os.path.exists(f'{a.frames}/{d}/{a.view}.png'))[: a.limit or None]
    for i, uid in enumerate(dirs):
        o = f'{a.out}/{uid}.npy'
        if os.path.exists(o): continue
        if a.rembg:   # RGB로 넘기면 TRELLIS가 rembg(u2net)로 배경을 지움
            img = pipe.preprocess_image(Image.open(f'{a.frames}/{uid}/{a.view}.png').convert('RGB'))
        else:
            rgb = np.asarray(Image.open(f'{a.frames}/{uid}/{a.view}.png').convert('RGB'))
            src = np.asarray(Image.open(f'{a.alpha_frames}/{uid}/{a.view}.png').convert('RGB')) if a.alpha_frames else rgb
            alpha = ((src.min(2) < a.thr) * 255).astype(np.uint8)
            img = pipe.preprocess_image(Image.fromarray(np.dstack([rgb, alpha]), 'RGBA'))
        if i == 0: img.save(f'{a.out}/_check_preprocessed.png')
        cond = pipe.get_cond([img])['cond'][0]
        if a.pool:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from token_util import pool as _pool
            cond = _pool(cond[None].float())[0]
        if i == 0: print('cond shape', tuple(cond.shape), cond.dtype, flush=True)
        np.save(o, cond.half().cpu().numpy())
        if (i + 1) % 100 == 0: print(f'[dino {i + 1}/{len(dirs)}] {uid} {time.time() - t0:.0f}s', flush=True)
    print('DINO_DONE', flush=True)
elif a.mode == 'yawsel':
    import json
    names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{a.pred}/*.npy') if os.path.isdir(f'{a.frames}/{os.path.basename(f)[:-4]}'))[: a.limit or None]
    print('yawsel 할 것', len(names), '| 방위', a.nview, flush=True); R = {}
    for i, n in enumerate(names):
        fs = [f'{a.frames}/{n}/{k}.png' for k in range(a.nview)]
        if not all(os.path.exists(f) for f in fs): print('렌더 없음', n, flush=True); continue
        imgs = [pipe.preprocess_image(Image.open(f).convert('RGBA')) for f in fs]
        with torch.no_grad():
            c = pipe.get_cond(imgs)['cond'].float()                                   # [n, 1374, 1024]
            t = torch.from_numpy(np.load(f'{a.pred}/{n}.npy')).float().cuda()[None]
            sc = torch.nn.functional.cosine_similarity(c, t, dim=-1).mean(-1).cpu().numpy()
        k = int(sc.argmax()); phi = 360 * k / a.nview
        R[n] = {'phi': phi, 'yaw_fix': (360 - phi) % 360, 'score': [float(x) for x in sc]}
        if i == 0: imgs[0].save(f'{a.out}/_check_yawsel.png')
        if (i + 1) % 20 == 0: print(f'[yawsel {i + 1}/{len(names)}] {n} φ {phi:.0f} | {np.round(sc, 3).tolist()}', flush=True)
    json.dump(R, open(f'{a.out}/yawsel.json', 'w'), indent=1); print('YAWSEL_DONE', len(R), flush=True)
elif a.mode in ('ss', 'ssdec'):
    dec = pipe.models['sparse_structure_decoder']; os.makedirs(f'{a.out}/occ', exist_ok=True); os.makedirs(f'{a.out}/z', exist_ok=True)
    names = [l.split()[-1] for l in open(a.names) if l.strip()] if a.names else [os.path.basename(f)[:-4] for f in sorted(glob.glob(f'{a.pred}/*.npy'))]
    si, sn = map(int, a.shard.split('/')); names = [n for k, n in enumerate(names[: a.limit or None]) if k % sn == si]
    names = [n for n in names if not os.path.exists(f'{a.out}/occ/{n}.npy')]
    print(a.mode, '할 것', len(names), '| sampler', pipe.sparse_structure_sampler_params, flush=True)
    fm = pipe.models['sparse_structure_flow_model']; R = fm.resolution
    for b in range(0, len(names), a.bs):
        nb = names[b:b + a.bs]
        X = torch.stack([torch.from_numpy(np.load(f'{a.pred}/{n}.npy')).float() for n in nb]).cuda()
        with torch.no_grad():
            if a.mode == 'ss':
                torch.manual_seed(a.seed)
                noise = torch.randn(len(nb), fm.in_channels, R, R, R).cuda() if a.ss_noise == 'cpu' else torch.randn(len(nb), fm.in_channels, R, R, R, device='cuda')
                z = pipe.sparse_structure_sampler.sample(fm, noise, **make_cond(X), **pipe.sparse_structure_sampler_params, verbose=False).samples
            else:
                z = X
            occ = (dec(z) > a.ss_thr)[:, 0].cpu().numpy()
        for j, n in enumerate(nb):
            if a.mode == 'ss': np.save(f'{a.out}/z/{n}.npy', (z[j].float() if a.z32 else z[j].half()).cpu().numpy())
            np.save(f'{a.out}/occ/{n}.npy', np.packbits(occ[j].reshape(-1)))
        if (b // a.bs) % 50 == 0: print(f'[{a.mode} {b + len(nb)}/{len(names)}] 점유 평균 {occ.reshape(len(nb), -1).sum(1).mean():.0f} {time.time() - t0:.0f}s', flush=True)
    print('SS_DONE', flush=True)
elif a.mode == 'gscheck':
    import json
    from trellis.utils import postprocessing_utils, render_utils
    names = [l.split()[-1] for l in open(a.names) if l.strip()] if a.names else [os.path.basename(f)[:-4] for f in sorted(glob.glob(f'{a.pred}/*.npy'))]
    def fg_stats(px):   # px: N×3 (0~255) → 평균 밝기, 평균 채도(max-min)
        return round(float(px.mean()), 1), round(float((px.max(1) - px.min(1)).mean()), 1)
    log = open(f'{a.out}/gscheck.jsonl', 'a')
    for i, name in enumerate(names[: a.limit or None]):
        f = f'{a.pred}/{name}.npy'
        if not os.path.exists(f): print('없음', f, flush=True); continue
        cond, cond2 = load_conds(name)
        if cond2 is None: print('외형 토큰 없음', name, flush=True); continue
        torch.manual_seed(a.seed)
        with torch.no_grad():
            outs = generate(cond, cond2)
        g = outs['gaussian'][0]
        k = render_utils.render_snapshot(g, resolution=512, bg_color=(0, 0, 0), verbose=False)['color']
        w = render_utils.render_snapshot(g, resolution=512, bg_color=(1, 1, 1), verbose=False)['color']
        k = np.stack(k).astype(np.float32); w = np.stack(w).astype(np.float32)
        al = 1 - (w - k).mean(-1) / 255                           # 검은·흰 배경 두 번 렌더로 알파 추정
        m = al > 0.95
        gs = fg_stats(k[m])                                        # 불투명한 곳의 Gaussian 색
        glb = postprocessing_utils.to_glb(g, outs['mesh'][0], simplify=0.95, texture_size=1024, verbose=False)
        tex = np.asarray(glb.visual.material.baseColorTexture.convert('RGB')).reshape(-1, 3).astype(np.float32)
        tx = fg_stats(tex[tex.sum(1) > 0])
        r = {'name': name, 'gauss_mean_chroma': gs, 'tex_mean_chroma': tx, 'opaque_px': int(m.sum())}
        log.write(json.dumps(r) + chr(10)); log.flush(); print(f'[gscheck {i + 1}] {r}', flush=True)
        Image.fromarray(np.concatenate(list(w.astype(np.uint8)), 1)).save(f'{a.out}/{name}_gs.png')
    print('GSCHECK_DONE', flush=True)
else:
    from trellis.utils import postprocessing_utils, render_utils
    if a.ss_z: assert TP is not None, '--ss_z는 --slat_text와 같이'
    files0 = sorted(glob.glob(f'{a.ss_z or a.pred}/*.npy'))[: a.limit or None]
    if a.gen_names: _keep = {l.strip() for l in open(a.gen_names) if l.strip()}; files0 = [f for f in files0 if os.path.basename(f)[:-4] in _keep]
    _out0 = a.out
    _out_root = a.out
    for _tag in (RUNS or [None]):   # V-18 --steer_runs: 태그마다 조향표를 바꿔 끼우고 <out>/<태그>/ 아래에 생성
      if _tag is not None:
        STEER = RUNS[_tag]; CUR['tag'] = _tag; a.out = f'{_out0}/{_tag}'; files = [f for f in files0 if os.path.basename(f)[:-4] in STEER]; print('조향 세트', _tag, len(files), flush=True)
      else: files = files0
      for i, f in enumerate(files):
        name = os.path.basename(f)[:-4]; od = f'{a.out}/{name}'
        if os.path.exists(f'{od}/{name}.glb') or (a.ss_only and os.path.exists(f'{od}/occ.npy')) or (a.snap_only and os.path.exists(f'{od}/snap.done')): continue
        t1 = time.time()
        if a.ss_z:
            cond, cond2, z = None, PROMPT.get(name), torch.from_numpy(np.load(f)).float().cuda()[None]
        else:
            (cond, cond2), z = load_conds(name), None
        if cond2 is None: print('외형 토큰 없음', name, flush=True); continue
        set_steer(name); set_a14(name); CUR['name'] = name
        torch.manual_seed(SEEDMAP.get(name, a.seed))
        if a.ss_z and a.ss_rng:   # TRELLIS sample_sparse_structure: torch.randn(n, C, R, R, R) (CPU) → .to(device)와 같은 소비
            _fm = pipe.models['sparse_structure_flow_model']; torch.randn(1, _fm.in_channels, _fm.resolution, _fm.resolution, _fm.resolution)
        with torch.no_grad():
            outs = generate(cond, cond2, z)
        if outs is None: print('빈 형상', name, flush=True); continue
        if outs.get('ss_only'):   # 12-08: 1단계 점유만
            os.makedirs(od, exist_ok=True); _o = np.zeros((64, 64, 64), bool); _c = CUR['coords'][:, 1:].cpu().numpy(); _o[_c[:, 0], _c[:, 1], _c[:, 2]] = True
            np.save(f'{od}/occ.npy', np.packbits(_o.reshape(-1)))
            if CUR.get('guide'): json.dump(CUR['guide'], open(f'{od}/guide.json', 'w')); CUR['guide'] = None
            print(f'[gen {i + 1}/{len(files)}] {name} {time.time() - t1:.1f}s (1단계만)', flush=True); continue
        os.makedirs(od, exist_ok=True)
        if a.save_raw:   # G-30: 원시 메시 (to_glb 전, 같은 z-up → y-up 회전만)
            import trimesh as _tm; _m = outs['mesh'][0]
            _tm.Trimesh(_m.vertices.cpu().numpy() @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]), _m.faces.cpu().numpy(), process=False).export(f'{od}/{name}_raw.ply')
        if not a.snap_only:
            glb = postprocessing_utils.to_glb(outs['gaussian'][0], outs['mesh'][0], simplify=0.95, texture_size=1024, verbose=False)
            glb.export(f'{od}/{name}.glb')
        if a.snap:   # 12-07 Q-1: TRELLIS 자체 Gaussian 렌더(텍스처 있음) — 방위 a.snap(도) · 고도 a.snap_el · 거리 a.snap_r · FOV a.snap_fov → <od>/{0,1,…}.png (흰 배경), 방향 보정 없음
            _els = [float(v) for v in a.snap_els.split(',')] if a.snap_els else [a.snap_el] * len(a.snap.split(','))
            ex_, in_ = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([float(np.deg2rad(float(v))) for v in a.snap.split(',')], [float(np.deg2rad(v)) for v in _els], a.snap_r, a.snap_fov)
            _w = render_utils.render_frames(outs['gaussian'][0], ex_, in_, {'resolution': 512, 'bg_color': (1, 1, 1)}, verbose=False)['color']
            if a.snap_alpha:   # A-21: 검은 배경 한 번 더 → 알파 = 1 − (흰 − 검)/255 평균, RGB = 검은 배경 값 / 알파 (전경 색)
                _b = render_utils.render_frames(outs['gaussian'][0], ex_, in_, {'resolution': 512, 'bg_color': (0, 0, 0)}, verbose=False)['color']
                for _k, (_iw, _ib) in enumerate(zip(_w, _b)):
                    _al = np.clip(1 - (_iw.astype(np.float32) - _ib.astype(np.float32)).mean(-1) / 255, 0, 1); _rgb = np.clip(_ib.astype(np.float32) / np.maximum(_al, 1e-3)[..., None], 0, 255)
                    Image.fromarray(np.dstack([_rgb, _al * 255]).astype(np.uint8), 'RGBA').save(f'{od}/{_k}.png')
            else:
                for _k, _im in enumerate(_w): Image.fromarray(_im).save(f'{od}/{_k}.png')
        if a.save_occ and CUR.get('coords') is not None:   # G-11: 1단계 구조 점유 64³ (TRELLIS 좌표 그대로) → <od>/occ.npy (np.packbits)
            _o = np.zeros((64, 64, 64), bool); _c = CUR['coords'][:, 1:].cpu().numpy(); _o[_c[:, 0], _c[:, 1], _c[:, 2]] = True
            np.save(f'{od}/occ.npy', np.packbits(_o.reshape(-1)))
        if a.ss_z:
            snap = render_utils.render_snapshot(outs['gaussian'][0], resolution=384, bg_color=(1, 1, 1), verbose=False)['color']
            Image.fromarray(np.concatenate([np.asarray(s) for s in snap[:2]], 1).astype(np.uint8)).save(f'{od}/{name}_snap.png')
        if a.snap_only: open(f'{od}/snap.done', 'w').close()
        print(f'[gen {i + 1}/{len(files)}] {name} {time.time() - t1:.1f}s', flush=True)
    print('GEN_DONE', flush=True)
