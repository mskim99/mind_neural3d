# Base — fMRI → 3D 기준 모델 재현 안내

지금 기준 모델(Base)을 처음부터 다시 만드는 순서와 설정이에요. 가중치 · 데이터 · 결과물은 git에 넣지 않았어요(맨 아래 "가중치 위치" 참고).

## 1. 구성

| 부분 | 내용 | 값 |
|---|---|---|
| 입력 | 피험자 fMRI (fMRI-Shape) | 학습 7명: 1 · 2 · 3 · 5 · 6 · 7 · 8 |
| 인코더 | 7명 공유 학습. UKB 인코더(고정) → Semantic · Appearance · Perceptive 세 갈래 → TRELLIS 조건 토큰 [1374, 1024] | `train_prism.py`, 2단계 (아래 3-①) |
| 생성 1단계 (형상) | TRELLIS-text-base 형상 flow에 조건 토큰 + **피험자별 LoRA** | cross-attention Q · V, r 64 · α 64 |
| 생성 2단계 (외형) | TRELLIS-text-base 문장 조건 "a {예측 범주}" + 조향 두 쌍 | 아래 |
| 조향 ① 세밀함 | "a {c} with fine surface details and patterns" ↔ "a {c} with a smooth plain surface", 물체마다 α = 0.5 · clip(ŝ₁, ±2), 밝기 성분 뺌(`ortho_to 1`) | `f1_steer_json.py` |
| 조향 ② 밝기 | "a dark-colored {c}" → "a light-colored {c}", **β = 0.6**, 모든 물체 같음 | `base_steer_json.py` |
| 가이던스 | 없음 | — |
| 시드 | 42 | — |

## 2. 코드 위치

| 단계 | 파일 |
|---|---|
| 공통 경로 · GPU · CPU 몫 | `scripts/common.sh` |
| 인코더 모델 · 학습 · 추론 | `prism.py` · `train_prism.py` · `infer_prism.py` · `sep_losses.py` · `token_util.py` · `train_calib.py` · `polite.py` (+ 정답 준비 `prep_*.py` · `build_view_targets.py` · `scripts/dino.sh`) |
| 인코더 실행 | `scripts/run_branch.sh` (1차, 이름 `aup_app_v384_noshapehead_semblock_nopatch_bank`) · `scripts/run_s3.sh` · `scripts/run_p10_4090.sh` (2차) |
| 조건 토큰 · 문장 · 세밀함 조향 | `g33_feat.py` (+ `g28_feat.py`) · `text_prompts.py` · `f1_steer_json.py` · `scripts/run_branch_subs.sh` |
| LoRA 정답 · 학습 | `g27_prep.py`(학습 · 검증 목록) · `g30_occ.py make_sn`(공식 방식 점유) · `v4_train.py encz`(구조 잠재) · `v4_train.py train` |
| 생성 | `trellis_tools.py gen` · **`scripts/base/base_gen.sh`** · **`base_steer_json.py`** |
| 평가 | `trellis_tools.py yawsel` · `yaw_apply.py` · `d1_clip.py` · **`scripts/base/base_eval.sh`** (8지표는 저장소 밖 fair_eval `run_eval.sh`) |
| 피험자 한 명 전체 체인 (토큰 → LoRA → 생성) | `scripts/run_g33_5090.sh` · `scripts/run_g33_eval_5090.sh` |

## 3. 처음부터 재현

`$W` = 작업 루트(`common.sh`), `$PR` = 이 폴더. 데이터: `$W/data/fMRI-Shape`, 정답 `$W/data/shape_targets`.

① **인코더**
- 1차: `RUNS=aup_app_v384_noshapehead_semblock_nopatch_bank STEPS=20000 HOLD=0 SAVE=10000 OUT=$W/prism_full bash scripts/run_branch.sh` (bs 14, lr 1e-4, warmup 500)
  - 플래그: `--mem branch --v_pool 2 --sv_enc 1 --lam_app 1.0 --app_in v --app_tgt app_target.npz --var_heads none --sem_block 2 --v_patch 0 --bank 1 --bank_c 32 --bank_lam 0.9`
- 2차: 1차 체크포인트 `args` 그대로 + `--match_in sem --bank_temp 1 --p9_init <1차> --p9_freeze 1 --max_step 5000` (`scripts/run_p10_4090.sh`, GPU · 경로만 바꿔서 실행)
- 기준 체크포인트에 저장된 인자(확인용): `subs` 7명 · `bs 14` · `max_step 5000` · `lr 1e-4` · `warmup 500` · `sem_block 2` · `v_patch 0` · `var_heads none` · `mem branch` · `sv_enc 1` · `v_pool 2` · `bank 1` · `bank_c 32` · `bank_lam 0.9` · `bank_temp 1` · `match_in sem` · `p9_freeze 1` · `lam_app 1.0` · `app_in v` · `seed 1`

② **조건 토큰** (피험자마다, 인코더 얼림): `python g33_feat.py <인코더 ckpt> $W/data/fMRI-Shape $W/MinD-3D sub-000k <train 출력> <test 출력>` → train 1,300 · test 104

③ **문장 · 세밀함 조향** (피험자마다): `infer_prism.py`(예측 범주 · 성분) → `text_prompts.py` → `prompt_text.json`, `f1_steer_json.py --comp components.npz --base prompt_text.json --out steer.json` (`scripts/run_branch_subs.sh`, `scripts/run_s3.sh`의 `evals`와 같은 흐름)

④ **LoRA 정답**
- 목록: `python g27_prep.py <annotations> <zgt> <out>` → 학습 1,169 · 검증 130 (test 104와 겹침 0)
- 공식 방식 점유: `python g30_occ.py make_sn <목록> <메시> <점 20만 복셀> <출력 voxels> <core_train_list> <통계 json>`
- 구조 잠재: `python v4_train.py encz --tgt <정답> --out z_off --trellis_repo <TRELLIS>`

⑤ **LoRA 학습** (피험자마다)
```
python v4_train.py train --cond tok --lora_r 64 --lora_alpha 64 --data <② train> --z z_off \
  --train_list train_uids.txt --val_list val_uids.txt --bs 4 --accum 2 --lr 1e-4 --lr_new 1e-4 \
  --tok_noise 0 --p_uncond 0.1 --seed 1 --ema 0.999 --steps 4000 --val_every 500 --save_best 1 --save "" --out <ft>
```
→ `ft_best.pt` (검증 최저, EMA)

⑥ **생성**: `TOK=<② test> FT=<ft>/ft_best.pt I=<③ 폴더> OUT=<출력> SEED=42 bash scripts/base/base_gen.sh`
- `base_steer_json.py`가 ③의 `steer.json`에 밝기 쌍 β 0.6을 더해 `steer_base.json`을 만들고 생성해요.

⑦ **평가**: `GLB=<출력>/glb TOK=<② test> NAME=<세트> OUT=<평가 출력> FE=<fair_eval> bash scripts/base/base_eval.sh`
- 12방위 렌더 → 방향 보정 → R2 8지표(2-way · 10-way · LPIPS · PSNR · SSIM · CD · EMD · FPD) → CLIP 범주

## 4. 지표 (test 104, seed 42)

밝기 쌍 없이 잰 7명 값이에요(`.보고 자료/261214_결과모음/Base_기준모델_정의·피험자별8지표.md` 2절).

| | 2-way | 10-way | LPIPS | PSNR | SSIM | CD | EMD | FPD | CLIP 범주 |
|---|---|---|---|---|---|---|---|---|---|
| 7명 평균 | 0.897 | 0.620 | 0.196 | 14.14 | 0.796 | 1.581 | 11.38 | 1.716 | 0.354 |

밝기 쌍 β 0.6을 넣은 값은 피험자 1만 있어요. 두 행 모두 5090 서버에서 쟀어요(n-way는 서버마다 ±0.003 ~ 0.006 달라서, 위 4090 값과 직접 비교하지 않아요).

| 피험자 1 | 2-way | 10-way | LPIPS | PSNR | SSIM | CD | EMD | FPD | CLIP 범주 | 평균 밝기 (GT 153.4) |
|---|---|---|---|---|---|---|---|---|---|---|
| 밝기 쌍 없음 | 0.934 | 0.706 | 0.185 | 14.53 | 0.812 | 1.109 | 9.78 | 1.592 | 0.471 | 104 |
| **Base (β 0.6)** | 0.931 | 0.699 | 0.185 | 16.45 | 0.819 | 1.110 | 9.79 | 1.588 | 0.471 | 148.5 |

## 5. 가중치 위치 (git에 없음)

| 무엇 | 서버 경로 |
|---|---|
| 인코더 | 5090 `/home/oem/jhj/MinD-3D++/ckpt4090/p10/model_final_5090.pt` (UKB 인코더 `weights/LEA_Visual_UKB/ukb_encoder.pt` 참조) |
| 피험자별 LoRA | 4090 `prism_g31/ft_off`(1) · `prism_g33/s2 · s3 · s5 · s6/ft`, 5090 `prism_g33/s7 · s8/ft` — 파일 `ft_best.pt` |
| 문장 · 세밀함 조향 | 5090 `prism_s3/s<k>/{prompt_text.json, steer.json}` |

공개 위치는 아직 정하지 않았어요.
