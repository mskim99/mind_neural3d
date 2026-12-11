#!/bin/bash
# G-28 (12-12 총괄 인계, 사용자 확인 01:44): 피험자별(1번) 형상 단계 LoRA — ㉮ 조건 = Mixed Features + 입력 맞춤 층 (GPU 0) · ㉯ 조건 = 지금 조건 토큰 (GPU 3)
#  정답 = 겉면 GT 구조(g10_surface band2, 로컬에서 계산해 올림) → 구조 인코더 평균 잠재. 학습 1,169 · 검증 130 = G-27(5090 prism_g27/lists) 그대로
#  MODE=prep  (GPU $GPU): 조건 뽑기(g28_feat.py, P-10) → test 토큰이 prism_p10/infer_test 것과 같은지 → encz 겉면 → iouz
#  MODE=smoke (GPU $GPU, SET=a|b): 30 step (손실 유한 · 파라미터 수 · 최대 메모리)
#  MODE=train (GPU $GPU, SET=a|b|b36, STEPS 기본 4000, RESUME=state 파일이면 이어서). NOISE = 조건 잡음(기본 0; 12-12 02:24 사용자: ㉯36 = SET b36 NOISE 0.36)
# 사용: MODE=prep GPU=0 nohup bash run_g28_4090.sh > $W/prism_g28/logs/prep.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
[ -z "$(others_on_gpu)" ] || { echo "GPU $GPU에 다른 사람 — 멈춤"; exit 1; }
G=$W/prism_g28; F=$G/feat/sub-0001; TR=$MG/repo/third_party/TRELLIS; DR=$W/data/fMRI-Shape; PY=$W/venv/bin/python; CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"
mkdir -p $G/logs; mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
echo "=== G-28 $MODE ${SET:-} GPU $GPU 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4}')"
if [ $MODE = prep ]; then
  [ $(ls $F/train/mixed 2>/dev/null | wc -l) -ge 1300 ] && [ $(ls $F/test/mixed 2>/dev/null | wc -l) -ge 104 ] || \
    (cd $W/MinD-3D && $CPU $PY $PR/g28_feat.py $W/prism_p10/run/model_final.pt $DR $W/MinD-3D $F sub-0001 train test 2>&1 | grep -aE "G28_FEAT|Error|Traceback")
  $PY - $F/test/tokens $W/prism_p10/infer_test/sub-0001_keep/tokens <<'P'
import sys, os, glob, numpy as np
a, b = sys.argv[1:3]; U = sorted(os.path.basename(f) for f in glob.glob(a + '/*.npy')); D = [float(np.abs(np.load(f'{a}/{u}').astype(np.float32) - np.load(f'{b}/{u}').astype(np.float32)).max()) for u in U]
C = [float(np.dot(np.load(f'{a}/{u}').astype(np.float32).ravel(), np.load(f'{b}/{u}').astype(np.float32).ravel()) / (np.linalg.norm(np.load(f'{a}/{u}').astype(np.float32)) * np.linalg.norm(np.load(f'{b}/{u}').astype(np.float32)))) for u in U]
print(f'TOKCHECK test {len(U)}개 vs prism_p10/infer_test: 최대 절댓값 차 {max(D):.5f} · cos 최소 {min(C):.6f}', flush=True)
P
  mgpy $PR/v4_train.py encz --tgt $G/tgt_surf --out $G/zsurf --trellis_repo $TR 2>&1 | grep -aE "ENCZ_DONE|Error"
  mgpy $PR/v4_train.py iouz --tgt $G/tgt_surf --out $G/zsurf --trellis_repo $TR --limit 64 2>&1 | grep -aE "IOUZ_DONE|Error"
  echo "=== G28_PREP_DONE $(date '+%m-%d %H:%M:%S') | 디스크 $(df -h $W | tail -1 | awk '{print $4}')"; exit 0
fi
C="--cond tok"; [ "$SET" = a ] && C="--cond mixed --adapter 1"
# 12-12 G-29: 설정 탐색용 값 (기본 = G-28 그대로) — RANK(α도 같은 값, ALPHA로 따로) · LR · PUNC(조건 버림) · SAVE(저장 step 목록)
A=(train $C --lora_r ${RANK:-64} --lora_alpha ${ALPHA:-${RANK:-64}} --data $F/train --z $G/zsurf --train_list $G/lists/train_uids.txt --val_list $G/lists/val_uids.txt
   --bs ${BS:-8} --accum ${ACC:-1} --lr ${LR:-1e-4} --lr_new ${LR:-1e-4} --tok_noise ${NOISE:-0} --p_uncond ${PUNC:-0.1} --seed 1 --ema 0.999 --trellis_repo $TR)
if [ $MODE = smoke ]; then
  mgpy $PR/v4_train.py "${A[@]}" --steps 30 --val_every 1000 --save "" --out $G/smoke_$SET 2>&1 | grep -avE "^\s*$" | tail -12
else
  mgpy $PR/v4_train.py "${A[@]}" --steps ${STEPS:-4000} --val_every 500 --save_best 1 --save ${SAVE:-${STEPS:-4000}} --out $G/ft_$SET ${RESUME:+--resume $RESUME} > $G/logs/train_$SET.log 2>&1
  grep -aE "\[lists\]|\[train\]|TRAIN_DONE|Error|Traceback" $G/logs/train_$SET.log | tail -4
fi
echo "=== G28_${MODE}_${SET}_DONE $(date '+%m-%d %H:%M:%S')"
