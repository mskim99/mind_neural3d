#!/bin/bash
# A03 (12-15 총괄 인계, 사용자 확인 12-14 16:43 + 12-15 10:43): 외형 LoRA — 그림판(image-large) 2단계에 fMRI 조건 토큰 LoRA, 피험자 1
#  MODE=feat : 피험자 1 조건 토큰(P-10, g33_feat.py — G-33과 같은 계산) train 1,300 + test 104 → $A/tok/{train,test}, test는 Base 토큰(prism_p16/in/s1)과 같은지 확인
#  MODE=gen  : SETS · SEEDS 생성 (1단계 = Base: 피험자 1 LoRA prism_p16/in/s1/ft_best.pt, seed S, 가이던스 없음, --save_occ 1)
#    base = ⓐ 텍스트판 2단계 + 문장 · 조향(prism_s3/s1) — Base 그대로 5090에서 다시
#    img  = ⓑ 그림판 2단계 + fMRI 토큰, LoRA 없음 (--slat_text 없음 → 2단계도 --pred 토큰)
#    sh   = ⓒ 그림판 2단계 + 범주 안 섞기 LoRA (--slat_ft $A/ft_sh/ft_best.pt)
#    app  = ⓓ 그림판 2단계 + 외형 LoRA (--slat_ft $A/ft_app/ft_best.pt)
#  12-15: SH_FT · APP_FT로 가중치 경로 바꿈(4090 lr 1e-5 재학습), TAG로 출력 이름 구분
# 사용: MODE=gen SETS="base img" SEEDS="42 43 44" nohup bash run_a03_5090.sh > $W/prism_a03/logs/gen_a.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a03; PY=$W/venv/bin/python; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; LK=$W/gpu_heavy.lock
TOK=$W/prism_p16/in/s1/tokens; FT1=$W/prism_p16/in/s1/ft_best.pt; I=$W/prism_s3/s1
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"; mkdir -p $A/logs $A/gen
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
glk() { ( flock 9; "$@" ) 9>$LK; }
ts() { date '+%m-%d %H:%M:%S'; }
echo "=== A03 $MODE 시작 $(ts) | 세트 $SETS · seed $SEEDS | 코드 $(cd $PR && git log -1 --format=%h)"
if [ "$MODE" = feat ]; then
  [ $(ls $A/tok/train/tokens/*.npy 2>/dev/null | wc -l) = 1300 ] || { wait_gpu_free a03feat; glk bash -c "cd $W/MinD-3D && $CPU $PY $PR/g33_feat.py $W/ckpt4090/p10/model_final_5090.pt $W/data/fMRI-Shape $W/MinD-3D sub-0001 $A/tok/train $A/tok/test 2>&1 | grep -aE 'G33_FEAT|Error|Traceback'"; }
  $PY - $A/tok/test/tokens $TOK <<'P'
import sys, glob, os, numpy as np
a, b = sys.argv[1:3]; fs = sorted(glob.glob(f'{a}/*.npy')); c = []
for f in fs:
    x = np.load(f).astype(np.float32).ravel(); y = np.load(f'{b}/{os.path.basename(f)}').astype(np.float32).ravel(); c.append(x @ y / np.linalg.norm(x) / np.linalg.norm(y))
print(f'TOKCHK test {len(fs)}개 · Base 토큰과 cos 최소 {min(c):.6f} · 평균 {np.mean(c):.6f}')
P
  echo "FEAT|train $(ls $A/tok/train/tokens | wc -l) · test $(ls $A/tok/test/tokens | wc -l)|$(ts)"
fi
if [ "$MODE" = gen ]; then
  for s in $SEEDS; do for set in $SETS; do
    O=$A/gen/${set}${TAG}_s$s;   # 12-15: TAG(예 _lr1e-5)로 다른 가중치 세트 구분
    [ -f $O/GEN.done ] && { echo "SKIP|${set}_s$s"; continue; }
    case $set in
      base) X="--slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model $TM";;
      img) X="";;
      sh) F_=${SH_FT:-$A/ft_sh/ft_best.pt}; X="--slat_ft $F_"; [ -f $F_ ] || { echo "LoRA 없음 sh — 멈춤"; exit 1; };;
      app) F_=${APP_FT:-$A/ft_app/ft_best.pt}; X="--slat_ft $F_"; [ -f $F_ ] || { echo "LoRA 없음 app — 멈춤"; exit 1; };;
    esac
    for try in 1 2 3 4 5; do wait_gpu_free a03gen
      mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT1 $X --seed $s --save_occ 1 --out $O 2>&1 | grep -aE "미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
      [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; echo "RETRY|${set}_s$s|$try|$(ts)"; sleep 60; done
    n=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|${set}_s$s|$n / 104|$(ts)"; [ $n = 104 ] && touch $O/GEN.done
  done; done
fi
echo "=== A03_${MODE}_DONE $(ts)"
