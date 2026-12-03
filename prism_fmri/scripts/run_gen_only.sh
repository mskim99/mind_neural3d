#!/bin/bash
# 12-03 4090 환경: 생성만 — 다른 서버에서 만든 예측 토큰 · 문장 · [조향] · [형상 미세조정] → TRELLIS GLB. 학습 · fMRI 추론 · 렌더 · 8지표 없음
#  (4090은 생성 전용, 사용자 12-03. 방향 보정 렌더 · 8지표는 GLB를 5090으로 옮겨서). 어느 서버에서도 돌지만 다른 스크립트는 바꾸지 않음
# 사용: SETS="이름|토큰폴더|문장json|조향json 또는 -|미세조정 pt 또는 -" [GPU=2|3] [OUT=…] nohup bash run_gen_only.sh > $W/logs/gen_<태그>.log 2>&1 < /dev/null &
#   여러 세트는 SETS에 공백으로 이어 씀 (차례로). 출력 $OUT/<이름>/<uid>/<uid>.glb, 조향이면 $OUT/<이름>/<조향 태그>/<uid>/<uid>.glb
#   seed 42 · sampler 기본값 (trellis_tools gen 그대로). 2단계 문장 모델 microsoft/TRELLIS-text-base, HF 오프라인
#   GPU에 다른 사람 프로세스가 있으면 띄우지 않고 기다림(wait_gpu_free). 잠금은 GPU마다 따로(gpu_heavy_g<GPU>.lock) → 2 · 3번에 하나씩 동시에 돌릴 수 있음
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
TM=microsoft/TRELLIS-text-base; TR=$MG/repo/third_party/TRELLIS; O=${OUT:-$W/prism_gen}
export GEN_LOCK=${GEN_LOCK:-$W/gpu_heavy_g$CUDA_VISIBLE_DEVICES.lock}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
cnt() { find $1 -name '*.glb' 2>/dev/null | wc -l; }
[ -n "$SETS" ] || { echo "SETS가 비었음"; exit 1; }
mkdir -p $O $W/logs
for spec in $SETS; do
  IFS='|' read -r n tok txt st ft <<< "$spec"
  for f in $tok $txt; do [ -e "$f" ] || { echo "없음 $f — 멈춤"; exit 1; }; done
  [ "$st" = - ] || [ -e "$st" ] || { echo "없음 $st — 멈춤"; exit 1; }; [ "$ft" = - ] || [ -e "$ft" ] || { echo "없음 $ft — 멈춤"; exit 1; }
  N=$(ls $tok/*.npy | wc -l); [ $(cnt $O/$n) -ge $N ] && { echo "있음 $n ($(cnt $O/$n)/$N)"; continue; }
  wait_gpu_free gen_$n
  X=""; [ "$st" = - ] || X="$X --steer_runs $st"; [ "$ft" = - ] || X="$X --ss_ft $ft"
  echo "GEN|$n|start|GPU $CUDA_VISIBLE_DEVICES|$(date +%H:%M:%S)"
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --text_model $TM --pred $tok --slat_text $txt $X --out $O/$n 2>&1 | grep -aE "GEN_DONE|형상 flow|조향 세트|Error|Traceback"
  echo "GLB|$n|$(cnt $O/$n)/$N|$(date +%H:%M:%S)"
done
echo "GEN_ONLY_DONE $(date +%H:%M:%S)"
