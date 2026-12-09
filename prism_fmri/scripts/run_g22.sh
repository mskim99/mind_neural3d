#!/bin/bash
# G-22 (12-10, 총괄 인계 · 사용자 확인 05:44): 형상 모듈 없는 기준 — 피험자 5 → 3 test 104, 피험자 1 a18_s3_b06과 같은 설정
#  P-10 조건 토큰(그 피험자) + 1단계 seed 42 · 가이던스 · 고르기 없음 + 외형 = 그 피험자 runs_s3_b06(세밀함 조향 + 밝기 쌍 ① β 0.6) · prompt_text, 얼린 TRELLIS
#  → 자기 토큰 yawsel → 8지표 + CLIP + 밝기. GLB는 4090 G-20cs의 확신 낮은 물체(기존 β 0.6) 자리에도 씀
# 사용: nohup bash .../run_g22.sh 5 3 > /home/oem/jhj/MinD-3D++/logs/g22.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
echo "=== G-22 피험자 $* 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for n in "$@"; do
  I=$W/prism_g20k/in/sub-000$n; T=$W/prism_g22/sub-000$n; S=$T/set; mkdir -p $S
  until [ $(ls $I/tokens 2>/dev/null | wc -l) -ge 104 ] && [ -f $I/prompt_text.json ] && ls $I/runs*.json > /dev/null 2>&1; do sleep 60; done
  RUNS=$(ls $I/runs*.json | head -1); ls $I/tokens | sed 's/\.npy$//' > $T/names.txt
  freewait 20000
  mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $I/tokens --gen_names $T/names.txt --slat_text $I/prompt_text.json --steer_runs $RUNS --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --out $T/raw > $T/gen.log 2>&1
  TAG=$(ls $T/raw | head -1); ln -sfn $T/raw/$TAG $S/gen; ln -sfn $I/tokens $S/tokens
  (cd $S/gen && sha256sum */*.glb > $S/glb.sha256); cp $S/glb.sha256 $T/raw/$TAG/glb.sha256; echo "GEN|sub $n|$(ls $S/gen/*/*.glb | wc -l) / 104|$T/raw/$TAG|$(date +%H:%M:%S)"
  evalset $T $S g22_s$n own
  $PY $W/logs/bright_sets.py g20k_s$n g22_s$n 2>&1 | tail -3
  echo "DONE_SUB $n | $V/out/g22_s$n/values.txt | $(date +%H:%M:%S)"
done
echo "=== G22_DONE $(date +%H:%M:%S)"
