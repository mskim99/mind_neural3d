#!/bin/bash
# A-4 8지표 앞당기기 (12-02 16:4x 총괄 요청: 오늘 안에 1번 P1 · N · P22 · M4 필요, 대기 순서 P1 → N → P22 → 나머지)
#  run_a4b.sh의 8지표 줄(evalq)은 끄지 않고 그대로 둠. 이 스크립트가 지정한 세트를 나란히 먼저 잰다 (같은 평가 이름 a4_<태그>)
#  → evalq는 values.txt가 있는 세트는 건너뜀([ -f values.txt ] ||). 새 생성 · 학습 없음, A-4 범위 안
#  GPU 단계(LPIPS)는 run_eval/tex.py의 같은 잠금 파일로 생성과 하나씩. CPU는 common.sh 몫(taskset · nice · ionice)
# 사용: nohup bash run_a4_prio.sh s1_base s1_p22 > $W/logs/a4_prio.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_a4; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
one() { local t=$1 E=a4_$1
  [ -f $G/yawg/$t.done ] || { echo "없음 $t (방향 보정 안 됨) — 건너뜀"; return; }
  if [ -f $V/out/$E/values.txt ]; then echo "있음 $t"; else
    pgrep -f "run_eval.sh $E " > /dev/null && { echo "이미 도는 중 $t — 건너뜀"; return; }
    echo "EVAL|$t|start|$(date +%H:%M:%S)"; bash $V/run_eval.sh $E $G/yawg/$t glb 0 > $F/logs/eval_$E.log 2>&1; fi
  mgpy $PR/d1_clip.py --out $G/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
  echo "CV|$t | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; }
echo "=== A-4 앞당김 시작 $(date '+%m-%d %H:%M') | $*"
for t in "$@"; do one $t & sleep 5; done; wait
echo "=== A4_PRIO_DONE $(date +%H:%M:%S)"
