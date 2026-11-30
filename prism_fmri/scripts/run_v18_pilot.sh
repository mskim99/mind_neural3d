#!/bin/bash
# V-18 파일럿 (11-30, Pro6000 GPU 1, 학습 없음 · fMRI 안 씀): 갈래별 문장 후보가 그 갈래 값을 부호대로 움직이는지
#  피험자 1번 기존 Ours(V-13이 만든 것) 형상 · 기준 문장 · seed 그대로, 범주 맞힌 물체 8개 × 후보 9개(pc1_cur 기준 + pc2 · low · mid · high 각 2) × α ±1 = 144 GLB
#  → 진단 렌더(방향 보정 안 함, 같은 물체 + 대 − 비교라 필요 없음) → 질감 통계 12개 → 묶음 (판정은 로컬)
# 필요 용량 (추정): GLB 144 × 약 4 MB + 렌더 약 0.2 GB ≈ 0.8 GB
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_v18_pilot.sh > /home/oem/jhj/MinD-3D++/logs/v18_pilot.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python
H=$W/prism_v18/pilot; mkdir -p $H/glb $H/diag $H/react
TM=microsoft/TRELLIS-text-base; B1=$W/prism_branch/subs/fullausvp/sub-0001_keep
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
for f in $B1/prompt_text.json $PR/data/v18/targets.json $PR/data/v18/cands.json $DR/annotations/core_test_list.txt; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
[ -d $B1/tokens ] || { echo "없음 $B1/tokens"; exit 1; }
echo "=== V-18 파일럿 시작 $(date +%H:%M:%S) | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
$PY -I $PR/v18_steer.py --mode pilot --targets $PR/data/v18/targets.json --cands $PR/data/v18/cands.json --base_prompt $B1/prompt_text.json --test_list $DR/annotations/core_test_list.txt --out $H/runs.json || exit 1
wait_gpu_free v18_pilot
echo "=== 파일럿 생성 시작 $(date +%H:%M:%S)"
trel gen --pred $B1/tokens --slat_text $B1/prompt_text.json --steer_runs $H/runs.json --text_model $TM --out $H/glb | grep -E "GEN_DONE|Error|조향 세트|없음|Traceback"
echo "STAGE|파일럿 생성 끝 $(ls $H/glb/*/*/*.glb 2>/dev/null | wc -l)/144|$(date +%H:%M:%S)"
for t in $(ls $H/glb); do (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $H/glb/$t --out $H/diag/$t) 2>&1 | grep -E "Error" ; done
SETS=$(ls $H/diag | tr '\n' ',' | sed 's/,$//')
$PY -I $PR/v10_render_tex.py --diag $H/diag --sets $SETS --out $H/react | grep -c TEX
$PY -I $PR/v8_react_feat.py --diag $H/diag --sets $SETS --out $H/react | grep -c REACT
cd $W && tar cf $H/v18_pilot.tar prism_v18/pilot/runs.json prism_v18/pilot/react prism_v18/pilot/diag
echo "=== V18_PILOT_DONE $(date +%H:%M:%S) | 진단 $(ls -d $H/diag/*/* | wc -l)/144 | $(ls -la $H/v18_pilot.tar | awk '{print $5}') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
