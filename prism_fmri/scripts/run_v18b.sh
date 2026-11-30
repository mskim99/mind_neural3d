#!/bin/bash
# V-18b 짧은 확인 (11-30, Pro6000 GPU 1, 학습 없음 · fMRI 안 씀 · test 물체 이미지 안 씀): 이미지 쌍 조향 방향 (⑤ 같은 프레임 sharp 대 blur · ⑥ 세부 많은 학습 물체 대 적은 학습 물체)
#  보통 run_v18.sh LANE=3 맨 앞에서 불림 (혼자 돌려도 됨). 피험자 1번 기존 Ours 형상 · 기준 문장 · seed (V-18 파일럿과 같음)
#  (가) 노름 재기: 파일럿 물체 2개 × {문장 pc1_cur +1, ⑤ +1, ⑥ +1} → 스텝마다 ‖차이‖ → scales.json (‖d_img‖ / ‖d_text‖가 10배 이상 다르면 그 비로 배율, 인계 규칙)
#  (나) 부호 확인: 파일럿 물체 8개 × ⑤ · ⑥ × α ±1 (배율 적용) → 진단 렌더(방향 보정 없음) → 질감 · 밝기 표 → 묶음 v18b_check.tar (판정은 로컬, 문장 ±1은 V-18 파일럿 것)
#  K = 범주마다 쌍 8개 (data/v18b/pairs.json) — 외형 단계 스텝마다 이미지판 flow 16번 더 계산
# 필요 용량 (추정): GLB 38 × 약 4 MB + 렌더 ≈ 0.3 GB
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; export GEN_LOCK=${GEN_LOCK:-$W/gpu_heavy_v18_L3.lock}
H=$W/prism_v18/v18b/s01; mkdir -p $H/diag $H/react
TM=microsoft/TRELLIS-text-base; B1=$W/prism_branch/subs/fullausvp/sub-0001_keep
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
C="--targets $PR/data/v18/targets.json --cands $PR/data/v18/cands.json --pairs $PR/data/v18b/pairs.json --base_prompt $B1/prompt_text.json --test_list $DR/annotations/core_test_list.txt --frames $TGT/frames"
for f in $B1/prompt_text.json $PR/data/v18b/pairs.json $PR/v18b_steer.py; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
[ $(ls -d $TGT/frames/*/ | wc -l) -ge 1404 ] || { echo "없음 $TGT/frames (1404개)"; exit 1; }
echo "=== V-18b 확인 시작 $(date +%H:%M:%S) | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
# (가) 노름
if [ ! -f $H/scales.json ]; then
  $PY -I $PR/v18b_steer.py --mode probe $C --out $H/runs_probe.json || exit 1
  wait_gpu_free v18b_probe; echo "=== V-18b 노름 재기 시작 $(date +%H:%M:%S)"
  export STEER_NORM_LOG=$H/norm.jsonl; trel gen --pred $B1/tokens --slat_text $B1/prompt_text.json --steer_runs $H/runs_probe.json --text_model $TM --out $H/probe | grep -E "^\[gen|GEN_DONE|Error|없음|Traceback"; unset STEER_NORM_LOG
  $PY -I $PR/v18b_steer.py --mode scale $C --norm_log $H/norm.jsonl --out $H/scales.json || exit 1
fi
# (나) 부호 확인
$PY -I $PR/v18b_steer.py --mode check $C --scales $H/scales.json --out $H/runs_check.json || exit 1
wait_gpu_free v18b_check; echo "=== V-18b 부호 확인 생성 시작 $(date +%H:%M:%S)"
trel gen --pred $B1/tokens --slat_text $B1/prompt_text.json --steer_runs $H/runs_check.json --text_model $TM --out $H/glb | grep -E "^\[gen 1/|^\[gen 8/|조향 세트|GEN_DONE|Error|없음|Traceback"
for t in $(ls $H/glb | grep -v _pairs); do (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $H/glb/$t --out $H/diag/$t) 2>&1 | grep -E "Error"; done
SETS=$(ls $H/diag | tr '\n' ',' | sed 's/,$//')
$PY -I $PR/v10_render_tex.py --diag $H/diag --sets $SETS --out $H/react | grep -c TEX
$PY -I $PR/v8_react_feat.py --diag $H/diag --sets $SETS --out $H/react | grep -c REACT
cd $W && tar cf $H/../v18b_check.tar prism_v18/v18b/s01/scales.json prism_v18/v18b/s01/norm.jsonl prism_v18/v18b/s01/runs_check.json prism_v18/v18b/s01/react prism_v18/v18b/s01/diag $(ls -d prism_v18/v18b/s01/probe/_pairs prism_v18/v18b/s01/glb/_pairs 2>/dev/null)
echo "=== V18B_CHECK_DONE $(date +%H:%M:%S) | $(cat $H/scales.json | tr -d '\n ') | 진단 $(ls -d $H/diag/*/* | wc -l)/32 | $(ls -la $H/../v18b_check.tar | awk '{print $5}')"
