#!/bin/bash
# A-1 ⓓ (12-01, Pro6000, 총괄 인계 · 사용자 확인 14:20, 학습 없음): 부위별 색을 넣으면 TRELLIS 2단계가 부위별로 색을 바꾸는지 — 피험자 1번 물체 16개 안팎만
#  물체 · 조향 json = data/a1d (로컬 a1d_pick.py: 범주 맞음 + 정답 부위(높이 4칸) 색 단어가 칸끼리 다른 것)
#  두 조건, 형상(1단계) · seed는 같고 2단계만 다름 (Pro6000 F-3 1번 예측 토큰 · 기준 문장 = prism_branch/subs/f3pro/sub-0001_keep):
#    base  기준: F-3 조향 없음 설정 그대로 다시 생성 ("a {범주}")
#    dcol  ⓓ: 부위마다 "a {칸 정답 색 단어} {범주}" 문장의 속도를 부위(높이) 마스크로 섞음 (part_prompts), 고주파 조향 없음
#  → 방향 보정(F-3 yawsel 그대로, 형상 같음) → 진단 렌더 6뷰 → 부위(높이 4칸) 색 측정(a1_targets.py --mode img) → 묶음 $W/prism_a1d/a1d.tar (판정 · 그림은 로컬)
#  GPU: 기본 1번. GPU=0은 사용자가 직접 줄 때만 (12-01 하루 허락). 다른 사람 프로세스가 있으면 기다림
# 사용: [GPU=0] nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a1d.sh > /home/oem/jhj/MinD-3D++/logs/a1d.log 2>&1 < /dev/null & disown
GPU=${GPU:-1} source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
G=$CUDA_VISIBLE_DEVICES; PY=$W/venv/bin/python; A=$W/prism_a1d; J=$PR/data/a1d; mkdir -p $A/diag $A/meas
export GEN_LOCK=$W/gpu_heavy_a1d_g$G.lock
D=$W/prism_branch/subs/f3pro/sub-0001_keep; SEL=$W/prism_yaw/br_f3pro_s1/yawsel.json; TM=microsoft/TRELLIS-text-base
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
for f in $D/prompt_text.json $SEL $J/d_partcol_only.json $J/names.txt $PR/a1_targets.py; do [ -f $f ] || { echo "없음 $f"; exit 1; }; done
N=$(grep -c . $J/names.txt)
echo "=== A-1 ⓓ 시작 $(date +%H:%M:%S) | GPU $G | 물체 $N | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
wait_gpu_free a1d
for s in base dcol; do g=$A/$s
  echo "=== 생성 $s 시작 $(date +%H:%M:%S)"
  if [ $(ls $g/glb/*/*.glb 2>/dev/null | wc -l) -lt $N ]; then
    if [ $s = base ]; then trel gen --pred $D/tokens --slat_text $D/prompt_text.json --gen_names $J/names.txt --text_model $TM --out $g/glb 2>&1 | grep -aE "GEN_DONE|Error|없음|Traceback"
    else trel gen --pred $D/tokens --slat_text $D/prompt_text.json --slat_steer $J/d_partcol_only.json --gen_names $J/names.txt --text_model $TM --out $g/glb 2>&1 | grep -aE "GEN_DONE|조향|Error|없음|Traceback"; fi
  fi
  $PY $PR/yaw_apply.py --glb $g/glb --sel $SEL --out $g/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $g/yawg --out $A/diag/$s) 2>&1 | grep -E "Error"
  $PY -I $PR/a1_targets.py --mode img --img_root $A/diag/$s --views 0,1,2,3,4,5 --out $A/meas/$s.npz --workers 6 | grep -aE "DONE|FAIL" | tail -2
  echo "SET|$s|GLB $(ls $g/glb/*/*.glb 2>/dev/null | wc -l)/$N|진단 $(ls $A/diag/$s 2>/dev/null | wc -l)/$N|$(date +%H:%M:%S)"
done
cd $W && tar cf $A/a1d.tar prism_a1d/diag prism_a1d/meas
echo "=== A1D_DONE $(date +%H:%M:%S) | $(ls -la $A/a1d.tar | awk '{print $5}') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
