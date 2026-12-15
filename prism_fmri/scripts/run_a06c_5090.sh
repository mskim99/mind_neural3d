#!/bin/bash
# A06 추가 (총괄 12-16 00:19, 사용자 "ㄱ"): 비교 정성표 5개 물체만 β 0.6 — 피험자 한 명씩(SUBJ), 그 물체(NAMES)만 생성 · 렌더
#  생성 = 그 피험자 Base(1단계 LoRA FT · 조건 토큰 TOK · 예측 범주 문장 prism_s3/s<k>, seed 42, 가이던스 없음) + 조향 json STEER(Base 조향 + 밝기 쌍 β 0.6)
#  방향 = 그 피험자 Base yawsel(YS), 렌더 = 평가 R2 0번 뷰와 같은 카메라 · 조명 · --metallic0 (비교표 fMRI-Prism 칸과 같음). BASEGLB 주면 Base GLB도 같은 방식으로 렌더
# 비행기 후보표(12-16 01:42): CMPDIR=air VIEWS=45:25 MFLAG="" RARGS=" " → 각도맞춤본 카메라(render.py 기본값, metallic0 없음)
# 사용: SUBJ=8 TOK=… FT=… STEER=… YS=… NAMES="uid uid" BASEGLB=<Base GLB 폴더> bash run_a06c_5090.sh
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
B=$W/prism_a06/${CMPDIR:-cmp}/s$SUBJ; VIEWS=${VIEWS:-0:30}; RARGS=${RARGS---res 1024 --light 8000 --camera_dist 1.5 --fov 56}; MFLAG=${MFLAG---metallic0}; I=$W/prism_s3/s$SUBJ; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; V=/home/oem/jhj/fair_eval/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"; mkdir -p $B
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
echo "=== A06 비교표 s$SUBJ 시작 $(ts) | $NAMES"
echo $NAMES | tr ' ' '\n' > $B/names.txt; N=$(grep -c . $B/names.txt)
for try in 1 2 3; do [ $(ls $B/gen/*/*.glb 2>/dev/null | wc -l) -ge $N ] && break; wait_gpu_free a06c
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT --slat_text $I/prompt_text.json --slat_steer $STEER --text_model $TM --seed 42 --gen_names $B/names.txt --save_occ 1 --out $B/gen 2>&1 | grep -aE "미세조정|GEN_DONE|Error|Traceback" | cut -c1-150 | head -3; done
echo "GEN|s$SUBJ|$(ls $B/gen/*/*.glb | wc -l) / $N|$(ts)"
$CPU $W/venv/bin/python $PR/yaw_apply.py --glb $B/gen --sel $YS --out $B/glb_b06 | grep -o "YAWAPPLY_DONE [0-9]*개"
ls $B/glb_b06/*/*.glb > $B/list_b06.txt
if [ -n "$BASEGLB" ]; then mkdir -p $B/base_in; for u in $NAMES; do ln -sfn $BASEGLB/$u $B/base_in/$u; done
  $CPU $W/venv/bin/python $PR/yaw_apply.py --glb $B/base_in --sel $YS --out $B/glb_base | grep -o "YAWAPPLY_DONE [0-9]*개"; ls $B/glb_base/*/*.glb > $B/list_base.txt; fi
for L in b06 base; do [ -f $B/list_$L.txt ] || continue
  for try in 1 2 3 4; do [ $(ls $B/r0_$L/*/0.png 2>/dev/null | wc -l) -ge $N ] && break
    $CPU $BL -b -t 6 -P $V/scripts/render.py -- --list $B/list_$L.txt --out_root $B/r0_$L $RARGS --views $VIEWS $MFLAG > $B/render_$L.log 2>&1; done
  echo "R0|s$SUBJ|$L|$(ls $B/r0_$L/*/0.png | wc -l) / $N|$(ts)"; done
(cd $W/prism_a06/${CMPDIR:-cmp} && tar cf s$SUBJ.tar s$SUBJ/r0_b06 $( [ -d s$SUBJ/r0_base ] && echo s$SUBJ/r0_base ))
echo "=== A06C_DONE s$SUBJ $(ts)"
