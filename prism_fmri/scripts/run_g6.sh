#!/bin/bash
# G-6 (12-03, 5090 GPU 0, 총괄 인계 · 사용자 확인 10:50): CFG의 "조건 없음" 쪽(또는 guidance 방향 전체)만 얼린 형상 flow로 계산하면 차 찢어짐이 없어지나. 새 학습 없음
#  조건 (trellis_tools --ss_guide, CFG 5 · 구간 · step 그대로, seed 42):
#    frz = 얼린 그대로(ⓓ) / ft = 미세조정 A 그대로(ⓒ, 기준 모델) / ua = v조건(미세) + 5·[v조건(미세) − v무조건(얼린)] (ⓐ) / gb = v조건(미세) + 5·[v조건(얼린) − v무조건(얼린)] (ⓑ)
#  ㉮ (bash run_g6.sh a): G-3 · G-5와 같은 16개(g3/g3_test16.txt), S-3 1번 토큰 · 같은 문장 · 쌍 1 조향(A-4 입력과 같은 파일)
#     → 1단계만(ss, CPU noise · bs 1 = gen 1단계와 같은 z) 점유 64³ + 끝까지 생성 → 12방위 렌더 → 방향 보정 → 평가 카메라 뷰 0 1024² → g6a.tar
#  ㉯ (bash run_g6.sh b <조건>): 통과 조건으로 1번 test 104개 → 방향 보정 → 8지표 → CLIP 범주 → g6b_<조건>.tar (통과 설정이 있을 때만)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_g6.sh a > /home/oem/jhj/MinD-3D++/logs/g6a.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g6; I=$W/prism_a4/in; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; L=$PR/g3; mkdir -p $G
FT=$I/ft_A/ft_4000.pt; TK=$I/tokens/s1; PT=$I/s1/prompt_text.json; ST=$I/s1/steer.json
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cond() {   # cond <조건> → trellis_tools 추가 인자
  case $1 in frz) echo "--ss_guide ft";; ft) echo "--ss_ft $FT";; ua) echo "--ss_ft $FT --ss_guide uncond_frz";; gb) echo "--ss_ft $FT --ss_guide guide_frz";; *) echo "";; esac; }
yawfix() {   # yawfix <glb 폴더> <작업 폴더> — G-5 · A-4와 같은 방향 보정 (yawsel은 잠금 + 결과 확인)
  local O=$1 Y=$2; mkdir -p $Y; ls $O/*/*.glb > $Y/list.txt
  if [ ! -f $Y/yawsel.json ]; then
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 8000; flock $W/gpu_heavy.lock bash -c "cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y --nview 12" | grep -E "YAWSEL_DONE|Error|없음"
  fi
  [ -f $Y/yawsel.json ] || { echo "yawsel 실패 $Y — 멈춤"; exit 1; }
  $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"; }
echo "=== G-6 $1 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | ft_A $(md5sum < $FT | cut -c1-8) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
for f in $FT $ST $PT $L/g3_test16.txt; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
CONDS="frz ft ua gb"
if [ "$1" = a ]; then
  for c in $CONDS; do X=$(cond $c); O=$G/a/$c
    wait_gpu_free g6a_$c; freewait 22000
    [ $(ls $O/ss/occ 2>/dev/null | wc -l) -ge 16 ] || flock $W/gpu_heavy.lock bash -c "cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py ss --pred $TK --names $L/g3_test16.txt --ss_noise cpu --bs 1 --seed 42 $X --out $O/ss" 2>&1 | grep -aE "SS_DONE|형상 flow|형상 CFG|Error|Traceback"
    [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py gen --pred $TK --gen_names $L/g3_test16.txt --slat_text $PT --slat_steer $ST \
      --text_model $TM $X --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|형상 CFG|Error|Traceback|없음"
    yawfix $O/glb $O/yaw
    ls $O/yaw/glb/*/*.glb > $O/list_v0.txt
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $O/list_v0.txt --out_root $O/render --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 2>&1 | grep -E "FAIL|DONE" | tail -1
    echo "COND|$c|$X | 점유 $(ls $O/ss/occ | wc -l)/16 · GLB $(ls $O/glb/*/*.glb | wc -l)/16 · 렌더 $(ls $O/render | wc -l)/16 | $(date +%H:%M:%S)"
  done
  cd $W && tar cf $G/g6a.tar $(for c in $CONDS; do echo prism_g6/a/$c/ss/occ prism_g6/a/$c/render prism_g6/a/$c/yaw/yawsel.json; done)
  echo "=== G6A_DONE $(date +%H:%M:%S) | $(ls -la $G/g6a.tar | awk '{print $5}')"
elif [ "$1" = b ]; then
  c=$2; [ -n "$(cond $c)" ] && echo " $CONDS " | grep -q " $c " || { echo "조건 이름 확인: $c — 멈춤"; exit 1; }
  X=$(cond $c); O=$G/b_$c; E=g6${c}_s01
  wait_gpu_free g6b; freewait 22000
  [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $TK --slat_text $PT --slat_steer $ST --text_model $TM \
    $X --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|형상 CFG|Error|Traceback|없음"
  yawfix $O/glb $O/yaw
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $O/yaw/glb glb 0 > $F/logs/eval_$E.log 2>&1
  echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  mgpy $PR/d1_clip.py --out $G/clip --dirs $E=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|ALL_DONE|Error"
  cd $W && tar cf $G/g6b_$c.tar -C / $V/out/$E/values.txt $(ls $V/out/$E/dist_perobj.csv 2>/dev/null) $G/clip $(ls $V/out/$E/render_R2/*/0.png) 2>/dev/null
  echo "=== G6B_DONE $c $(date +%H:%M:%S) | $(ls -la $G/g6b_$c.tar | awk '{print $5}')"
else echo "사용: run_g6.sh a | run_g6.sh b <frz|ft|ua|gb>"; exit 1; fi
