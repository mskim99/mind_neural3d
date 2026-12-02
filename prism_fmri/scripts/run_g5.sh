#!/bin/bash
# G-5 (12-02, Pro6000 GPU 1, 총괄 인계 · 사용자 확인 17:29): 미세조정 가중치(G-2 A ft_4000)는 그대로, 생성 설정만 바꿔 찢어짐이 없어지나. 새 학습 없음
#  조건: t1 · t2 = 1단계 구조 점유 문턱 −1 · −2 (trellis_tools --ss_thr, 기본 0) / c25 · c0 = 형상 단계 CFG 세기 2.5 · 0 (--ss_cfg, 기본 5.0, 구간 · step 그대로)
#    (지금 설정 = 문턱 0 · CFG 5.0은 G-3 · G-4의 A 결과를 그대로 씀)
#  ㉮ · ㉯ (bash run_g5.sh a): G-3과 같은 16개, S-3 1번 토큰 · 같은 문장 · 쌍 1 조향 · seed 42 → 1단계만(ss) 점유 + 끝까지 생성 → 방향 보정 → 뷰 0 1024² 렌더 → g5a.tar
#  ㉰ (bash run_g5.sh b <조건>): 1번 test 104개를 그 조건으로 G-2 평가와 같은 경로(생성 → 방향 보정 → 8지표 → CLIP) → g5b_<조건>.tar
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_g5.sh a > /home/oem/jhj/MinD-3D++/logs/g5a.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; G4=$W/prism_g5; L=$PR/g3; mkdir -p $G4
FE2=$W/fair_eval_ref; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender FE_WORKERS=8 FE_THREADS=8 TORCH_HOME=$W/cache/torch
export GEN_LOCK=$W/gpu_heavy_g5.lock; TM=microsoft/TRELLIS-text-base
D=$W/prism_branch/subs/s3/sub-0001_keep; ST=$W/prism_s3/s1/steer.json; FA=$W/prism_g2/ft_A
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
cond() {   # cond <조건> → 추가 인자 (미세조정 A 그대로)
  case $1 in t1) echo "--ss_thr -1";; t2) echo "--ss_thr -2";; c25) echo "--ss_cfg 2.5";; c0) echo "--ss_cfg 0";; *) echo "";; esac; }
yawfix() {   # yawfix <glb 폴더> <작업 폴더> — G-2 evalg와 같은 방향 보정
  local O=$1 Y=$2; mkdir -p $Y; ls $O/*/*.glb > $Y/list.txt
  [ -f $Y/yawsel.json ] || { $FE_BLENDER -b -t 4 -P $FE2/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $D/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; }
  $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"; }
echo "=== G-5 $1 시작 $(date +%H:%M:%S) | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
for f in $FA/ft_4000.pt $ST $D/prompt_text.json $L/g3_test16.txt; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
CONDS="t1 t2 c25 c0"; FT=$FA/ft_4000.pt
echo "조건: $CONDS"
if [ "$1" = a ]; then
  wait_gpu_free g5a
  for c in $CONDS; do X=$(cond $c); O=$G4/a/$c
    mgpy $PR/trellis_tools.py ss --pred $D/tokens --names $L/g3_test16.txt --ss_noise cpu --bs 1 --seed 42 --ss_ft $FT $X --out $O/ss 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback"
    [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py gen --pred $D/tokens --gen_names $L/g3_test16.txt --slat_text $D/prompt_text.json --slat_steer $ST \
      --text_model $TM --ss_ft $FT $X --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
    yawfix $O/glb $O/yaw
    ls $O/yaw/glb/*/*.glb > $O/list_v0.txt
    $FE_BLENDER -b -t 4 -P $FE2/scripts/render.py -- --list $O/list_v0.txt --out_root $O/render --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 2>&1 | grep -E "FAIL|DONE" | tail -1
    echo "COND|$c|$X | 점유 $(ls $O/ss/occ | wc -l)/16 · GLB $(ls $O/glb/*/*.glb | wc -l)/16 · 렌더 $(ls $O/render | wc -l)/16 | $(date +%H:%M:%S)"
  done
  cd $W && tar cf $G4/g5a.tar $(for c in $CONDS; do echo prism_g5/a/$c/ss/occ prism_g5/a/$c/render prism_g5/a/$c/yaw/yawsel.json; done)
  echo "=== G5A_DONE $(date +%H:%M:%S) | $(ls -la $G4/g5a.tar | awk '{print $5}')"
elif [ "$1" = b ]; then
  c=$2; [ -n "$(cond $c)" ] && echo " $CONDS " | grep -q " $c " || { echo "조건 이름 확인: $c — 멈춤"; exit 1; }
  X=$(cond $c); O=$G4/b_$c; E=yaw_g5${c}_s01
  wait_gpu_free g5b
  [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $D/tokens --slat_text $D/prompt_text.json --slat_steer $ST --text_model $TM \
    --ss_ft $FT $X --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
  yawfix $O/glb $O/yaw
  [ -f $FE2/out/$E/values.txt ] || bash $FE2/run_eval.sh $E $O/yaw/glb glb 1 > $W/logs/eval_$E.log 2>&1
  echo "CV|g5$c s01 | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE2/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  mgpy $PR/d1_clip.py --out $G4/clip --dirs g5${c}_s01=$FE2/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|ALL_DONE|Error"
  cd $W && tar cf $G4/g5b_$c.tar fair_eval_ref/out/$E/values.txt $(ls fair_eval_ref/out/$E/dist_perobj.csv 2>/dev/null) prism_g5/clip $(ls fair_eval_ref/out/$E/render_R2/*/0.png)
  echo "=== G5B_DONE $c $(date +%H:%M:%S) | $(ls -la $G4/g5b_$c.tar | awk '{print $5}')"
else echo "사용: run_g5.sh a | run_g5.sh b <t1|t2|c25|c0>"; exit 1; fi
