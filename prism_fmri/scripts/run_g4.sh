#!/bin/bash
# G-4 (12-02, Pro6000 GPU 1, 총괄 인계 · 사용자 방향 14:31): 미세조정 생성기(G-2 A)를 약하게 적용하면 찢어짐 없이 "다른 물체" 감소가 남나. 새 학습 없음
#  조건 (형상 flow 미세조정 키만 θ = θ얼린 + λ · (θ미세조정 − θ얼린), trellis_tools --ss_ft_mix):
#    m025 · m050 · m075 = ft_4000(A)을 λ 0.25 · 0.5 · 0.75 / s2000 = ft_2000을 λ 1 (없으면 빼고 알림)
#  ㉮ (bash run_g4.sh a): G-3과 같은 16개(g3/g3_test16.txt), S-3 1번 토큰 · 같은 문장 · 쌍 1 조향(S-3 steer.json, 같은 α) · seed 42
#     → 1단계만(ss, CPU noise · bs 1 = gen 1단계와 같은 z) 점유 64³ + 끝까지 생성 → 12방위 렌더 → 방향 보정(yawsel · yaw_apply, G-2 평가와 같음)
#     → 평가 카메라 뷰 0 1024²(run_g3.sh와 같은 거리 1.5 · FOV 56 · 고도 30 · Area 8000 · metallic0) → g4a.tar
#  ㉯ (bash run_g4.sh b <조건>): 1번 test 104개를 그 조건으로 G-2 evalg와 같은 경로(생성 → 방향 보정 → 8지표 → CLIP 범주) → g4b_<조건>.tar
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_g4.sh a > /home/oem/jhj/MinD-3D++/logs/g4a.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; G4=$W/prism_g4; L=$PR/g3; mkdir -p $G4
FE2=$W/fair_eval_ref; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender FE_WORKERS=8 FE_THREADS=8 TORCH_HOME=$W/cache/torch
export GEN_LOCK=$W/gpu_heavy_g4.lock; TM=microsoft/TRELLIS-text-base
D=$W/prism_branch/subs/s3/sub-0001_keep; ST=$W/prism_s3/s1/steer.json; FA=$W/prism_g2/ft_A
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
cond() {   # cond <조건> → "ft파일 λ"
  case $1 in m025) echo "$FA/ft_4000.pt 0.25";; m050) echo "$FA/ft_4000.pt 0.5";; m075) echo "$FA/ft_4000.pt 0.75";; s2000) echo "$FA/ft_2000.pt 1.0";; *) echo "";; esac; }
yawfix() {   # yawfix <glb 폴더> <작업 폴더> — G-2 evalg와 같은 방향 보정
  local O=$1 Y=$2; mkdir -p $Y; ls $O/*/*.glb > $Y/list.txt
  [ -f $Y/yawsel.json ] || { $FE_BLENDER -b -t 4 -P $FE2/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $D/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; }
  $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"; }
echo "=== G-4 $1 시작 $(date +%H:%M:%S) | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
for f in $FA/ft_4000.pt $ST $D/prompt_text.json $L/g3_test16.txt; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
CONDS="m025 m050 m075 s2000"; [ -f $FA/ft_2000.pt ] || { echo "ft_2000 없음 — s2000 조건 뺌"; CONDS="m025 m050 m075"; }
echo "조건: $CONDS"
if [ "$1" = a ]; then
  wait_gpu_free g4a
  for c in $CONDS; do set -- $(cond $c); FT=$1 MIX=$2; O=$G4/a/$c
    mgpy $PR/trellis_tools.py ss --pred $D/tokens --names $L/g3_test16.txt --ss_noise cpu --bs 1 --seed 42 --ss_ft $FT --ss_ft_mix $MIX --out $O/ss 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback"
    [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py gen --pred $D/tokens --gen_names $L/g3_test16.txt --slat_text $D/prompt_text.json --slat_steer $ST \
      --text_model $TM --ss_ft $FT --ss_ft_mix $MIX --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
    yawfix $O/glb $O/yaw
    ls $O/yaw/glb/*/*.glb > $O/list_v0.txt
    $FE_BLENDER -b -t 4 -P $FE2/scripts/render.py -- --list $O/list_v0.txt --out_root $O/render --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 2>&1 | grep -E "FAIL|DONE" | tail -1
    echo "COND|$c|λ $MIX $(basename $FT) | 점유 $(ls $O/ss/occ | wc -l)/16 · GLB $(ls $O/glb/*/*.glb | wc -l)/16 · 렌더 $(ls $O/render | wc -l)/16 | $(date +%H:%M:%S)"
  done
  cd $W && tar cf $G4/g4a.tar $(for c in $CONDS; do echo prism_g4/a/$c/ss/occ prism_g4/a/$c/render prism_g4/a/$c/yaw/yawsel.json; done)
  echo "=== G4A_DONE $(date +%H:%M:%S) | $(ls -la $G4/g4a.tar | awk '{print $5}')"
elif [ "$1" = b ]; then
  c=$2; [ -n "$(cond $c)" ] && echo " $CONDS " | grep -q " $c " || { echo "조건 이름 확인: $c — 멈춤"; exit 1; }
  set -- $(cond $c); FT=$1 MIX=$2; O=$G4/b_$c; E=yaw_g4${c}_s01
  wait_gpu_free g4b
  [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $D/tokens --slat_text $D/prompt_text.json --slat_steer $ST --text_model $TM \
    --ss_ft $FT --ss_ft_mix $MIX --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
  yawfix $O/glb $O/yaw
  [ -f $FE2/out/$E/values.txt ] || bash $FE2/run_eval.sh $E $O/yaw/glb glb 1 > $W/logs/eval_$E.log 2>&1
  echo "CV|g4$c s01 | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE2/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  mgpy $PR/d1_clip.py --out $G4/clip --dirs g4${c}_s01=$FE2/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|ALL_DONE|Error"
  cd $W && tar cf $G4/g4b_$c.tar fair_eval_ref/out/$E/values.txt $(ls fair_eval_ref/out/$E/dist_perobj.csv 2>/dev/null) prism_g4/clip $(ls fair_eval_ref/out/$E/render_R2/*/0.png)
  echo "=== G4B_DONE $c $(date +%H:%M:%S) | $(ls -la $G4/g4b_$c.tar | awk '{print $5}')"
else echo "사용: run_g4.sh a | run_g4.sh b <m025|m050|m075|s2000>"; exit 1; fi
