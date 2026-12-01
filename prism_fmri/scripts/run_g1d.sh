#!/bin/bash
# G-1d (12-01 사용자 확인 16:32, 5090 GPU 0, 학습 없음): F-3 모델 + G-1 미세조정 형상 flow가 처음 보는 피험자(AP) · 처음 보는 범주가 섞인 APAC에서 나빠지지 않나
#  AP · APAC = 지금까지와 같은 방식(run_apac_final.sh): Subject 1 갈래에 sub-0009(AP, core test 104) · sub-0011(APAC, apac_sub0011_list 220, 55범주) fMRI → 텍스트판 외형("a {예측 범주}")
#  F-3과 같게 Variational 조향(α = f1_steer_json, 모델 안 예측 값) · seed 42 · 원래 생성 경로(gen --pred). 두 조건: fixed(고정 생성기) / ft(--ss_ft prism_g1/ft/ft_4000.pt)
#  → 방향 보정(12방위 → yawsel → 회전) → AP: 평가 번들 8지표(run_eval.sh, test 104라 GT 렌더 있음) / APAC: 형태 3지표(shape_eval_list.sh, APAC GT 렌더 없음)
#  → 생성 범주(CLIP, d1_clip.py): AP는 평가 렌더 R2, APAC는 같은 설정으로 R2 6뷰만 렌더. CPU 렌더는 E-1이 끝난 뒤
# 사용: nohup bash run_g1d.sh > $W/logs/g1d.log 2>&1 < /dev/null & disown   (진행: watch -n 1 bash status_g1d.sh)
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g1d; PY=$W/venv/bin/python; CK=$W/prism_full/ausvp_app_v384/model_final.pt; FT=$W/prism_g1/ft/ft_4000.pt; TM=microsoft/TRELLIS-text-base
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
declare -A FS=([AP]=sub-0009 [APAC]=sub-0011) LS=([AP]=$DR/annotations/core_test_list.txt [APAC]=$DR/annotations/apac_sub0011_list.txt) NN=([AP]=104 [APAC]=220)
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cpu_free() { while pgrep -f "scripts/run_e1" > /dev/null; do sleep 60; done; }   # E-1 CPU 렌더가 먼저 (인계)
echo "=== G-1d 시작 $(date '+%m-%d %H:%M') | 모델 $(md5sum < $CK | cut -c1-8) | 미세조정 $FT | 코드 $(cd $PR && git log --oneline -1 | cut -c1-40)"
wait_gpu_free g1d; cd $W/run
# ① 추론 · 문장 · 조향 → ② 생성 (GPU, 직렬)
for X in AP APAC; do S=${FS[$X]}; L=${LS[$X]}; N=${NN[$X]}; I=$G/$X; d=$I/${S}_as01_keep; mkdir -p $I
  [ -f $d/components.npz ] || $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --out $I --subs sub-0001 --fmri_sub $S --list $L --perceptive keep | grep -E "범주|DONE|Error"
  [ -f $I/prompt.json ] || $PY $PR/text_prompts.py --comp $d/components.npz --out $I/prompt.json | tail -1
  [ -f $I/steer.json ] || $PY $PR/f1_steer_json.py --comp $d/components.npz --base $I/prompt.json --out $I/steer.json
  for c in fixed ft; do o=$I/$c/glb; OPT=""; [ $c = ft ] && OPT="--ss_ft $FT"
    [ $(ls $o/*/*.glb 2>/dev/null | wc -l) -ge $N ] || mgpy $PR/trellis_tools.py gen --pred $d/tokens --slat_text $I/prompt.json --slat_steer $I/steer.json --text_model $TM --out $o $OPT 2>&1 | grep -aE "GEN_DONE|형상 flow|조향|Error|Traceback"
    echo "GLB|$X|$c|$(ls $o/*/*.glb 2>/dev/null | wc -l)/$N|$(date +%H:%M:%S)"; done; done
# ③ 방향 보정 → 평가 → R2 렌더 (CPU, E-1 뒤)
cpu_free; echo "=== 뒤처리 $(date +%H:%M:%S)"
for X in AP APAC; do S=${FS[$X]}; L=${LS[$X]}; N=${NN[$X]}; I=$G/$X; d=$I/${S}_as01_keep
  for c in fixed ft; do Y=$I/$c/yaw; E=yaw_g1d_${c}_$X; mkdir -p $Y
    if [ ! -f $Y/yawsel.json ]; then ls $I/$c/glb/*/*.glb > $Y/list.txt
      $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
        --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
      freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $d/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
    [ $(ls $Y/glb/*/*.glb 2>/dev/null | wc -l) -ge $N ] || $PY $PR/yaw_apply.py --glb $I/$c/glb --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"
    if [ $X = AP ]; then [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $Y/glb glb 0 > $F/logs/eval_$E.log 2>&1
    else bash $PR/scripts/shape_eval_list.sh $E $Y/glb $L | grep -E "SHAPE_DONE|물체"
      [ $(ls $I/$c/r2 2>/dev/null | wc -l) -ge $N ] || { ls $Y/glb/*/*.glb > $I/$c/r2_list.txt; $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $I/$c/r2_list.txt --out_root $I/$c/r2 --res 1024 --light 8000 \
        --camera_dist 1.5 --fov 56 --views 0:30,60:30,120:30,180:30,240:30,300:30 --metallic0 2>&1 | grep -E "FAIL" | head -3; }; fi
    echo "CV|$X|$c | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  done; done
# ④ CLIP 생성 범주 (CPU)
mgpy $PR/d1_clip.py --out $W/d1_clip --dirs g1d_fixed_AP=$V/out/yaw_g1d_fixed_AP/render_R2 g1d_ft_AP=$V/out/yaw_g1d_ft_AP/render_R2 g1d_fixed_APAC=$G/APAC/fixed/r2 g1d_ft_APAC=$G/APAC/ft/r2 2>&1 | grep -aE "CLIP_DONE|ALL_DONE|Error"
echo "=== G1D_DONE $(date +%H:%M:%S)"
