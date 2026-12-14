#!/bin/bash
# P-16 (12-14 총괄 인계, 사용자 확인 02:27 "5090에 ㄱㄱ"): 피험자별 LoRA 4×4 교환 — 새 학습 없음
#  칸 (r, c) = 조건 토큰 · 문장 · 조향은 피험자 r, 1단계 LoRA(ft_best.pt)는 피험자 c. 나머지는 G-33(run_g33_5090.sh)와 같음: TRELLIS-text-base · seed 42 · 가이던스 없음
#  MODE=gen : 칸마다 끝까지 생성 104 + 1단계만 104(덩어리 수용)
#  MODE=eval: 칸마다 방향 보정(yawsel --pred = 행 피험자 토큰, 12방위) → yaw_apply → 8지표(run_eval.sh) → CLIP 범주 (run_g33_eval_5090.sh와 같은 절차)
#  CELLS="7:8 8:7" (c = frz면 얼린 원본: --ss_ft 없음), GLBSRC_<r>_<c>=폴더 를 주면 생성 없이 그 GLB를 평가(4090에서 받은 대각 · 얼린 원본)
# 사용: MODE=gen CELLS="7:8 8:7" nohup bash run_p16_5090.sh > $W/prism_p16/logs/gen_a.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
G=$W/prism_p16; G33=$W/prism_g33; TR=$MG/repo/third_party/TRELLIS; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"; mkdir -p $G/logs
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
LK=/home/oem/jhj/MinD-3D++/gpu_heavy.lock   # 12-14: yawsel · CLIP · 진단 렌더는 잠금 없이 돌아 생성과 겹쳐 OOM(8:6) → 생성과 같은 잠금 파일로 줄 세움 (tex.py · gen은 자체 잠금)
glk() { ( flock 9; "$@" ) 9>$LK; }
ts() { date '+%m-%d %H:%M:%S'; }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
tok() { [ -d $G33/s$1/test/tokens ] && echo $G33/s$1/test/tokens || echo $G/in/s$1/tokens; }
lora() { [ -f $G33/s$1/ft/ft_best.pt ] && echo $G33/s$1/ft/ft_best.pt || echo $G/in/s$1/ft_best.pt; }
echo "=== P-16 $MODE 시작 $(ts) | 칸 $CELLS | 코드 $(cd $PR && git log -1 --format=%h)"
for cell in $CELLS; do
  r=${cell%:*}; c=${cell#*:}; X=$G/x${r}_$c; I=$W/prism_s3/s$r; T=$(tok $r); mkdir -p $X
  [ -f $I/prompt_text.json ] && [ -d $T ] || { echo "입력 없음 $cell ($I · $T) — 멈춤"; exit 1; }
  FT=""; [ $c != frz ] && { FT=$(lora $c); [ -f $FT ] || { echo "LoRA 없음 $c — 멈춤"; exit 1; }; }
  if [ "$MODE" = ss ]; then   # 받은 GLB 칸(대각 · 얼린 원본): 덩어리 수용 1단계만 5090에서
    [ $(ls $X/ss/*/occ.npy 2>/dev/null | wc -l) = 104 ] && { echo "SKIP|$cell|1단계 끝나 있음"; continue; }
    wait_gpu_free p16ss
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $T ${FT:+--ss_ft $FT} --ss_only 1 --seed 42 --out $X/ss 2>&1 | grep -aE "GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
    echo "$T | $FT | $I" > $X/inputs.txt; echo "SS|$cell|$(ls $X/ss/*/occ.npy | wc -l)|$(ts)"
  elif [ "$MODE" = gen ]; then
    [ -f $X/GEN.done ] && { echo "SKIP|$cell|생성 끝나 있음"; continue; }
    wait_gpu_free p16gen
    for try in 1 2 3 4 5; do   # 12-14: OOM 등으로 끊기면 다시 (이미 만든 GLB는 건너뜀)
      mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $T --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model $TM ${FT:+--ss_ft $FT} \
        --seed 42 --out $X/glb 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
      [ $(ls $X/glb/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; echo "RETRY|$cell|$try|$(ts)"; sleep 60; done
    n=$(ls $X/glb/*/*.glb 2>/dev/null | wc -l); echo "GEN|$cell|$n / 104|$(ts)"; [ $n = 104 ] || { echo "생성 수 안 맞음 $cell — 멈춤"; exit 1; }
    for try in 1 2 3; do mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $T ${FT:+--ss_ft $FT} --ss_only 1 --seed 42 --out $X/ss 2>&1 | grep -aE "GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
      [ $(ls $X/ss/*/occ.npy 2>/dev/null | wc -l) = 104 ] && break; sleep 60; done
    echo "$T | $FT | $I" > $X/inputs.txt; touch $X/GEN.done; echo "SS|$cell|$(ls $X/ss/*/occ.npy | wc -l)|$(ts)"
  else
    E=p16_x${r}_$c; v=GLBSRC_${r}_$c; O=${!v:-$X/glb}; Y=$X/yaw
    until [ -n "${!v}" ] || [ -f $X/GEN.done ]; do sleep 60; done
    mkdir -p $Y; ls $O/*/*.glb > $Y/list.txt; [ $(wc -l < $Y/list.txt) = 104 ] || { echo "GLB 수 안 맞음 $E — 멈춤"; exit 1; }
    if [ ! -f $Y/yawsel.json ]; then
      $CPU $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
        --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
      wait_gpu_free p16yaw; freewait 8000; glk mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $T --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"
    fi
    [ -f $Y/yawsel.json ] || { echo "yawsel 실패 $E — 멈춤"; exit 1; }
    $CPU $PY $PR/yaw_apply.py --glb $O --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"
    wait_gpu_free p16eval; freewait 8000; [ -f $V/out/$E/values.txt ] || $CPU bash $V/run_eval.sh $E $Y/glb glb 0 > $F/logs/eval_$E.log 2>&1
    echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(ts)"
    freewait 6000; glk mgpy $PR/d1_clip.py --out $G/clip --dirs $E=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error"
    mkdir -p $G/out/$E; cp $V/out/$E/values.txt $V/out/$E/dist_perobj.csv $Y/yawsel.json $G/out/$E/; cp $G/clip/$E.json $G/out/$E/clip.json
    (cd $V/out && tar cf $G/out/$E/render0.tar $E/render_R2/*/0.png) && echo "OUT|$E|$(ts)"
  fi
done
echo "=== P16_${MODE}_DONE $(ts)"
