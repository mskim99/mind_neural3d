#!/bin/bash
# A-24 (12-14 총괄 인계, 사용자 확인 02:27): A-22 범주 안 섞기 대조를 피험자 6 · 8로 (학습 없음)
#  ① 판독: a22_read.py를 그 피험자만 --gen_sub로 다시 → ㉠ 피질 원 신호 값 z_cx (train에서만 맞춤, 다른 출력은 A-22와 같은 계산)
#  ② a24_prep.py → 조향 다섯(none · br · brsh · cx · cxsh), 생성 = G-33 얼린 원본 설정(P-10 토큰 · prism_s3/s<k> 문장 · TRELLIS-text-base · seed 42, LoRA 없음), --steer_runs 한 번
#  ③ 평가: 방향 보정은 br 세트에서 한 번(yawsel --pred = 그 피험자 test 토큰, 12방위)을 다섯 세트에 같이 (형상 단계가 같음) → 8지표 → CLIP → 진단 렌더 → 반응 특징
# 사용: SUBJ="8 6" nohup bash run_a24_5090.sh > $W/prism_a24/logs/a24.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
T0=$W/prism_a24; PY=$W/venv/bin/python; DR=$W/data/fMRI-Shape; CK=$W/ckpt4090/p10/model_final_5090.pt; TR=$MG/repo/third_party/TRELLIS
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
LK=/home/oem/jhj/MinD-3D++/gpu_heavy.lock   # 12-14: yawsel · CLIP · 진단 렌더는 잠금 없이 돌아 생성과 겹쳐 OOM(8:6) → 생성과 같은 잠금 파일로 줄 세움 (tex.py · gen은 자체 잠금)
glk() { ( flock 9; "$@" ) 9>$LK; }
ts() { date '+%m-%d %H:%M:%S'; }
TAGS="none br brsh cx cxsh"
echo "=== A-24 시작 $(ts) | 피험자 $SUBJ | 코드 $(cd $PR && git log -1 --format=%h)"
for k in $SUBJ; do
  SUB=sub-000$k; T=$T0/s$k; I=$W/prism_s3/s$k; mkdir -p $T/read $T/in
  TK=$W/prism_g33/s$k/test/tokens; [ -d $TK ] || TK=$W/prism_p16/in/s$k/tokens
  until [ $(ls $TK/*.npy 2>/dev/null | wc -l) = 104 ]; do sleep 120; done
  # ① 판독
  if [ ! -f $T/read/a22_$SUB.npz ]; then wait_gpu_free a24read; freewait 9000
    (cd $W/run && $CPU $PY $PR/a22_read.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --tgt $W/prism_a9/app_target_global.npz --tgt_head $W/data/shape_targets/app_target.npz \
      --v5 $W/tmp/v5_feat.npz --subs $SUB --gen_sub $SUB --out $T/read) 2>&1 | grep -aE "A22_|Error|Traceback|assert"; fi
  [ -f $T/read/a22_$SUB.npz ] || { echo "판독 실패 s$k — 멈춤"; exit 1; }
  $PY $PR/a24_prep.py $I/steer.json $I/prompt_text.json $T/read/a22_$SUB.npz $T/in
  # ② 생성 (gpu_heavy.lock으로 P-16 생성과 줄을 섬. WAIT_FILE이 있으면 그 파일이 생길 때까지 — P-16 7 ↔ 8 생성을 먼저)
  [ -n "$WAIT_FILE" ] && until [ -f $WAIT_FILE ]; do sleep 120; done
  if [ $(ls $T/raw/*/*/*.glb 2>/dev/null | wc -l) -lt 520 ]; then wait_gpu_free a24gen; echo "GEN|s$k|시작|$(ts)"
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TK --gen_names $T/in/names.txt --slat_text $I/prompt_text.json --steer_runs $T/in/runs_a24.json \
      --text_model microsoft/TRELLIS-text-base --seed 42 --out $T/raw > $T/in/gen.log 2>&1; fi
  for s in $TAGS; do echo "GEN|s$k|$s|$(ls $T/raw/$s/*/*.glb 2>/dev/null | wc -l) / 104|$(ts)"; done
  [ $(ls $T/raw/*/*/*.glb 2>/dev/null | wc -l) = 520 ] || { echo "생성 수 안 맞음 s$k — 멈춤"; tail -5 $T/in/gen.log; exit 1; }
  # ③ 평가
  Y=$T/yaw; mkdir -p $Y $T/out
  if [ ! -f $Y/yawsel.json ]; then ls $T/raw/br/*/*.glb > $Y/list.txt
    $CPU $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    for try in 1 2 3; do wait_gpu_free a24yaw; freewait 8000; glk mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; [ -f $Y/yawsel.json ] && break; sleep 120; done; fi
  [ -f $Y/yawsel.json ] || { echo "yawsel 실패 s$k — 멈춤"; exit 1; }
  for s in $TAGS; do E=a24_s${k}_$s
    [ $(ls $T/yawg_$s/*/*.glb 2>/dev/null | wc -l) = 104 ] || $CPU $PY $PR/yaw_apply.py --glb $T/raw/$s --sel $Y/yawsel.json --out $T/yawg_$s | grep -o "YAWAPPLY_DONE [0-9]*개"
    wait_gpu_free $E; freewait 8000; [ -f $V/out/$E/values.txt ] || $CPU bash $V/run_eval.sh $E $T/yawg_$s glb 0 > $F/logs/eval_$E.log 2>&1
    echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(ts)"
    freewait 6000; glk mgpy $PR/d1_clip.py --out $T/clip --dirs $s=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    [ "$(ls $T/diag/$s/*/5.png 2>/dev/null | wc -l)" -ge 104 ] || glk mgpy $PR/v8_diag_render.py --glb $T/yawg_$s --out $T/diag/$s 2>&1 | grep -aE "DONE|Error"
    cp $V/out/$E/values.txt $T/out/values_$s.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_$s.csv; echo "OUT|$E|$(ts)"
  done
  $CPU $PY $PR/v8_react_feat.py --diag $T/diag --sets $(echo $TAGS | tr ' ' ,) --out $T/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
  (cd $W && tar cf $T/a24_s$k.tar prism_a24/s$k/read prism_a24/s$k/in/*.json prism_a24/s$k/in/names.txt prism_a24/s$k/react prism_a24/s$k/out prism_a24/s$k/clip prism_a24/s$k/yaw/yawsel.json) && \
    (cd $W && tar rf $T/a24_s$k.tar prism_a24/s$k/diag/*/*/0.png) && (cd $V/out && tar rf $T/a24_s$k.tar a24_s${k}_*/render_R2/*/0.png) && echo "PACK|s$k|$(ts)"
done
echo "=== A24_DONE $(ts)"
