#!/bin/bash
# A32 피험자 3 끔 · P2 후처리 + 8지표만 따로 (사용자 12-22 17:28: 이번에만 다른 GPU에서). 절차 · 값은 run_a32gen.sh의 post()와 같음
#  12방위 렌더 · yawsel은 run_a32pre.sh가 이미 만든 것을 읽기만 함. 출력은 prism_a32/s3x, 평가 이름 A32x_s3_off · A32x_s3_P2 (원래 줄과 겹치지 않게)
# 사용: GPU=<번호> bash run_a32s3.sh   (CHECK 값을 주면 입력만 확인하고 끝)
: "${GPU:?GPU 번호를 정해 주세요}"; export GPU CUDA_DEVICE_ORDER=PCI_BUS_ID
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
A=$W/prism_a32/s3x; S=$W/prism_a32/gen; mkdir -p $A/logs $A/q; PY=$W/venv/bin/python; K=$PR/a12_glbk.py; MAXIT=3; N=104
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=6
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"; ts() { date '+%m-%d %H:%M:%S'; }
T=$($PY -c "import json, numpy as np; print(round(float(np.mean(list(json.load(open('$W/prism_a12/k/bright_gt130.json')).values()))), 3))")
echo "=== A32S3 시작 $(ts) | 코드 $(cat $W/prism_a32/code_s3/COMMIT 2>/dev/null) | GPU $CUDA_VISIBLE_DEVICES | 밝기 목표 $T"
for nm in s3_off s3_P2; do g=$(ls $S/$nm/glb/*/*.glb | wc -l); y=$($PY -c "import json; print(len(json.load(open('$S/$nm/yaw/yawsel.json'))))"); echo "입력|$nm|GLB $g · yawsel $y"
  [ "$g" = $N ] && [ "$y" = $N ] || { echo "입력 부족 — 멈춤"; exit 1; }; done
o=$(others_on_gpu); [ -z "$o" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 작업 — 띄우지 않음: $o"; exit 1; }
[ -n "$CHECK" ] && { echo "확인만 하고 끝"; exit 0; }
for nm in s3_off s3_P2; do [ -f $A/q/$nm.done ] && continue
  O=$S/$nm/glb YS=$S/$nm/yaw/yawsel.json B=$A/$nm; mkdir -p $B/k $B/in $B/logs
  rend() { local g=$1 n=$2; $CPU $PY $PR/yaw_apply.py --glb $g --sel $YS --out $B/yaw_$n > /dev/null; ls $B/yaw_$n/*/*.glb > $B/in/list_$n.txt
    for try in 1 2 3; do [ $(ls $B/r0_$n/*/0.png 2>/dev/null | wc -l) -ge $N ] && break; wait_gpu_free a32s3_r0
      $CPU $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $B/in/list_$n.txt --out_root $B/r0_$n --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 > $B/logs/r0_$n.log 2>&1; done
    $PY $K bright --dir $B/r0_$n --out $B/k/bright_$n.json; }
  stat() { $PY -c "import json, numpy as np; b=np.array(list(json.load(open('$1')).values())); print(f'IT|$nm|$2|밝기 평균 {b.mean():.1f} · 목표 ±3 안 {int((abs(b - $T) < 3).sum())} / {len(b)} · 못 미친 물체 {int((b < $T - 3).sum())}')"; }
  rend $O b0; stat $B/k/bright_b0.json 0; KIN=""; BIN=$B/k/bright_b0.json; LAST=""
  for it in $(seq 1 $MAXIT); do
    $PY $K k --glb_in $O --bright $BIN ${KIN:+--kin $KIN} --target $T --gamma 2.2 --kmax 6 --tol 3 --out $B/k/kb$it.json > /dev/null
    if [ -n "$KIN" ] && $PY -c "import json, sys; a=json.load(open('$KIN')); b=json.load(open('$B/k/kb$it.json')); sys.exit(0 if all(abs(a[u]['k'] - b[u]['k']) < 1e-9 for u in b) else 1)"; then break; fi
    $CPU $PY $K scale --glb_in $O --glb_out $B/glbb$it --kjson $B/k/kb$it.json > /dev/null
    rend $B/glbb$it nb$it; KIN=$B/k/kb$it.json; BIN=$B/k/bright_nb$it.json; LAST=$it; stat $BIN $it
    $PY -c "import json, numpy as np, sys; b=np.array(list(json.load(open('$BIN')).values())); sys.exit(0 if (abs(b - $T) < 3).all() else 1)" && break
  done; echo $LAST > $B/LAST; NM=A32x_$nm
  wait_gpu_free a32s3_eval; GLB=$B/glbb$LAST TOK=x NAME=$NM OUT=$B/eval YS=$YS EVAL_GPU=$CUDA_VISIBLE_DEVICES bash $SD/base/base_eval.sh > $B/logs/eval.log 2>&1
  echo "EVAL|$NM|$(grep -aE '2way|10way|^CD	|^EMD	|^FPD	' $FE/out/$NM/values.txt 2>/dev/null | tr -s ' \t\n' ' ')|$(ts)"
  grep -q '^FPD	' $FE/out/$NM/values.txt 2>/dev/null && touch $A/q/$nm.done
done; echo "=== A32S3_END $(ts)"
