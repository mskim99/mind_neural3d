#!/bin/bash
# A15 (총괄 인계 12-18, 사용자 지시 02:26): ① 새 Base(12-14 Base GLB + 생성 뒤 재질 밝기 × k) 피험자별 · ② MinD-3D++ 저자 공개 결과 7명 같은 평가 + CLIP 범주
#  ① A12 재실행(a12b_run.sh)과 같은 식: 목표 = train GT 렌더 평균(prism_a12/k/bright_gt130.json, 154.5), k ← k·(T/b)^2.2, tol 3, k ≤ 6 · k ≤ 1/p99, 최대 MAXIT회(기본 3, 설정 원장)
#     시작 k = 1: 보정 전 GLB를 R2 0번 뷰로 렌더해 밝기 b0부터. 평가 = base_eval.sh(R2 8지표 + CLIP, 방향 보정 = 12-14 Base yawsel 그대로)
#  ② run_eval.sh objZ(+x,−z,+y 고정) + d1_clip.py
# 사용: bash run_a15.sh base <k> <입력 GLB 폴더> <yawsel.json> [b0]   (b0 = 보정 전 GLB도 5090에서 8지표)
#       bash run_a15.sh mpp <k>   (prism_e1/shape_sub0<k>.tar 풀고 평가)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=${GPU:-0}   # 12-18 A13: GPU 1은 사용자가 GPU=1로 직접 실행
PY=$W/venv/bin/python; K=$PR/a12_glbk.py; MAXIT=${MAXIT:-3}
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
MODE=$1; S=$2
if [ $MODE = base ]; then
  G0=$3; YS=$4; A=${AD:-$W/prism_a15/s$S}; NB=${NM:-A15_nb_s$S}; mkdir -p $A/k $A/in $A/logs   # 12-18 A14 S3: AD(작업 폴더) · NM(평가 이름) 주면 그쪽으로
  T=$($PY -c "import json, numpy as np; print(round(float(np.mean(list(json.load(open('$W/prism_a12/k/bright_gt130.json')).values()))), 3))")
  echo "=== A15 ① 피험자 $S 시작 $(ts) | 입력 $G0 | yawsel $YS | 목표 $T | 최대 $MAXIT회"
  [ "$(ls $G0/*/*.glb | wc -l)" = 104 ] || { echo "입력 GLB 104개 아님 — 멈춤"; exit 1; }
  wait_gpu_free a15
  rend() {
    local g=$1 n=$2; $PY $PR/yaw_apply.py --glb $g --sel $YS --out $A/yaw_$n > /dev/null; ls $A/yaw_$n/*/*.glb > $A/in/list_$n.txt
    for try in 1 2 3; do [ $(ls $A/r0_$n/*/0.png 2>/dev/null | wc -l) -ge 104 ] && break
      $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $A/in/list_$n.txt --out_root $A/r0_$n --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 > $A/logs/r0_$n.log 2>&1; done
    $PY $K bright --dir $A/r0_$n --out $A/k/bright_$n.json; echo "R0|$n|$(ls $A/r0_$n/*/0.png | wc -l) / 104|$(ts)"; }
  stat() { $PY -c "import json, numpy as np; b=np.array(list(json.load(open('$1')).values())); print(f'IT|$2|밝기 평균 {b.mean():.1f} · 목표 ±3 안 {int((abs(b - $T) < 3).sum())} / {len(b)} · 못 미친 물체 {int((b < $T - 3).sum())}')"; }
  rend $G0 b0; stat $A/k/bright_b0.json 0
  KIN=""; BIN=$A/k/bright_b0.json; LAST=""
  for it in $(seq 1 $MAXIT); do
    if [ -f $A/k/kb$it.json ] && [ -d $A/glbb$it ]; then echo "KB$it|있음 — 이어서"; else
      $PY $K k --glb_in $G0 --bright $BIN ${KIN:+--kin $KIN} --target $T --gamma 2.2 --kmax 6 --tol 3 --out $A/k/kb$it.json | sed "s/^/KB$it|/"
      if [ -n "$KIN" ] && $PY -c "import json, sys; a=json.load(open('$KIN')); b=json.load(open('$A/k/kb$it.json')); sys.exit(0 if all(abs(a[u]['k'] - b[u]['k']) < 1e-9 for u in b) else 1)"; then echo "KB$it|k가 더 바뀌지 않음 — 멈춤"; break; fi
      $PY $K scale --glb_in $G0 --glb_out $A/glbb$it --kjson $A/k/kb$it.json > /dev/null; fi
    rend $A/glbb$it nb$it; KIN=$A/k/kb$it.json; BIN=$A/k/bright_nb$it.json; LAST=$it; stat $BIN $it
    $PY -c "import json, numpy as np, sys; b=np.array(list(json.load(open('$BIN')).values())); sys.exit(0 if (abs(b - $T) < 3).all() else 1)" && { echo "IT|$it|모두 목표 ±3 안 — 멈춤"; break; }
  done
  echo $LAST > $A/LAST
  GLB=$A/glbb$LAST TOK=x NAME=$NB OUT=$A/eval_nb YS=$YS EVAL_GPU=${GPU:-0} bash $SD/base/base_eval.sh > $A/logs/eval_nb.log 2>&1
  echo "EVAL|$NB|$(grep -aE '10way|^CD' $A/logs/eval_nb.log | tr -s ' ' | tr '\n' ' ' | cut -c1-120)|$(ts)"
  if [ "$5" = b0 ]; then GLB=$G0 TOK=x NAME=A15_b0_s$S OUT=$A/eval_b0 YS=$YS EVAL_GPU=${GPU:-0} bash $SD/base/base_eval.sh > $A/logs/eval_b0.log 2>&1
    echo "EVAL|b0_s$S|$(grep -aE '10way|^CD' $A/logs/eval_b0.log | tr -s ' ' | tr '\n' ' ' | cut -c1-120)|$(ts)"; fi
  echo "=== A15_BASE_DONE s$S $(ts) | 최종 glbb$LAST"
elif [ $MODE = mpp ]; then
  E=$W/prism_e1; A=$W/prism_a15/mpp; mkdir -p $A/logs
  [ -d $E/shape_sub0$S ] || (cd $E && tar xf shape_sub0$S.tar --exclude='*/._*')
  echo "=== A15 ② MinD-3D++ 피험자 $S $(ts) | obj $(ls $E/shape_sub0$S/*.obj | wc -l)"
  wait_gpu_free a15m
  bash $FE/run_eval.sh A15_mpp_s$S $E/shape_sub0$S objZ 0 > $A/logs/eval_s$S.log 2>&1
  mgpy $PR/d1_clip.py --out $A/clip --dirs A15_mpp_s$S=$FE/out/A15_mpp_s$S/render_R2 > $A/logs/clip_s$S.log 2>&1
  echo "EVAL|mpp_s$S|$(grep -aE '10way|^CD|EVAL_DONE' $A/logs/eval_s$S.log | tr -s ' ' | tr '\n' ' ' | cut -c1-160)|$(tail -1 $A/logs/clip_s$S.log)|$(ts)"
fi
