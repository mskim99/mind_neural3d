#!/bin/bash
# A12 재실행 (사용자 결정 12-16 19:03, 5090 GPU 1 — 사용자가 직접 실행): 새 Base = 세밀함 조향 + 생성 뒤 GLB 재질 색 × k, 목표 = R나(train GT 130 렌더 평균)
#  k ← k · (T / b)^2.2 (렌더 밝기 ≈ k^(1/2.2)), 최대 3회, |b − T| < 3이면 그 물체는 그대로. 제한: k ≤ 6 · k ≤ 1 / 텍스처 99번째 백분위 (하이라이트)
#  시작점 = 첫 A12 R나 2회째(k2_na · bright_Rna2) — 같은 입력 GLB(prism_a03/gen/base_s42)에 곱하는 k라 이어서 고침
#  평가 = base_eval.sh (8지표 R2 + CLIP, 방향 보정 = Base s42 yawsel), 이름 a12_Rnb
RG=${RUN_GPU:-1}   # 12-16 19:2x: GPU 0이 비면 거기서 (총괄 인계 A13 0단계) — RUN_GPU=0
SD=$(cd "$(dirname "$0")/.." && pwd); GPU=$RG source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$RG
A=$W/prism_a12; G0=$W/prism_a03/gen/base_s42; YS=$W/prism_a03/yaw/base_s42/yawsel.json; PY=$W/venv/bin/python; K=$PR/a12_glbk.py
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
ts() { date '+%m-%d %H:%M:%S'; }
T=$($PY -c "import json, numpy as np; print(round(float(np.mean(list(json.load(open('$A/k/bright_gt130.json')).values()))), 3))")
echo "=== A12 재실행 시작 $(ts) | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cat $SD/../../COMMIT 2>/dev/null) | 목표 R나 $T | 시작 k = k2_na"
[ "$(ls $G0/*/*.glb | wc -l)" = 104 ] || { echo "입력 GLB 104개 아님 — 멈춤"; exit 1; }
wait_gpu_free a12b
rend() {   # rend <GLB 폴더> <이름>
  local g=$1 n=$2; $PY $PR/yaw_apply.py --glb $g --sel $YS --out $A/yaw_$n > /dev/null; ls $A/yaw_$n/*/*.glb > $A/in/list_$n.txt
  for try in 1 2 3; do [ $(ls $A/r0_$n/*/0.png 2>/dev/null | wc -l) -ge 104 ] && break
    $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $A/in/list_$n.txt --out_root $A/r0_$n --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 > $A/logs/r0_$n.log 2>&1; done
  $PY $K bright --dir $A/r0_$n --out $A/k/bright_$n.json; echo "R0|$n|$(ls $A/r0_$n/*/0.png | wc -l) / 104|$(ts)"; }
KIN=$A/k/k2_na.json; BIN=$A/k/bright_Rna2.json; LAST=""
for it in 1 2 3; do
  $PY $K k --glb_in $G0 --bright $BIN --kin $KIN --target $T --gamma 2.2 --kmax 6 --tol 3 --out $A/k/kb$it.json | sed "s/^/KB$it|/"
  if [ $it -gt 1 ] && $PY -c "import json, sys; a=json.load(open('$KIN')); b=json.load(open('$A/k/kb$it.json')); sys.exit(0 if all(abs(a[u]['k'] - b[u]['k']) < 1e-9 for u in b) else 1)"; then echo "KB$it|k가 더 바뀌지 않음 — 멈춤"; break; fi
  $PY $K scale --glb_in $G0 --glb_out $A/glbb$it --kjson $A/k/kb$it.json > /dev/null; rend $A/glbb$it Rnb$it
  KIN=$A/k/kb$it.json; BIN=$A/k/bright_Rnb$it.json; LAST=$it
  $PY -c "import json, numpy as np; b=np.array(list(json.load(open('$BIN')).values())); print(f'IT|$it|밝기 평균 {b.mean():.1f} · 목표 ±3 안 {int((abs(b - $T) < 3).sum())} / {len(b)} · 못 미친 물체 {int((b < $T - 3).sum())} (평균 부족 {np.mean(np.clip($T - b, 0, None)[b < $T - 3]) if (b < $T - 3).any() else 0:.1f})')"
  $PY -c "import json, numpy as np, sys; b=np.array(list(json.load(open('$BIN')).values())); sys.exit(0 if (abs(b - $T) < 3).all() else 1)" && { echo "IT|$it|모두 목표 ±3 안 — 멈춤"; break; }
done
GLB=$A/glbb$LAST TOK=$W/prism_p16/in/s1/tokens NAME=a12_Rnb OUT=$A/eval/Rnb YS=$YS GPU=$RG EVAL_GPU=$RG bash $SD/base/base_eval.sh > $A/logs/eval_Rnb.log 2>&1
echo "EVAL|Rnb|$(grep -aE '10way|^CD' $A/logs/eval_Rnb.log | tr -s ' ' | tr '\n' ' ' | cut -c1-120)|$(ts)"
echo "=== A12B_DONE $(ts) | 최종 = glbb$LAST"
