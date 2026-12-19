#!/bin/bash
# A21 (총괄 인계 12-19, 사용자 확인 17:15 · 변경 12-20 01:11): AP(9번 104) · APAC(11번 220) × {full = 7명 섞은 Perceptive 켬, offP = 끔}
#  생성은 4090 (from4090/a21/<세트>/<uid>/<uid>.glb + RELAY.done). 5090 = 밝기 후처리 · 평가만, A19 작업자가 모두 끝난 뒤
#  방향 보정: full에서 자기 yawsel(12방위 렌더 + 켬 토큰) → offP도 같은 파일 (같은 구조 → 같은 yawsel, 12-07 규칙)
#  밝기 후처리: run_a15.sh base와 같은 식(목표 = bright_gt130 평균, γ 2.2, tol 3, kmax 6, MAXIT 3), 물체 수만 세트마다
#  평가: AP = base_eval.sh(8지표 R2 + CLIP) + 밝기 · 채도 / APAC = shape_eval_list.sh(CD · EMD · FPD, 목록 apac_sub0011_list.txt)
# 사용: GPU=0 nohup bash run_a21.sh > $W/prism_a21/logs/worker0.log 2>&1 < /dev/null &   (GPU 1은 사용자가 GPU=1로 — 같은 작업 줄을 나눠 받음)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
G=${GPU:-0}; export CUDA_VISIBLE_DEVICES=$G
PY=$W/venv/bin/python; K=$PR/a12_glbk.py; MAXIT=${MAXIT:-3}
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
A=$W/prism_a21; IN=$W/from4090/a21; NS=$W/from4090/a20ns; Q=$A/q; mkdir -p $A/logs $Q $A/yaw
declare -A NN=([ap]=104 [apac]=220) SUB=([ap]=sub-0009 [apac]=sub-0011) LS=([ap]=$DR/annotations/core_test_list.txt [apac]=$DR/annotations/apac_sub0011_list.txt)
T=$($PY -c "import json, numpy as np; print(round(float(np.mean(list(json.load(open('$W/prism_a12/k/bright_gt130.json')).values()))), 3))")
echo "=== A21 작업자 GPU $G 시작 $(ts) | 코드 $(cat $A/code/COMMIT 2>/dev/null) | 밝기 목표 $T | ft_mix $(md5sum < $NS/ft_mix.pt | cut -c1-8)"
# A19 먼저: A19 작업자가 하나라도 돌면 기다림
while pgrep -f 'scripts/a19/run_a19' > /dev/null; do sleep 300; done
echo "=== A19 작업자 없음 확인 $(ts)"
[ -z "$(others_on_gpu)" ] || { echo "GPU $G에 다른 사람 작업 — 멈춤"; exit 1; }

yawsel() {   # yawsel <ap|apac> : full GLB + 켬 토큰으로 12방위 방향 보정
  local x=$1 Y=$A/yaw/$1; mkdir -p $Y; [ -f $Y/yawsel.json ] && return
  ls $IN/${x}_full/*/*.glb > $Y/list.txt
  for try in 1 2; do [ $(ls $Y/render/*/11.png 2>/dev/null | wc -l) -ge ${NN[$x]} ] && break
    $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 > $A/logs/yawrender_$x.log 2>&1; done
  wait_gpu_free a21_yaw; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $NS/${SUB[$x]}/on/tokens --out $Y --nview 12 2>&1 | grep -aE "YAWSEL_DONE|Error|없음"
  echo "YAW|$x|$( [ -f $Y/yawsel.json ] && echo 있음 || echo 없음)|$(ts)"; }

bright() {   # bright <세트> <x> <yawsel> → $B/glbb<LAST>  (run_a15.sh base 밝기 부분과 같은 식, 물체 수 N)
  local s=$1 x=$2 YS=$3 N=${NN[$2]} G0=$IN/$1 B=$A/pp/$1; mkdir -p $B/k $B/in $B/logs
  rend() { local g=$1 n=$2; $PY $PR/yaw_apply.py --glb $g --sel $YS --out $B/yaw_$n > /dev/null; ls $B/yaw_$n/*/*.glb > $B/in/list_$n.txt
    for try in 1 2 3; do [ $(ls $B/r0_$n/*/0.png 2>/dev/null | wc -l) -ge $N ] && break
      $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $B/in/list_$n.txt --out_root $B/r0_$n --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 > $B/logs/r0_$n.log 2>&1; done
    $PY $K bright --dir $B/r0_$n --out $B/k/bright_$n.json; echo "R0|$s|$n|$(ls $B/r0_$n/*/0.png | wc -l) / $N|$(ts)"; }
  stat() { $PY -c "import json, numpy as np; b=np.array(list(json.load(open('$1')).values())); print(f'IT|$s|$2|밝기 평균 {b.mean():.1f} · 목표 ±3 안 {int((abs(b - $T) < 3).sum())} / {len(b)} · 못 미친 물체 {int((b < $T - 3).sum())}')"; }
  rend $G0 b0; stat $B/k/bright_b0.json 0
  local KIN="" BIN=$B/k/bright_b0.json LAST="" it
  for it in $(seq 1 $MAXIT); do
    if [ -f $B/k/kb$it.json ] && [ -d $B/glbb$it ]; then echo "KB$it|있음 — 이어서"; else
      $PY $K k --glb_in $G0 --bright $BIN ${KIN:+--kin $KIN} --target $T --gamma 2.2 --kmax 6 --tol 3 --out $B/k/kb$it.json | sed "s/^/KB$it|/"
      if [ -n "$KIN" ] && $PY -c "import json, sys; a=json.load(open('$KIN')); b=json.load(open('$B/k/kb$it.json')); sys.exit(0 if all(abs(a[u]['k'] - b[u]['k']) < 1e-9 for u in b) else 1)"; then echo "KB$it|k가 더 바뀌지 않음 — 멈춤"; break; fi
      $PY $K scale --glb_in $G0 --glb_out $B/glbb$it --kjson $B/k/kb$it.json > /dev/null; fi
    rend $B/glbb$it nb$it; KIN=$B/k/kb$it.json; BIN=$B/k/bright_nb$it.json; LAST=$it; stat $BIN $it
    $PY -c "import json, numpy as np, sys; b=np.array(list(json.load(open('$BIN')).values())); sys.exit(0 if (abs(b - $T) < 3).all() else 1)" && { echo "IT|$s|$it|모두 목표 ±3 안 — 멈춤"; break; }
  done
  echo $LAST > $B/LAST; }

ORDER="ap_full apac_full ap_offP apac_offP"
while true; do
  P=""; WAIT=0
  for j in $ORDER; do [ -e $Q/$j.claim ] && continue
    x=${j%_*}; [ -f $IN/$j/RELAY.done ] && [ "$(ls $IN/$j/*/*.glb 2>/dev/null | wc -l)" = ${NN[$x]} ] || { WAIT=1; continue; }
    [[ $j == *_offP ]] && [ ! -f $A/yaw/$x/yawsel.json ] && { WAIT=1; continue; }   # offP는 full의 yawsel을 기다림
    mkdir $Q/$j.claim 2>/dev/null && { P=$j; break; }
  done
  if [ -z "$P" ]; then [ $WAIT = 1 ] && { sleep 120; continue; }; break; fi
  echo "$G $(ts)" > $Q/$P.claim/info; echo "JOB|$P|시작|GPU $G|$(ts)"
  x=${P%_*}; [[ $P == *_full ]] && yawsel $x
  YS=$A/yaw/$x/yawsel.json; [ -f $YS ] || { echo "JOB|$P|yawsel 없음 — 건너뜀|$(ts)"; continue; }
  bright $P $x $YS 2>&1 | grep -aE "^(R0|IT|KB)"; B=$A/pp/$P; GL=$B/glbb$(cat $B/LAST)
  if [ $x = ap ]; then
    wait_gpu_free a21_eval; GLB=$GL TOK=x NAME=A21_$P OUT=$B/eval YS=$YS EVAL_GPU=$G bash $SD/base/base_eval.sh > $B/logs/eval.log 2>&1
    $PY $W/mind_neural3d/prism_fmri/scripts/a17_lstat.py $FE/out/A21_$P/render_R2 --json $B/L.json > /dev/null 2>&1
    echo "EVAL|A21_$P|$(grep -aE '10way|^CD|^EMD	|^FPD' $FE/out/A21_$P/values.txt | tr -s ' \t\n' ' ')|$(ts)"
  else
    $PY $PR/yaw_apply.py --glb $GL --sel $YS --out $B/yawg > /dev/null
    bash $W/mind_neural3d/prism_fmri/scripts/shape_eval_list.sh A21_$P $B/yawg ${LS[apac]} | tail -1
  fi
  [ -f $FE/out/A21_$P/values.txt ] && touch $Q/$P.done && echo "JOB|$P|끝|GPU $G|$(ts)"
done
echo "=== A21_WORKER_END GPU $G $(ts) | 끝난 세트 $(ls -d $Q/*.done 2>/dev/null | wc -l) / 4"
