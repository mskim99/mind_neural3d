#!/bin/bash
# A32 보조 줄: CD에 필요한 단계만 앞서 돌림 (총괄 12-22 16:07) — 12방위 렌더 → yawsel → 방향 적용 → dist. 피험자 3 · 5 · 6 · 7 · 8 끔 · P2
#  밝기 보정은 재질만 바꿔 CD · EMD가 같음 (ap_P2 520행 전부 차 0, prism_a32/pre/check_ap_P2). 최종 값은 지금 줄(run_a32gen.sh)의 8지표, 여기 값은 먼저 보는 판정
#  겹침 막기: 작업은 prism_a32/pre/<세트> 안에서만. 다 끝난 yawsel · 렌더만 gen/<세트>/yaw로 옮겨 지금 줄이 재사용 — 지금 줄이 그 세트를 이미 시작했으면(yaw/list.txt 있음) 시작도 옮기기도 안 함
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a32/gen; P=$W/prism_a32/pre; mkdir -p $P/q; TR=$MG/repo/third_party/TRELLIS; TEST=$W/data/fMRI-Shape/annotations/core_test_list.txt
R=/home/oem/jhj/fair_eval/fair_eval; PY=/home/oem/jhj/fair_eval/venv/bin/python; BL=$W/tools/blender-4.2.3-linux-x64/blender
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
echo "=== A32PRE 시작 $(ts) | 코드 $(cat $W/prism_a32/code_pre/COMMIT 2>/dev/null)"
for n in 3 5 6 7 8; do for c in off P2; do nm=s${n}_$c; M=$A/$nm/yaw; D=$P/$nm
  [ -f $P/q/$nm.done ] && continue
  [ -f $M/list.txt ] && { echo "PRE|$nm|지금 줄이 이미 시작 — 건너뜀|$(ts)"; continue; }
  [ -f $A/q/$nm.gen ] || { echo "PRE|$nm|생성 완료 표시 없음 — 건너뜀|$(ts)"; continue; }
  [ $c = off ] && tok=$W/prism_a32/off/tok/sub-000${n}_as01_keep/tokens || tok=$W/prism_a32/diag_vit/dump_P2/s$n/tokens
  mkdir -p $D/out; ls $A/$nm/glb/*/*.glb > $D/list.txt
  for try in 1 2; do [ $(ls $D/render/*/11.png 2>/dev/null | wc -l) -ge 104 ] && break; wait_gpu_free a32pre_render
    $CPU $BL -b -t 6 -P $R/scripts/render.py -- --list $D/list.txt --out_root $D/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 > $D/render.log 2>&1; done
  c12=$(ls $D/render/*/11.png 2>/dev/null | wc -l); echo "PRE|$nm|렌더 $c12 / 104|$(ts)"; [ $c12 -ge 104 ] || continue
  wait_gpu_free a32pre_yaw; mgpy $PR/trellis_tools.py yawsel --trellis_repo $TR --frames $D/render --pred $tok --out $D --nview 12 > $D/yawsel.log 2>&1
  [ -f $D/yawsel.json ] || { echo "PRE|$nm|yawsel 실패|$(ts)"; continue; }
  if [ ! -f $M/list.txt ]; then mkdir -p $M; cp $D/yawsel.json $M/.yawsel.tmp && mv -n $M/.yawsel.tmp $M/yawsel.json; mv -nT $D/render $M/render && echo "PRE|$nm|렌더 · yawsel 넘김|$(ts)"
  else echo "PRE|$nm|지금 줄이 먼저 시작 — 넘기지 않음|$(ts)"; fi
  $CPU $PY $PR/yaw_apply.py --glb $A/$nm/glb --sel $D/yawsel.json --out $D/glb > $D/yaw_apply.log 2>&1 || $CPU $W/venv/bin/python $PR/yaw_apply.py --glb $A/$nm/glb --sel $D/yawsel.json --out $D/glb > $D/yaw_apply.log 2>&1
  awk -F/ -v d="$D/glb" 'NF{u=$2; sub(/\r$/,"",u); print u"\t"d"/"u"/"u".glb"}' $TEST > $D/out/pairs.tsv
  (cd $R/scripts && $CPU $PY -I dist.py --pairs $D/out/pairs.tsv --root $R --frame="+x,+y,+z" --out $D/out --workers 6 --no_exact 1 > $D/out/dist.log 2>&1)
  if grep -q DIST_DONE $D/out/dist.log && [ $(wc -l < $D/out/dist_perobj.csv) = 521 ]; then touch $P/q/$nm.done
    echo "PRE|$nm|CD $(awk -F, 'NR>1{a+=$3;b+=$4;n++}END{printf "%.4f EMD %.4f",a/n,b/n}' $D/out/dist_perobj.csv)|$(ts)"
  else echo "PRE|$nm|dist 실패|$(ts)"; fi
done; done; echo "=== A32PRE_END $(ts)"
