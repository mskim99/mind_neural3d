#!/bin/bash
# 정성 먼저 (12-08, 총괄 전달 · 사용자 13:56 "오늘 보고용 정성을 먼저"): 세트마다 정성 그림용 31개(qual31.txt)만 방향 보정 → R2 뷰 0 렌더(1024, 평가와 같은 인자)
#  정량 평가(run_a18_eval · run_q2_a19_g14)와 따로 돈다 — 31개뿐이라 GPU 0을 같이 써도 가벼움. 다른 사람 작업이 있으면 기다림
#  p10 모드 = P-10 yawsel 그대로 (A-18), own 모드 = 자기 토큰 대 12방위 렌더 yawsel (A-19), ownp10 = P-10 토큰으로 12방위 yawsel (G-14: 같은 모델 토큰, 형상 출발점만 다름) — 31개 GLB(+ own이면 토큰 31개)가 오면 시작
#  12-08 14:4x: yawsel 전 GPU 여유 16 GB 대기 + 실패하면 다시 시도(N-1 생성과 겹쳐 OOM 났던 것)
#  결과: $W/prism_qual31/<이름>/render/<uid>/0.png (+ yawsel.json), 세트마다 qual31_<이름>.tar
# 사용: nohup bash .../run_qual31.sh <이름>=<세트 폴더>:<p10|own> ... > logs/qual31.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; V=/home/oem/jhj/fair_eval/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender; Q=$W/qual31.txt; O=$W/prism_qual31; mkdir -p $O
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 20; done; }
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
echo "=== 정성 31개 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | $*"
left=("$@")
while [ ${#left[@]} -gt 0 ]; do
  next=()
  for it in "${left[@]}"; do N=${it%%=*}; r=${it#*=}; S=${r%%:*}; M=${r##*:}; G=$S; [ -d $S/gen ] && G=$S/gen
    n=0; for u in $(cat $Q); do [ -f $G/$u/$u.glb ] && n=$((n+1)); done
    TK=$S/tokens; [ -d $TK ] || TK=$(dirname $S)/tokens; [ $M = ownp10 ] && TK=$W/prism_p10/in/tokens; nt=0; [ $M != p10 ] && for u in $(cat $Q); do [ -f $TK/$u.npy ] && nt=$((nt+1)); done
    if [ $n -lt 31 ] || { [ $M != p10 ] && [ $nt -lt 31 ]; }; then next+=("$it"); continue; fi
    wait_gpu_free q31_$N; D=$O/$N; mkdir -p $D/sub $D/tok
    for u in $(cat $Q); do mkdir -p $D/sub/$u; ln -sfn $G/$u/$u.glb $D/sub/$u/$u.glb; done
    if [ $M != p10 ]; then for u in $(cat $Q); do ln -sfn $TK/$u.npy $D/tok/$u.npy; done
      ls $D/sub/*/*.glb > $D/l12.txt
      $BL -b -t 4 -P $V/scripts/render.py -- --list $D/l12.txt --out_root $D/r12 --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
        --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -3
      freewait 16000; mgpy $PR/trellis_tools.py yawsel --frames $D/r12 --pred $D/tok --out $D --nview 12 2>&1 | grep -E "YAWSEL_DONE|Error"; SEL=$D/yawsel.json
      [ -f $SEL ] || { echo "Q31|$N|yawsel 실패 — 다시 시도"; next+=("$it"); continue; }
    else SEL=$W/prism_p10/yaw/yawsel.json; fi
    $PY $PR/yaw_apply.py --glb $D/sub --sel $SEL --out $D/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
    ls $D/yawg/*/*.glb > $D/l0.txt
    $BL -b -t 4 -P $V/scripts/render.py -- --list $D/l0.txt --out_root $D/render --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 2>&1 | grep -E "FAIL" | head -3
    (cd $O && tar cf $O/qual31_$N.tar $N/render $( [ -f $N/yawsel.json ] && echo $N/yawsel.json))
    echo "=== Q31_DONE $N $(ls $D/render/*/0.png | wc -l)장 $(date +%H:%M:%S)"
  done
  left=("${next[@]}"); [ ${#left[@]} -gt 0 ] && sleep 60
done
echo "=== Q31_ALL_DONE $(date +%H:%M:%S)"
