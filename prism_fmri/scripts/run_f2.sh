#!/bin/bash
# F-2 (11-29, 5090 GPU 0): F-1 큰 실패 물체만 생성 seed를 바꿔 다시 — 학습 없음, 두 모델 고정 · 이미 있는 예측 토큰 · 텍스트판(조향 없음)
#  대상 = 피험자마다 기존 Ours · F-1 중 하나라도 CD > 5 (seed 42 기준) → $O/targets_sNN.txt (syn/uid, 로컬에서 만들어 올림)
#  (모델 × 피험자 × seed)마다: gen --seed --gen_names → 12방위 렌더 → yawsel(규칙대로 다시 고름) → yaw_apply → shape_eval_list.sh(CD · EMD · FPD, 물체별 dist_perobj.csv)
#  seed 42는 피험자 1번만(재현 확인), 나머지는 SEEDS(기본 1 2)
# 사용: nohup bash $PR/scripts/run_f2.sh > $W/logs/f2.log 2>&1 < /dev/null & disown
GPU=0 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
PY=$W/venv/bin/python; O=$W/prism_f2; TM=microsoft/TRELLIS-text-base; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
export FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
declare -A CR=([fullausvp]=$W/prism_full/eval_ausvp [f1]=$W/prism_full/eval_ausvp_app)
post() {   # $1 모델 $2 피험자 $3 seed
  local m=$1 n=$2 sd=$3; local D=$O/${m}_s${n}_seed$sd E=f2_${m}_s${n}_seed$sd; local K=$(wc -l < $O/targets_s$n.txt)
  if [ ! -f $D/yawsel.json ]; then
    ls $D/raw/*/*.glb > $D/list.txt
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $D/list.txt --out_root $D/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 6000; trel yawsel --frames $D/render --pred ${CR[$m]}/infer/s$n/sub-00${n}_keep/tokens --out $D --nview 12 | grep -E "YAWSEL_DONE|Error|없음"
  fi
  [ $(ls $D/glb/*/*.glb 2>/dev/null | wc -l) -ge $K ] || $PY $PR/yaw_apply.py --glb $D/raw --sel $D/yawsel.json --out $D/glb | grep YAWAPPLY
  [ -f $V/out/$E/values.txt ] || bash $PR/scripts/shape_eval_list.sh $E $D/glb $O/targets_s$n.txt
  echo "F2|$m|s$n|seed$sd|$(ls $D/glb/*/*.glb 2>/dev/null | wc -l)/$K|$(date +%H:%M:%S)"
}
cd $W/run; wait_gpu_free f2
JOBS="fullausvp:01:42 f1:01:42"
for sd in ${SEEDS:-1 2}; do for n in 01 02 03 05 06 07 08; do for m in fullausvp f1; do JOBS="$JOBS $m:$n:$sd"; done; done; done
for j in $JOBS; do
  IFS=: read m n sd <<< "$j"; D=$O/${m}_s${n}_seed$sd; K=$(wc -l < $O/targets_s$n.txt); mkdir -p $D
  awk -F/ 'NF{print $2}' $O/targets_s$n.txt | tr -d '\r' > $D/names.txt
  freewait 19000
  [ $(ls $D/raw/*/*.glb 2>/dev/null | wc -l) -ge $K ] || trel gen --pred ${CR[$m]}/infer/s$n/sub-00${n}_keep/tokens --slat_text ${CR[$m]}/text/s$n/prompt.json \
      --text_model $TM --seed $sd --gen_names $D/names.txt --out $D/raw | grep -E "GEN_DONE|Error|없음"
  echo "T|$m|s$n|seed$sd|GLB $(ls $D/raw/*/*.glb 2>/dev/null | wc -l)/$K|$(date +%H:%M:%S)"
  while [ $(jobs -rp | wc -l) -ge 3 ]; do sleep 20; done   # 렌더 · 평가는 3개까지만 겹침 (CPU 몫 안)
  post $m $n $sd &
done
wait
echo "=== F2_DONE $(date +%H:%M:%S)"
