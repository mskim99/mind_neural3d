#!/bin/bash
# G-20 qual26 정성 렌더 + G-20k test 104 8지표 (12-09, 총괄 전달): A-18b 끝난 뒤, GPU 0만
#  ① G-20 qual26 (prism_g20/full26/pack_b06/{base,k}): 세트마다 자기 토큰(P-10 train 검증) 12방위 yawsel → R2와 같은 카메라 6방위 렌더 → CLIP category
#  ② G-20k test 104 (prism_g20k/in/s3_b06): evalset own(형상 단계가 β 0.6 기존과 달라 자기 yawsel, 토큰 = 5090 P-10 test 추론) → 8지표 + CLIP + 밝기
# 사용: nohup bash .../run_g20_q.sh > /home/oem/jhj/MinD-3D++/logs/g20_q.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender
export FE_PY=$F/venv/bin/python FE_BLENDER=$BL TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
echo "=== G-20 q 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
until grep -q -E "A18B_DONE" $W/logs/a18b.log; do sleep 60; done
P=$W/prism_g20/full26/pack_b06
until [ -f $P/glb.sha256 ] && [ $(ls $P/base/*.glb $P/k/*.glb 2>/dev/null | wc -l) -ge 52 ]; do sleep 60; done
(cd $P && sha256sum -c --quiet glb.sha256 && echo "G20 SHA OK")
for s in base k; do
  mkdir -p $P/flat_$s; for g in $P/$s/*.glb; do u=$(basename $g .glb); mkdir -p $P/flat_$s/$u; ln -sfn $g $P/flat_$s/$u/$u.glb; done
  ls $P/$s/*.glb > $P/l12_$s.txt
  $BL -b -t 4 -P $V/scripts/render.py -- --list $P/l12_$s.txt --out_root $P/r12_$s --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -3
  freewait 16000; mgpy $PR/trellis_tools.py yawsel --frames $P/r12_$s --pred $W/prism_g17/tok --out $P/yaw_$s --nview 12 2>&1 | grep -E "YAWSEL_DONE|Error"
  $PY $PR/yaw_apply.py --glb $P/flat_$s --sel $P/yaw_$s/yawsel.json --out $P/yawg_$s | grep -o "YAWAPPLY_DONE [0-9]*개"
  ls $P/yawg_$s/*/*.glb > $P/lq_$s.txt
  $BL -b -t 4 -P $V/scripts/render.py -- --list $P/lq_$s.txt --out_root $P/qr_$s --camera_dist 1.5 --fov 56 --views 0:30,60:30,120:30,180:30,240:30,300:30 --metallic0 2>&1 | grep -E "FAIL|RENDER_DONE"
done
mgpy $PR/d1_clip.py --out $P/clip --dirs base=$P/qr_base k=$P/qr_k 2>&1 | grep -aE "CLIP_DONE|Error" | tail -2
echo "=== G20_QUAL_DONE $(date +%H:%M:%S)"
T=$W/prism_g20k; export TK_FALLBACK=$W/prism_g19c/infer_test/sub-0001_keep/tokens
until ready $T/in/s3_b06; do sleep 60; done
evalset $T $T/in/s3_b06 g20k_s3_b06 own
$PY $W/logs/bright_sets.py a18_s3_b06 g20k_s3_b06 > $T/out/bright.txt 2>&1; cat $T/out/bright.txt
echo "=== G20K_DONE $(date +%H:%M:%S)"
