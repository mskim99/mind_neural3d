#!/bin/bash
# 평가 줄 4 (12-08 15:4x, 총괄 · 사용자 15:41: N-1 철회 · G-14 확장 취소 · 순서 A-18 → G-15 → A-19 → G-14 나머지)
#  run_q2_a19_g14.sh · run_q3_g14x.sh를 대체 (그 둘이 사용자 손으로 꺼진 뒤 시작). A-18 세 세트가 끝난 뒤
#  한 번에 하나씩, 와 있는 것 중 우선순위 높은 것부터: G-15 → A-19 → G-14 r05 · r07 · c05 → "검색 물체 그대로"(retr) 기준선
#  방향: G-15 · G-14 = P-10 토큰 대 12방위 yawsel(기준 절차), A-19 = 자기 토큰 yawsel, retr = 정규 축 그대로
# 사용: nohup bash .../run_q4.sh > /home/oem/jhj/MinD-3D++/logs/q4.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender
export FE_PY=$F/venv/bin/python FE_BLENDER=$BL TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
G14=$W/prism_g14; RJ=$G14/in/retrieval.json
retr() { local E=g14_retr O=$V/out/g14_retr RD=$G14/retr_obj FD=$G14/retr_flat; mkdir -p $RD $FD $O/logs $G14/out
  $PY - $RJ $W/data/shapenet_b $RD $FD <<'P'
import sys, json, os
R = json.load(open(sys.argv[1])); D, RD, FD = sys.argv[2:]
for u, r in R.items():
    src = f"{D}/{r['ret_cat']}/{r['ret']}"
    for l, t in ((f'{RD}/{u}', src), (f'{FD}/{u}.obj', f'{src}/models/model_normalized.obj')):
        if not os.path.lexists(l): os.symlink(t, l)
print('RETR_LINKS', len(R))
P
  if [ ! -f $O/tex_R2.json ]; then wait_gpu_free $E; ls $RD/*/models/model_normalized.obj > $O/rlist.txt
    $BL -b -t 4 -P $V/scripts/render.py -- --list $O/rlist.txt --out_root $O/render_R2 --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30,60:30,120:30,180:30,240:30,300:30 --name shapenet 2>&1 | grep -E "FAIL" | head -3
    cut -d/ -f2 $V/core_test_list.txt | tr -d '\r' | sed '/^$/d' > $O/keys.txt
    $FE_PY $V/scripts/tex.py --pred $O/render_R2 --gt $V/gt_render/R2 --keys $O/keys.txt --out $O/tex_R2.json > $O/logs/tex_R2.log 2>&1; fi
  grep -q "^CD" $O/values.txt 2>/dev/null || FE_SKIP_TEX=1 bash $V/run_eval.sh $E $FD objY 0 > $F/logs/eval_$E.log 2>&1
  mgpy $PR/d1_clip.py --out $G14/clip --dirs retr=$O/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
  cp $O/values.txt $G14/out/values_retr.txt; cp $O/dist_perobj.csv $G14/out/dist_perobj_retr.csv; touch $G14/out/retr.done
  echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $O/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  (cd $V/out && tar cf $G14/g14_retr.tar $E/values.txt $E/dist_perobj.csv $E/render_R2/*/0.png); echo "=== SET_DONE g14_retr $(date +%H:%M:%S)"; }
echo "=== 평가 줄 4 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
while pgrep -f 'run_q2_a19_g14.sh|run_q3_g14x.sh' > /dev/null; do sleep 30; done
until [ $(ls $W/prism_a18/out/*.done 2>/dev/null | wc -l) -ge 3 ]; do sleep 60; done
echo "=== A-18 세 세트 끝 · 이전 줄 없음 확인 $(date +%H:%M:%S)"
idle=0
while :; do
  dn() { [ -f $1/out/$2.done ]; }
  all=1; for x in "$W/prism_g15 g15" "$W/prism_a19 a19" "$G14 r05" "$G14 r07" "$G14 c05" "$G14 retr"; do set -- $x; dn $1 $2 || all=0; done; [ $all = 1 ] && break
  if ! dn $W/prism_g15 g15 && ready $W/prism_g15/in/g15; then evalset $W/prism_g15 $W/prism_g15/in/g15 g15_s1 own; idle=0; continue; fi
  if ! dn $W/prism_a19 a19 && ready $W/prism_a19/in/a19; then
    if [ -d $W/prism_a19/in/a19/tokens ] || [ -d $W/prism_a19/in/tokens ]; then TK_FALLBACK=$W/prism_a19/in/tokens evalset $W/prism_a19 $W/prism_a19/in/a19 a19_s1 own; idle=0; continue; fi; fi
  did=0; for s in r05 r07 c05; do dn $G14 $s && continue; ready $G14/in/$s || continue; evalset $G14 $G14/in/$s g14_$s own; did=1; break; done
  [ $did = 1 ] && { idle=0; continue; }
  if ! dn $G14 retr && [ -f $RJ ]; then retr; continue; fi
  idle=$((idle+1)); [ $idle -gt 360 ] && { echo "6시간 새 세트 없음 — 멈춤"; break; }; sleep 60
done
echo "=== Q4_DONE $(date +%H:%M:%S)"
