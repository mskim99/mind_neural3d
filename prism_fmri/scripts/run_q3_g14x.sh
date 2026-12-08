#!/bin/bash
# G-14 확장 (12-08, 사용자 확인 15:00 · 총괄 인계 "⚠ 추가"): 평가 줄 2(run_q2_a19_g14.sh)가 끝난 뒤
#  ① 남은 G-14 세트(r08 · r09 등, 104 + glb sha256 온 것)를 같은 절차(P-10 토큰 yawsel)로 8지표
#  ② 기준선 retr = 검색된 train GT 메시를 그대로 결과로 — GT 렌더와 같은 인자(정규 축, 방향 보정 없음, metallic 그대로)로 R2 렌더 → tex.py → run_eval(FE_SKIP_TEX=1, objY 축)로 CD · EMD · FPD
#  ③ 104개 거리 표(g14_copychk.py, 104개 목록)
# 사용: nohup bash .../run_q3_g14x.sh > /home/oem/jhj/MinD-3D++/logs/q3_g14x.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender
export FE_PY=$F/venv/bin/python FE_BLENDER=$BL TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
G14=$W/prism_g14; RJ=$G14/in/retrieval.json
echo "=== G-14 확장 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
until grep -q "Q2_A19_G14_DONE" $W/logs/q2_a19_g14.log 2>/dev/null; do sleep 60; done
echo "=== 평가 줄 2 끝 확인 $(date +%H:%M:%S)"
# ② retr 기준선 (먼저 — 세트가 아직 안 왔을 수 있음)
E=g14_retr; O=$V/out/$E; RD=$G14/retr_obj; FD=$G14/retr_flat; mkdir -p $RD $FD $O/logs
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
[ -f $O/values.txt ] && grep -q "^CD" $O/values.txt || FE_SKIP_TEX=1 bash $V/run_eval.sh $E $FD objY 0 > $F/logs/eval_$E.log 2>&1
mgpy $PR/d1_clip.py --out $G14/clip --dirs retr=$O/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
mkdir -p $G14/out; cp $O/values.txt $G14/out/values_retr.txt; cp $O/dist_perobj.csv $G14/out/dist_perobj_retr.csv
echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $O/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
(cd $V/out && tar cf $G14/g14_retr.tar $E/values.txt $E/dist_perobj.csv $E/render_R2/*/0.png)
# ① 남은 세트 — 평가 줄 2의 evalset과 같은 절차 (P-10 토큰 yawsel)
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
YS_P10=$W/prism_p10/yaw/yawsel.json; freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
idle=0
while [ $idle -lt 180 ]; do did=0   # 새 세트 없이 3시간이면 멈춤
  for S in $G14/in/*/; do S=${S%/}; s=$(basename $S); [ -f $G14/out/$s.done ] && continue; ready $S || continue
    evalset $G14 $S g14_$s own; did=1; done
  [ $did = 1 ] && idle=0 || { idle=$((idle+1)); sleep 60; }
  n=0; for S in $G14/in/*/; do [ -f $G14/out/$(basename ${S%/}).done ] && n=$((n+1)); done
  [ $n -ge 5 ] && break
done
# ③ 104개 거리 표
cut -d/ -f2 $V/core_test_list.txt | tr -d '\r' | sed '/^$/d' > $G14/all104.txt
nice -n 10 $FE_PY $PR/g14_copychk.py $RJ $G14/all104.txt $G14/copychk104.json 2>&1 | tail -2
echo "=== Q3_G14X_DONE $(date +%H:%M:%S)"
