#!/bin/bash
# G-15 정성 31개 뒤 (12-08, 총괄 · 사용자 16:56): mix · top1 두 세트의 정성 렌더(run_qual31)가 끝나면
#  ① 가중치 1등 train 물체(top1.json)를 GT 렌더 인자(정규 축)로 뷰 0 렌더 — CPU(GPU는 평가가 씀), 우리 CPU 몫
#  ② 복사 확인 g15_copychk.py (결과 mix · top1 vs 1등 물체 vs GT vs P-10) → g15_q31.tar
# 사용: nohup bash .../run_g15_q31after.sh > /home/oem/jhj/MinD-3D++/logs/g15_q31after.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; V=/home/oem/jhj/fair_eval/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender; O=$W/prism_qual31
echo "=== G-15 정성 뒤 걸어 둠 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
until [ $(grep -c "Q31_DONE g15_" $W/logs/qual31_g15b.log 2>/dev/null) -ge 2 ]; do sleep 30; done
TJ=$(find $W/prism_g15 -maxdepth 3 -name 'top1*.json' | head -1); echo "top1 = $TJ"; [ -n "$TJ" ] || { echo "top1.json 없음 — 멈춤"; exit 1; }
mkdir -p $O/g15_top1obj
$PY - $TJ $W/qual31.txt $W/data/shapenet_b $O/g15_top1obj/list.txt $O/g15_top1obj/map.json <<'P'
import sys, json, re, glob
T = json.load(open(sys.argv[1])); Q = open(sys.argv[2]).read().split(); D = sys.argv[3]; L, M = [], {}
for u in Q:
    v = json.dumps(T[u]) if not isinstance(T[u], str) else T[u]
    for i in [x for x in re.findall(r'[0-9a-f]{20,40}', v) if x != u]:
        g = glob.glob(f'{D}/*/{i}/models/model_normalized.obj')
        if g: L.append(g[0]); M[u] = i; break
open(sys.argv[4], 'w').write('\n'.join(L) + '\n'); json.dump(M, open(sys.argv[5], 'w'), indent=0); print('TOP1', len(M), '/', len(Q))
P
CUDA_VISIBLE_DEVICES="" $BL -b -t 6 -P $V/scripts/render.py -- --list $O/g15_top1obj/list.txt --out_root $O/g15_top1obj/render --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --name shapenet 2>&1 | grep -E "FAIL|RENDER_DONE"
F=/home/oem/jhj/fair_eval
$F/venv/bin/python $PR/g15_copychk.py $TJ $W/qual31.txt $W/prism_g15/copychk_q31.json mix=$W/prism_g15/in/mix onlytop1=$W/prism_g15/in/top1 2>&1 | tail -4
cp $TJ $O/g15_top1obj/top1.json
(cd $O && tar cf $W/prism_g15/g15_q31.tar g15_mix/render g15_top1/render g15_top1obj/render g15_top1obj/map.json g15_top1obj/top1.json $( [ -f g15_mix/yawsel.json ] && echo g15_mix/yawsel.json g15_top1/yawsel.json)) && (cd $W/prism_g15 && tar rf g15_q31.tar copychk_q31.json)
echo "=== G15_Q31_DONE $(date +%H:%M:%S)"
