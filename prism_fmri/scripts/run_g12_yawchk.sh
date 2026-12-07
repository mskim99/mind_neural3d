#!/bin/bash
# G-12 방향 보정 ① 부호 확인 (12-08, 5090 GPU 0, 총괄 인계 · 사용자 확인 12-07 22:17) — 생성 없음
#  프레임 0 토큰이 없음 → 6뷰 예측 토큰 중 뷰 0(프레임 38, +71.25°) · 뷰 3(프레임 96, +180°) · 뷰 4(프레임 115, +215.6°)로 각각 yawsel(기준 12방위 렌더 0 · 30 · … · 330, 고도 30)
#  뷰 4 − 뷰 0 방위 차가 +144°(→ 150 · 120 칸) 쪽에 모이면 yawsel 방위와 az_deg가 같은 방향, −144°(→ 210 · 240 칸)면 반대
# 사용: nohup bash .../run_g12_yawchk.sh > /home/oem/jhj/MinD-3D++/logs/g12_yawchk.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
T=$W/prism_g12; IN=$T/in; GL=$IN/gen; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
echo "=== G-12 방향 확인 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
echo "SHA|glb|$(cd $GL && sha256sum -c --quiet $IN/glb.sha256 2>&1 | wc -l)줄 불일치 / $(wc -l < $IN/glb.sha256)줄"
echo "SHA|tok|$(cd $IN && sha256sum -c --quiet $IN/tok.sha256 2>&1 | wc -l)줄 불일치 / $(wc -l < $IN/tok.sha256)줄"
Y=$T/yaw; mkdir -p $Y
$PY - <<EOF
import numpy as np, glob, os
for v in (3, 4):
    os.makedirs('$T/tok_v%d' % v, exist_ok=True)
    for f in glob.glob('$IN/tokens/*.npy'): np.save('$T/tok_v%d/' % v + os.path.basename(f), np.load(f)[v])
print('뷰 3 · 4 토큰', len(glob.glob('$T/tok_v4/*.npy')))
EOF
wait_gpu_free g12
if [ ! -d $Y/render ] || [ $(ls $Y/render | wc -l) -lt 104 ]; then ls $GL/*/*.glb > $Y/list.txt
  $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5; fi
freewait 6000
for v in v0 v3 v4; do
  TK=$IN/tokens_view0; [ $v = v0 ] || TK=$T/tok_$v
  mkdir -p $Y/$v; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $TK --out $Y/$v --nview 12 | grep -E "YAWSEL_DONE|Error|없음"
done
$PY - <<EOF
import json, collections
L = {v: json.load(open('$Y/%s/yawsel.json' % v)) for v in ('v0', 'v3', 'v4')}
for a, b, e in (('v4', 'v0', 144.4), ('v3', 'v0', 108.75)):
    c = collections.Counter(int((L[a][u]['phi'] - L[b][u]['phi']) % 360) for u in L['v0'])
    print(f'차 {a}−{b} (같은 방향이면 +{e:.0f} · 반대면 {360 - e:.0f}):', sorted(c.items(), key=lambda x: -x[1])[:6])
EOF
echo "=== G12_YAWCHK_DONE $(date +%H:%M:%S)"
