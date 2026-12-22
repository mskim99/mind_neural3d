#!/bin/bash
# A43 본 렌더 + 인코딩 (5090 GPU 0): 제 몫(list_5090) 메시 정리 → 150뷰 렌더 3개 동시(로컬 렌더가 오는 loc/에 같이) + 인코딩은 loc/을 지켜보며 끝까지
#  새 잠재 = prism_a43/lat_new (lat150은 안 건드림). 목록 enc_list.txt = 1,235 − 옛 잠재 재사용
D=/home/oem/jhj/MinD-3D++/prism_a43; S=$(cd "$(dirname "$0")" && pwd)/run_a43.sh; F=$D/fix; L=$D/logs; W0=/home/oem/jhj/MinD-3D++; mkdir -p $L $D/loc $D/lat_new
for f in mode.json list_5090.txt enc_list.txt; do [ -s $F/$f ] || { echo "없음 $F/$f"; exit 1; }; done
echo "=== A43 본 렌더 시작 $(date '+%m-%d %H:%M:%S') | 5090 몫 $(grep -c . $F/list_5090.txt) · 인코딩 $(grep -c . $F/enc_list.txt)"
bash $S mesh $F/list_5090.txt $F/mode.json $D/mesh || exit 1
bash $S encode $F/enc_list.txt $D/loc $D/lat_new 1 > $L/encode.log 2>&1 &
if [ -s $D/pre/pid ]; then   # 먼저 띄운 것(남길 면이 규칙으로 정해진 제 몫)이 목록 · mode와 맞나 보고, 끝난 뒤 나머지
  $W0/venv/bin/python -c "
import json,sys; D='$D'; r=lambda f:[l.strip() for l in open(f) if l.strip()]; M=json.load(open(D+'/fix/mode.json')); A=set(r(D+'/fix/list_5090.txt')); P=r(D+'/pre/list.txt'); m=lambda u:M[u]['mode'] if isinstance(M[u],dict) else M[u]
b=[u for u in P if u not in A or m(u)!='first']; print('먼저 띄운', len(P), '목록 · 면과 안 맞는 것', len(b), b[:5])"
  while [ -d /proc/$(cat $D/pre/pid) ]; do sleep 10; done; echo "먼저 띄운 것 끝 $(date '+%H:%M:%S')"
fi
bash $S render $F/list_5090.txt $D/mesh $D/loc 3 > $L/render.log 2>&1
echo "RENDER_END $(date '+%m-%d %H:%M:%S') 실패 $(grep -c '^FAIL' $L/render.log)"; wait; tail -1 $L/encode.log; echo "=== A43_MAIN_END $(date '+%m-%d %H:%M:%S') | 새 잠재 $(ls $D/lat_new | wc -l)"
