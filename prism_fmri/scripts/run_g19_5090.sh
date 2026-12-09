#!/bin/bash
# G-19 상한 5090 몫 (12-09, 총괄 인계 · 사용자 확인 10:07 · 나누기 10:32): train 검증 104, 1단계만, seed 42, 앞 60 % 스텝
#  ① s 0 두 개(서버 차 점검 — 4090 기준과 점유 비교는 4090이) → ② own s 0.03 → ③ other s 0.03 (대조). GPU 0만
# 사용: nohup bash .../run_g19_5090.sh > /home/oem/jhj/MinD-3D++/logs/g19_5090.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
I=$W/prism_g19/in; O=$W/prism_g19
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
TR=$MG/repo/third_party/TRELLIS
echo "=== G-19 5090 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
wait_gpu_free g19
head -2 $I/train104_uid.txt > $O/check2.txt
gen() {  # $1 guide json · $2 s · $3 out · $4 names
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $I/tokens --gen_names $4 --ss_only 1 --seed 42 --ss_g3d $1 --ss_g3d_g $I/g.pt --ss_g3d_s $2 --ss_g3d_frac 0.6 --out $3 > $3.log 2>&1
  echo "$(basename $3)|$(ls -d $3/*/ 2>/dev/null | wc -l) / $(wc -l < $4)|$(date +%H:%M:%S)"
}
gen $I/guide_own.json 0 $O/check_s0 $O/check2.txt
gen $I/guide_own.json 0.03 $O/own_s0.03 $I/train104_uid.txt
gen $I/guide_other.json 0.03 $O/other_s0.03 $I/train104_uid.txt
echo "=== G19_5090_DONE $(date +%H:%M:%S)"
