#!/bin/bash
# G-20cs 전체 피험자 (12-10, 사용자 확인 05:31): 피험자 N test 104 — 확신(P-10 Semantic cls_score 1등 − 2등 ≥ 0.028, 피험자 1 train 검증으로 정한 값) 물체는
#  G-20s(G-20k 최종 1단계 점유 그대로 + 외형 seed 42), 나머지는 기존 β 0.6(seed 42, 가이던스 없음) — 물체마다 하나만 생성 → 자기 토큰 yawsel → 8지표 + CLIP + 밝기
#  입력 $W/prism_g20k/in/sub-000N/{tokens, components.npz, test_occ_final, prompt_text.json, runs*.json}
# 사용: nohup bash .../run_g20cs_sub.sh 3 6 8 > /home/oem/jhj/MinD-3D++/logs/g20cs_sub.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
echo "=== G-20cs 피험자 $* 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for n in "$@"; do
  I=$W/prism_g20k/in/sub-000$n; T=$W/prism_g20cs/sub-000$n; S=$T/set; mkdir -p $S
  until [ $(ls $I/test_occ_final/*.npy 2>/dev/null | wc -l) -ge 104 ] && [ -f $I/prompt_text.json ] && ls $I/runs*.json > /dev/null 2>&1; do sleep 60; done
  RUNS=$(ls $I/runs*.json | head -1)
  $PY - $I/components.npz $T 0.028 <<'P'
import sys, numpy as np
c = np.load(sys.argv[1], allow_pickle=True); sc = c['cls_score'].astype(np.float64); s2 = np.sort(sc, 1); m = s2[:, -1] - s2[:, -2]; t = float(sys.argv[3])
nm = [str(x).split('/')[-1] for x in c['name']]; on = [u for u, v in zip(nm, m) if v >= t]; off = [u for u, v in zip(nm, m) if v < t]
open(f'{sys.argv[2]}/on.txt', 'w').write('\n'.join(on) + '\n'); open(f'{sys.argv[2]}/off.txt', 'w').write('\n'.join(off) + '\n')
acc = (c['cls_pred'] == c['cls']); ia = {u: a for u, a in zip(nm, acc)}
print('SPLIT', len(on), len(off), '| Semantic 정확도 확신', round(float(np.mean([ia[u] for u in on])), 3) if on else None, '· 나머지', round(float(np.mean([ia[u] for u in off])), 3) if off else None, flush=True)
P
  freewait 20000
  G=(--trellis_repo $MG/repo/third_party/TRELLIS --pred $I/tokens --slat_text $I/prompt_text.json --steer_runs $RUNS --text_model microsoft/TRELLIS-text-base --seed 42 --out $T/raw)
  mgpy $PR/trellis_tools.py gen "${G[@]}" --gen_names $T/on.txt --occ_in $I/test_occ_final --app_seed 42 > $T/gen_on.log 2>&1
  mgpy $PR/trellis_tools.py gen "${G[@]}" --gen_names $T/off.txt > $T/gen_off.log 2>&1
  TAG=$(ls $T/raw | head -1); ln -sfn $T/raw/$TAG $S/gen; ln -sfn $I/tokens $S/tokens
  (cd $S/gen && sha256sum */*.glb > $S/glb.sha256); echo "GEN|sub $n|$(ls $S/gen/*/*.glb | wc -l) / 104|$(date +%H:%M:%S)"
  evalset $T $S g20cs_s$n own
  $PY $W/logs/bright_sets.py g20k_s$n g20cs_s$n 2>&1 | tail -3
  echo "DONE_SUB $n | $V/out/g20cs_s$n/values.txt | $(date +%H:%M:%S)"
done
echo "=== G20CS_SUB_DONE $(date +%H:%M:%S)"
