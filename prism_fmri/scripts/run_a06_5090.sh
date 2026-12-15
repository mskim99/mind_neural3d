#!/bin/bash
# A06 (12-15 총괄 인계, 사용자 확인 22:09): Base 밝기 쌍 복구 — 피험자 1
#  조향 = Base(prism_s3/s1/steer.json, 세밀함 쌍 하나)에 밝기 쌍 ①("a dark-colored {c}" → "a light-colored {c}", β 1, 모든 물체 같은 세기)을 두 번째 갈래로 더함
#   A-18과 같은 식: v = v₀ + α_i · d_s′ + β · d_b, d_s′ = 세밀함 방향에서 밝기 방향을 뺀 것(ortho_to 1), α_i = Base 그대로
#  생성 = Base와 똑같이(1단계 피험자 1 LoRA prism_p16/in/s1, 텍스트판 TRELLIS-text-base, 예측 범주 문장 prism_s3/s1, 가이던스 없음), 바뀌는 것은 조향 json 하나. SEEDS 차례로
# 사용: SEEDS="42 43 44" nohup bash run_a06_5090.sh > $W/prism_a06/logs/gen.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
B=$W/prism_a06; I=$W/prism_s3/s1; TOK=$W/prism_p16/in/s1/tokens; FT1=$W/prism_p16/in/s1/ft_best.pt; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"; mkdir -p $B/logs $B/gen $B/in
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
echo "=== A06 시작 $(ts) | seed $SEEDS | 코드 $(cd $PR && git log -1 --format=%h)"
$W/venv/bin/python - $I/steer.json $I/prompt_text.json $B/in/steer_b1.json <<'P'
import sys, json, re
S = json.load(open(sys.argv[1], encoding='utf-8')); P_ = json.load(open(sys.argv[2], encoding='utf-8')); O = {}
for u, st in S.items():
    c = re.sub(r'^(a|an)\s+', '', P_[u].strip())   # 예측 범주 이름 ("an airplane" → "airplane")
    f = dict(st); f['ortho_to'] = 1
    O[u] = {'branches': [f, {'plus': f'a light-colored {c}', 'minus': f'a dark-colored {c}', 'alpha': 1.0}]}
json.dump(O, open(sys.argv[3], 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
u = sorted(O)[0]; print('A06_STEER', len(O), '물체 | 예:', json.dumps(O[u], ensure_ascii=False)[:300])
P
for s in $SEEDS; do O=$B/gen/b1_s$s; [ -f $O/GEN.done ] && { echo "SKIP|b1_s$s"; continue; }
  for try in 1 2 3 4 5; do wait_gpu_free a06gen
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT1 --slat_text $I/prompt_text.json --slat_steer $B/in/steer_b1.json --text_model $TM --seed $s --save_occ 1 --out $O 2>&1 | grep -aE "미세조정|조향|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200 | head -5
    [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; echo "RETRY|b1_s$s|$try|$(ts)"; sleep 60; done
  n=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|b1_s$s|$n / 104|$(ts)"; [ $n = 104 ] && touch $O/GEN.done
done
echo "=== A06_GEN_DONE $(ts)"
