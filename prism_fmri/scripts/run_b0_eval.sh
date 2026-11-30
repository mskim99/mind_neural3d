#!/bin/bash
# B-0 4단계 (11-30, 사용자 확인 13:17): 피험자 1번 test 104 — 형상 = 기존 Ours 1번(V-10과 같은 토큰 · 문장 · seed 42 · 방향 보정), 외형 = 텍스트판 + FiLM 주입
#  (가) b0_inj: 정답 z (PC1, PC2)  (나) b0_shuf: 물체끼리 섞은 z (같은 분포, 짝만 틀림; SKIP_SHUF=1이면 생략)
#  → 방향 보정 → 진단 렌더 → 반응 · 질감 특징 (V-10과 같은 칸)
source "$(dirname "$0")/common.sh" || exit 1
B=$W/prism_b0; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base; CK=${CK:-$B/train/best.pt}
TOK=$W/prism_full/eval_ausvp/infer/s01/sub-0001_keep/tokens; P0=$W/prism_full/eval_ausvp/text/s01/prompt.json; SEL=$W/prism_yaw/fullausvp_s01/yawsel.json
trel() { (cd $MG && source $MG/mg_guard.sh >/dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py "$@"); }
$PY - $TGT/app_target.npz $DR/annotations/core_test_list.txt $B <<'PY'
import sys, json, numpy as np
A = np.load(sys.argv[1]); TG = {str(k).split('/')[-1]: (v, o) for k, v, o in zip(A['keys'], A['app'], A['ok'])}
U = [l.strip().split('/')[-1] for l in open(sys.argv[2]) if l.strip()]; assert all(TG[u][1] for u in U)
Z = np.array([TG[u][0] for u in U], dtype=float); P = np.random.default_rng(0).permutation(len(U))
json.dump({u: [float(x) for x in z] for u, z in zip(U, Z)}, open(f'{sys.argv[3]}/z_gt.json', 'w'), indent=0)
json.dump({u: [float(x) for x in Z[j]] for u, j in zip(U, P)}, open(f'{sys.argv[3]}/z_shuf.json', 'w'), indent=0)
print('z', len(U), '| 섞은 z 제자리', int((P == np.arange(len(U))).sum()), '| PC1 평균 · σ', Z[:, 0].mean().round(3), Z[:, 0].std().round(3))
PY
SETS="b0_inj=$B/z_gt.json"; [ "${SKIP_SHUF:-0}" = 1 ] || SETS="$SETS b0_shuf=$B/z_shuf.json"
for kv in $SETS; do n=${kv%%=*}; j=${kv#*=}; mkdir -p $B/$n
  if [ $n = b0_shuf ] && [ $(date +%H%M) -ge ${SHUF_DEADLINE:-2030} ]; then echo "B0SKIP|b0_shuf|$(date +%H:%M) — 끝 추정이 21:30을 넘어 (나) 섞은 z 대조를 뺌 (총괄 14:00)"; SETS=${SETS% b0_shuf=*}; continue; fi
  wait_gpu_free b0_$n
  echo "=== $n 생성 시작 $(date +%H:%M:%S)"
  trel gen --pred $TOK --slat_text $P0 --text_model $TM --film $CK --film_z $j --out $B/$n/glb | grep -E "GEN_DONE|Error|주입|없음"
  $PY $PR/yaw_apply.py --glb $B/$n/glb --sel $SEL --out $B/$n/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
  (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $B/$n/yawg --out $B/diag/$n) 2>&1 | grep -E "DONE|Error"
  echo "B0SET|$n|GLB $(ls $B/$n/glb | wc -l)|$(date +%H:%M:%S)"
done
S=$(echo $SETS | tr ' ' '\n' | cut -d= -f1 | paste -sd,)
$PY -I $PR/v8_react_feat.py --diag $B/diag --sets $S --out $B/react | grep REACT
$PY -I $PR/v10_render_tex.py --diag $B/diag --sets $S --out $B/react | grep TEX
echo "=== B0_EVAL_DONE $(date +%H:%M:%S)"
