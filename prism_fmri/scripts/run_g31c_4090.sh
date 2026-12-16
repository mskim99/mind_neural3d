#!/bin/bash
# G-31c (12-14 총괄 인계, 사용자 확인 09:44 "기준 모델에 LoRA 넣고 시드 확인도 ㄱㄱ"): 피험자 1 test 104를 시드만 바꿔 얼린 원본 · LoRA 끝까지 생성 + 1단계 점유 — 새 학습 없음
#  설정 = G-31b(run_g31b_4090.sh)와 같고 --seed만 다름: 토큰 prism_g28/feat/sub-0001/test/tokens(prism_p10 피험자 1), 문장 · 조향 prism_a4/in/s1, TRELLIS-text-base,
#         LoRA = prism_g31/ft_off/ft_best.pt (4,000 step). 얼린 원본도 4090에서 같은 명령으로(--ss_ft만 뺌)
#  한 GPU가 시드 하나: 얼린 끝까지 → LoRA 끝까지 → 1단계만(ss_only) 얼린 · LoRA → 덩어리 수(packbits 풀고 26-연결)
#  → $G/s<SEED>/{glb_frz,glb_lora,ss_frz,ss_lora}, 끝까지 생성 104개가 되면 GEN_<frz|lora>.done (로컬 평가가 이것을 봄)
# 사용: GPU=0 SEED=43 nohup bash run_g31c_4090.sh > $W/prism_g31c/logs/gen_43.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
G=$W/prism_g31c; S=$G/s$SEED; TOK=$W/prism_g28/feat/sub-0001/test/tokens; TR=$MG/repo/third_party/TRELLIS; I=$W/prism_a4/in/s1; FT=$W/prism_g31/ft_off/ft_best.pt
PY=$W/venv/bin/python; CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; mkdir -p $S $G/logs
export GEN_LOCK=$G/gen_gpu$GPU.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
gpufree() { local t0=$(now); while [ -n "$(others_on_gpu)" ]; do [ $(( $(now) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤 $(ts)"; exit 1; }; sleep 60; done; }
gen() {   # gen <frz|lora> [--ss_ft 파일]
  local t=$1; shift; gpufree; echo "GEN시작|s$SEED|$t|$(ts)"
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model microsoft/TRELLIS-text-base "$@" \
    --seed $SEED --out $S/glb_$t 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
  local n=$(ls $S/glb_$t/*/*.glb 2>/dev/null | wc -l); echo "GEN|s$SEED|$t|$n / 104|$(ts)"; [ $n = 104 ] && touch $S/GEN_$t.done; }
ssonly() {   # ssonly <frz|lora> [--ss_ft 파일]
  local t=$1; shift; gpufree
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK "$@" --ss_only 1 --seed $SEED --out $S/ss_$t 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200; }
echo "=== G-31c 생성 시드 $SEED GPU $GPU 시작 $(ts) (서버 시각, 실제 KST −45분) | 코드 $(cd $PR && git log -1 --format=%h) | LoRA md5 $(md5sum $FT | cut -c1-8)"
gen frz
gen lora --ss_ft $FT
ssonly frz
ssonly lora --ss_ft $FT
$CPU $PY - $S <<'P'
import sys, glob, numpy as np
from scipy import ndimage
S = sys.argv[1]; r = {}
for t in ('frz', 'lora'):
    fs = sorted(glob.glob(f'{S}/ss_{t}/*/occ.npy'))
    c = [int(ndimage.label(np.unpackbits(np.load(f))[:64 ** 3].reshape(64, 64, 64).astype(bool), np.ones((3, 3, 3)))[1]) for f in fs]
    r[t] = f'{len(fs)}개 덩어리 {np.mean(c):.3f}' if c else '0개'
print(f"SS|{S.rsplit('/', 1)[1]}|얼린 {r['frz']} · LoRA {r['lora']}")
P
echo "=== G31C_GEN_${SEED}_DONE $(ts)"
