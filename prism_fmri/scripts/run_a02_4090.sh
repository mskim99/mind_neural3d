#!/bin/bash
# A02 (12-14 총괄 인계, 사용자 확인 16:05): 외형 단계 상한 — Base 1단계(피험자 1 토큰 + 피험자 1 LoRA) 그대로, 2단계(외형 SLat flow)만 TRELLIS-image-large 2단계에 자극 프레임 0을 조건으로 — 학습 없음
#  ① 조건 토큰: 자극 프레임 0(data/shape_targets/frames/<uid>/0.png) → TRELLIS 공식 전처리 그대로(RGB를 넘김 → preprocess_image가 rembg로 배경 제거 · 크롭 · 518²) → get_cond (trellis_tools dino --rembg 1) → $G/dino_f0/<uid>.npy
#  ② ⓪ 이어 붙이기 확인: test 목록 앞 5개(범주 5개), seed 42 — gen --pred <피험자 1 토큰> --ss_ft <피험자 1 LoRA> --slat_pred $G/dino_f0 (--slat_text 없음 → 외형은 image-large 2단계) --save_occ 1 --snap 0
#     1단계가 Base와 같은지: 저장한 occ.npy를 Base 1단계(같은 seed · 같은 LoRA, ss_only)와 칸 단위로 비교. 그 뒤 $G/GO 파일을 기다림(눈 확인 뒤 세션이 만듦, 최대 6시간)
#  ③ 본 생성: seed 42 · 43 · 44 × test 104 (②와 같은 명령, --gen_names 없음) → $G/s<seed>/glb, GEN.done
#  WAITLOG: 이 파일에 WAITPAT가 나올 때까지 기다린 뒤 시작(GPU 3의 P-16 생성 끝)
# 사용: GPU=3 WAITLOG=$W/prism_p16/logs/gen_gpu3.log WAITPAT=P16_4090_GPU3_DONE nohup bash run_a02_4090.sh > $W/prism_a02/logs/chain.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
G=$W/prism_a02; TR=$MG/repo/third_party/TRELLIS; TOK=$W/prism_g28/feat/sub-0001/test/tokens; FT=$W/prism_g31/ft_off/ft_best.pt; FR=$W/data/shape_targets/frames
PY=$W/venv/bin/python; CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; mkdir -p $G/logs $G/frames_test
export GEN_LOCK=$G/gen_gpu$GPU.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
gpufree() { local t0=$(now); while [ -n "$(others_on_gpu)" ]; do [ $(( $(now) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤 $(ts)"; exit 1; }; sleep 60; done; }
t0=$(now); [ -n "$WAITLOG" ] && until grep -qa "$WAITPAT" $WAITLOG 2> /dev/null; do [ $(( $(now) - t0 )) -gt 36000 ] && { echo "기다림 10시간 — 멈춤"; exit 1; }; sleep 60; done
echo "=== A02 GPU $GPU 시작 $(ts) (서버 시각, 실제 KST −45분) | 코드 $(cd $PR && git log -1 --format=%h) | LoRA md5 $(md5sum $FT | cut -c1-8)"
# ① 자극 프레임 0 조건 토큰 (test 104만)
ls $TOK | sed 's/\.npy$//' > $G/test_uids.txt; while read u; do ln -sfn $FR/$u $G/frames_test/$u; done < $G/test_uids.txt
if [ $(ls $G/dino_f0/*.npy 2>/dev/null | wc -l) != 104 ]; then gpufree
  mgpy $PR/trellis_tools.py dino --trellis_repo $TR --frames $G/frames_test --view 0 --rembg 1 --out $G/dino_f0 2>&1 | grep -aE "cond shape|Error|Traceback" | head -3; fi
n=$(ls $G/dino_f0/*.npy | wc -l); echo "DINO|자극 프레임 0 조건 $n / 104 (전처리 그림 $G/dino_f0/_check_preprocessed.png)|$(ts)"; [ $n = 104 ] || { echo "조건 수 안 맞음 — 멈춤"; exit 1; }
gen() {   # gen <seed> <out> [이름 목록]
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT --slat_pred $G/dino_f0 --seed $1 --save_occ 1 ${3:+--gen_names $3 --snap 0} --out $2 2>&1 \
    | grep -aE "형상 flow 미세조정|외형|slat|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200; }
# ② ⓪ 이어 붙이기 확인
awk -F/ 'NF{print $2}' ~/neuro3d_work/jhj/fair_eval/fair_eval/core_test_list.txt | head -5 > $G/chk_names.txt
if [ ! -f $G/chk/CHK.done ]; then gpufree; echo "CHK시작|5개 seed 42|$(ts)"; gen 42 $G/chk $G/chk_names.txt
  $CPU $PY - $G/chk $W/prism_g31/ev/off_best/ss $G/chk_names.txt <<'P'
import sys, os, numpy as np
o, b, L = sys.argv[1], sys.argv[2], [l.strip() for l in open(sys.argv[3]) if l.strip()]
ld = lambda f: np.unpackbits(np.load(f))[:64 ** 3].astype(bool)
for u in L:
    g = f'{o}/{u}/{u}.glb'; f = f'{o}/{u}/occ.npy'
    if not (os.path.exists(g) and os.path.exists(f)): print(f'CHK|{u}|GLB {os.path.exists(g)} · occ {os.path.exists(f)}'); continue
    x, y = ld(f), ld(f'{b}/{u}/occ.npy'); print(f'CHK|{u}|GLB {os.path.getsize(g) // 1024} KB · 1단계 칸 {x.sum()} vs Base {y.sum()} · 다른 칸 {(x ^ y).sum()}')
P
  touch $G/chk/CHK.done; fi
echo "CHK끝 — 눈 확인 뒤 $G/GO 를 기다림|$(ts)"
until [ -f $G/GO ]; do [ $(( $(now) - t0 )) -gt 57600 ] && { echo "GO 기다림 끝 — 멈춤"; exit 1; }; sleep 60; done
# ③ 본 생성
for s in 42 43 44; do
  S=$G/s$s; [ -f $S/GEN.done ] && continue; gpufree; echo "GEN시작|s$s|$(ts)"
  for try in 1 2 3; do gen $s $S/glb; [ $(ls $S/glb/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; echo "RETRY|s$s|$try|$(ts)"; sleep 60; done
  n=$(ls $S/glb/*/*.glb 2>/dev/null | wc -l); echo "GEN|s$s|$n / 104|$(ts)"; [ $n = 104 ] || { echo "생성 수 안 맞음 s$s — 멈춤"; exit 1; }
  touch $S/GEN.done
done
echo "=== A02_GEN_DONE $(ts)"
