#!/bin/bash
# A19 작업자 b판 (12-19 17:43 배분 변경, 사용자 확인: 2 · 3 · 5 생성은 4090 — 5090은 그 GLB(후처리 전)를 받아 밝기 후처리 · 평가만, x_<세트> 작업)
#  GLB 받는 곳: $A/ext/<세트>/<이름>/<이름>.glb + READY 파일. 관문 = full_s7 + x_full_s2 · 3 · 5 끝나면
# 이하 원판 설명 — A19 작업자 (총괄 인계 12-19, 사용자 확인 17:01 ~ 17:08): 세트 하나 = 생성(test 104, 시드 42) → 밝기 후처리 + 8지표 + CLIP (run_a15.sh base, 설정 원장 0절)
#  세트: full(전체) = Base 토큰 · Base 점유 + 모듈 + 피질 a / noA = 같은 점유 + 모듈 + train 평균 a(0) / noS = Semantic 끈 토큰(--off S) → LoRA 1단계 다시 + 문장 "an object" + 모듈 + 피질 a
#        noP = FiLM 끈 토큰(--film_off 1) → LoRA 1단계 다시 + 예측 범주 문장 + 모듈 + 피질 a. 1 · 6 · 8 full = A14 S3 세트(A14S3_a14_s<k>) 그대로
#  두 GPU가 같은 작업 줄($A/q)에서 mkdir 잠금으로 하나씩 꺼냄. 2 · 3 · 5 · 7 끄기는 관문(7명 전체 − Base 10-way 평균 ≥ −0.015, a19_gate.py) 통과 뒤에만
#  방향 보정 = 피험자별 Base yawsel 그대로(같은 모델 → 같은 yawsel 파일)
# 사용: GPU=0 nohup bash run_a19.sh > $W/prism_a19/logs/worker0.log 2>&1 < /dev/null &   (GPU 1은 사용자가 GPU=1로)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
G=${GPU:-0}; export CUDA_VISIBLE_DEVICES=$G
source $SD/a19/a19_cfg.sh
Q=$A/q; mkdir -p $Q $A/gen $A/pp $A/logs $A/ext
[ -f $A/PREP_DONE ] || { echo "준비(a19_prep.sh) 안 끝남 — 멈춤"; exit 1; }
[ -z "$(others_on_gpu)" ] || { echo "GPU $G에 다른 사람 작업 — 멈춤"; exit 1; }
OFF2357=""; for k in 2 3 5 7; do OFF2357="$OFF2357 noA_s$k noS_s$k noP_s$k"; done
OFF168=""; for c in noA noS noP; do for k in 1 6 8; do OFF168="$OFF168 ${c}_s$k"; done; done
X="x_full_s2 x_full_s3 x_full_s5"; XO=""; for c in noA noS noP; do for k in 2 3 5; do XO="$XO x_${c}_s$k"; done; done
OFF7="noA_s7 noS_s7 noP_s7"
if [ $G = 0 ]; then ORDER="full_s7 $X $OFF7 $XO $OFF168"; else ORDER="$OFF168 $OFF7 $X $XO"; fi
[ "${XONLY:-0}" = 1 ] && ORDER="$X $XO"   # 12-19 18:55: 기존 작업자(run_a19.sh)가 7 · 1 · 6 · 8 생성을 그대로 하므로 이 작업자는 받은 GLB 평가(x_)와 관문만
echo "=== A19 작업자 GPU $G 시작 $(ts) | 코드 $(cat $A/code/COMMIT) | FiLM $(md5sum < $FILM | cut -c1-8) · s_A $SA | 순서 $ORDER"
gated() { case $1 in no?_s[2357]|x_no?_s[235]) return 0;; *) return 1;; esac; }
ready() { case $1 in x_*) [ -f $A/ext/${1#x_}/READY ] && [ "$(ls $A/ext/${1#x_}/*/*.glb 2>/dev/null | wc -l)" = 104 ];; *) return 0;; esac; }
gen() {   # gen <세트>
  local j=$1 c=${1%_s*} k=${1##*_s} O=$A/gen/$1; local ar
  case $c in
    full) ar="--pred ${TOK[$k]} --slat_text $W/prism_s3/s$k/prompt_text.json --occ_in $A/occ/s$k --a14_a $A/read/a_cx${k}_true.json";;
    noA)  ar="--pred ${TOK[$k]} --slat_text $W/prism_s3/s$k/prompt_text.json --occ_in $A/occ/s$k --a14_a $A/read/a_cx${k}_mean.json";;
    noS)  ar="--pred $A/infer/sub-000${k}_keep_offS/tokens --slat_text $A/txt/obj_s$k.json --ss_ft ${FT[$k]} --save_occ 1 --a14_a $A/read/a_cx${k}_true.json";;
    noP)  ar="--pred $A/infer/sub-000${k}_keep_filmoff/tokens --slat_text $W/prism_s3/s$k/prompt_text.json --ss_ft ${FT[$k]} --save_occ 1 --a14_a $A/read/a_cx${k}_true.json";;
  esac
  for try in 1 2 3; do [ "$(ls $O/*/*.glb 2>/dev/null | wc -l)" = 104 ] && break; wait_gpu_free a19_$j
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --text_model $TM --seed 42 --snap $SNAP --snap_only 0 --app_seed 42 --a14_film $FILM --a14_sA $SA $ar --out $O > $A/logs/gen_$j.log 2>&1
  done
  echo "GEN|$j|$(ls $O/*/*.glb 2>/dev/null | wc -l) / 104|$(grep -a -m1 -E 'Error|Traceback' $A/logs/gen_$j.log)|GPU $G|$(ts)"; }
while true; do
  P=""; WAIT=0
  for j in $ORDER; do [ -e $Q/$j.claim ] && continue
    if gated $j && [ ! -f $A/gate_ok ]; then [ -f $A/gate_hold ] || WAIT=1; continue; fi
    ready $j || { WAIT=1; continue; }
    mkdir $Q/$j.claim 2>/dev/null && { P=$j; break; }
  done
  if [ -z "$P" ]; then [ $WAIT = 1 ] && { sleep 300; continue; }; break; fi
  echo "$G $(ts)" > $Q/$P.claim/info; echo "JOB|$P|시작|GPU $G|$(ts)"
  if [[ $P == x_* ]]; then GD=$A/ext/${P#x_}; NMP=$P; else gen $P; GD=$A/gen/$P; NMP=$P; fi
  if [ "$(ls $GD/*/*.glb 2>/dev/null | wc -l)" = 104 ]; then
    k=${P##*_s}; AD=$A/pp/$P NM=A19_$NMP GPU=$G bash $SD/a15/run_a15.sh base $k $GD ${YS[$k]} 2>&1 | grep -aE "^(===|IT|EVAL)"
    [ -f /home/oem/jhj/fair_eval/fair_eval/out/A19_$NMP/values.txt ] && touch $Q/$P.done && echo "JOB|$P|끝|GPU $G|$(ts)"
  else echo "JOB|$P|생성 실패 — 건너뜀|GPU $G|$(ts)"; fi
  # 관문: 2 · 3 · 5 · 7 전체가 다 끝나면 한 번
  if [[ $P == *full_* ]] && [ $(ls -d $Q/full_s7.done $Q/x_full_s[235].done 2>/dev/null | wc -l) = 4 ] && mkdir $Q/gate.lock 2>/dev/null; then
    if $PY $A/code/prism_fmri/a19_gate.py --out $A/gate.json; then touch $A/gate_ok; echo "GATE|통과 — 7 끄기 시작 · 4090에 2 · 3 · 5 끄기 알림 필요|$(ts)"; else touch $A/gate_hold; echo "GATE|10-way 평균 −0.015 넘게 떨어짐 — 2 · 3 · 5 · 7 끄기 안 띄움 (총괄 결정 대기)|$(ts)"; fi
  fi
done
echo "=== A19_WORKER_END GPU $G $(ts) | 끝난 세트 $(ls -d $Q/*.done 2>/dev/null | wc -l) / 25"
