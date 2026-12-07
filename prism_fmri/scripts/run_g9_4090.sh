#!/bin/bash
# G-9 (12-07 총괄 인계, 사용자 확인 13:51 "fine tuning 대신 frozen하고 조건 쪽에서"): 형상 단계 전부 고정 + 조건 토큰 보정 모듈(Transformer 2층 · 1024 · head 8, 끝 0 시작)만 GT 구조로 학습
#  학습 설정은 ft_A(G-2)와 같음: S-3 7명 train 토큰, 실제 묶음 8, 4,000 step, 토큰 잡음 0.36, 조건 버림 0.1(0 토큰은 모듈 안 지남), 학습 물체 10 % 검증, seed 1. 모듈 lr = --lr_new 1e-4(새 모듈 규칙)
#  a : ① 7명 train 토큰(4090 추론) ② 50 step 짧은 확인(묶음 8 = bs × accum 중 메모리에 맞는 것, 검증 손실 · 형상 단계 가중치 합) ③ 4,000 step
#      ④ 1번 test 토큰 → 모듈 → ⑤ 16개(g3_test16) × [얼린 · 지금 미세조정 ft_A · G-9]: 1단계 점유(ss, CPU noise · bs 1 · seed 42) + GLB (G-6과 같은 인자) — 렌더 없음
#  b : 1번 test 104개 G-9 생성 (T-1과 같은 설정: 쌍 1 조향 json · seed 42, 얼린 생성기 + 모듈 거친 토큰) — 16개 기준을 넘을 때만
# 사용: nohup bash ~/neuro3d_work/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_g9_4090.sh a > ~/neuro3d_work/jhj/MinD-3D++/logs/g9a.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 bash ~/neuro3d_work/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_g9.sh
SD=$(cd "$(dirname "$0")" && pwd); GPU=0 source $SD/common.sh || exit 1
G=$W/prism_g9; IN=$W/prism_t1/in; TK=$IN/tokens; PT=$IN/prompt_text.json; ST=$IN/steer.json; L=$PR/g3; Z=$W/prism_v4/zgt; DR=$W/data/fMRI-Shape
CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final_4090.pt; FT=$W/prism_a4/in/prism_g2/ft_A/ft_4000.pt
TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; STEPS=${STEPS:-4000}; SUBS7="1 2 3 5 6 7 8"; MOD="--tokmod 2 --tokmod_heads 8"
VX="--tgt $W/data/shape_targets --ann $DR/annotations/core_train_list.txt --trellis_repo $TR"
mkdir -p $G/logs
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
gpu_ok() { [ -z "$(CUDA_VISIBLE_DEVICES=$1 others_on_gpu)" ] && [ "$(nvidia-smi -i $1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 22000 ]; }
pick() { while :; do for x in 0 3; do gpu_ok $x && { echo $x; return; }; done; echo "GPU 0 3 모두 다른 사람 작업 또는 사용 중 — 띄우지 않고 기다림 ($1, $(date '+%m-%d %H:%M'))" >&2; sleep 300; done; }
for f in $CK $FT $PT $ST $L/g3_test16.txt; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
[ $(ls $Z/*.npy | wc -l) -ge 1403 ] && [ $(ls $TK | wc -l) -eq 104 ] || { echo "zgt · 토큰 모자람 — 멈춤"; exit 1; }
[ "$(sha256sum < $FT | cut -d' ' -f1)" = ae70465ae3368d31b34f3fe8801270b5897f0a649c447b885b31e16578b41a78 ] || { echo "ft_A sha 다름 — 멈춤"; exit 1; }
echo "=== G-9 $1 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
MAIN=$$; ( while [ -d /proc/$MAIN ]; do nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits 2>/dev/null | while IFS=', ' read -r u p m; do
    grep -q "$JHJ_ROOT" /proc/$p/cmdline 2>/dev/null && grep -qE "prism_g9|infer_train" /proc/$p/cmdline && echo "$(date +%H:%M:%S) $p $m"; done >> $G/logs/gpumem.log; sleep 15; done ) &
if [ "$1" = a ]; then
  g=$(pick g9_infer); export CUDA_VISIBLE_DEVICES=$g; echo "GPU|$g|$(date +%H:%M:%S)"
  for k in $SUBS7; do d=$G/infer_train/sub-000${k}_keep   # ① (G-2 · G-7 ①과 같은 명령, 4090 체크포인트 사본)
    [ $(ls $d/tokens 2>/dev/null | wc -l) -ge 1300 ] || (cd $W/MinD-3D && $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-000$k --split train --perceptive keep --out $G/infer_train) > $G/logs/infer_s$k.log 2>&1
    echo "INFER|s0$k train|토큰 $(ls $d/tokens 2>/dev/null | wc -l) | $(grep -aoE '범주 정확도 [0-9.]+' $G/logs/infer_s$k.log 2>/dev/null | tail -1) | $(date +%H:%M:%S)"
    [ $(ls $d/tokens 2>/dev/null | wc -l) -ge 1300 ] || { echo "학습 토큰 모자람 s0$k — 멈춤"; exit 1; }
  done
  DATA=$(for k in $SUBS7; do printf "%s," $G/infer_train/sub-000${k}_keep; done)
  if [ ! -f $G/BSA ]; then   # ② 짧은 확인: 묶음 8을 메모리에 맞게 (bs accum grad_ckpt)
    for c in "8 1 0" "4 2 0" "2 4 0" "2 4 1" "1 8 1"; do set -- $c
      mgpy $PR/v4_train.py train --cond tok $MOD $VX --data $DATA --z $Z --out $G/smoke_$1x$2c$3 --steps 50 --bs $1 --accum $2 --grad_ckpt $3 --hold 0.1 --val_every 50 --save 50 > $G/logs/smoke_$1x$2c$3.log 2>&1
      grep -aE "\[train|\[val|\[G-9\]|TRAIN_DONE|Error|out of memory" $G/logs/smoke_$1x$2c$3.log | tail -5 | cut -c1-220
      grep -aq TRAIN_DONE $G/logs/smoke_$1x$2c$3.log && { echo "$1 $2 $3" > $G/BSA; break; }
    done
    [ -f $G/BSA ] || { echo "짧은 확인 실패 — 멈춤"; exit 1; }
    grep -aq "같음)" $G/logs/smoke_$(sed 's/ /x/;s/ /c/' $G/BSA).log || { echo "형상 단계 가중치가 바뀜 — 멈춤"; exit 1; }
  fi
  set -- $(cat $G/BSA); echo "SMOKE_OK|bs $1 × accum $2 · grad_ckpt $3|$(date +%H:%M:%S)"
  [ -f $G/ft/ft_$STEPS.pt ] || mgpy $PR/v4_train.py train --cond tok $MOD $VX --data $DATA --z $Z --out $G/ft --steps $STEPS --bs $1 --accum $2 --grad_ckpt $3 --hold 0.1 --save $((STEPS / 2)),$STEPS > $G/logs/train.log 2>&1   # ③
  grep -aE "\[G-9\]|TRAIN_DONE|Error|Traceback" $G/logs/train.log | tail -3
  [ -f $G/ft/ft_$STEPS.pt ] || { echo "학습 실패 — 멈춤"; exit 1; }
  mgpy $PR/v4_train.py tokapply $MOD $VX --ckpt $G/ft/ft_$STEPS.pt --data $IN --out $G/tok_s1 2>&1 | grep -aE "TOKAPPLY_DONE|Error"   # ④
  for c in frz ft g9; do O=$G/a/$c; X=""; P=$TK; [ $c = ft ] && X="--ss_ft $FT"; [ $c = g9 ] && P=$G/tok_s1/tokens   # ⑤
    [ $(ls $O/ss/occ 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py ss --trellis_repo $TR --pred $P --names $L/g3_test16.txt --ss_noise cpu --bs 1 --seed 42 $X --out $O/ss 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback"
    [ $(ls $O/glb/*/*.glb 2>/dev/null | wc -l) -ge 16 ] || mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P --gen_names $L/g3_test16.txt --slat_text $PT --slat_steer $ST --text_model $TM $X --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback"
    echo "COND|$c|점유 $(ls $O/ss/occ 2>/dev/null | wc -l)/16 · GLB $(ls $O/glb/*/*.glb 2>/dev/null | wc -l)/16|$(date +%H:%M:%S)"
  done
  echo "=== G9A_DONE $(date '+%m-%d %H:%M:%S') | 최대 GPU 메모리 $(awk '{if($3>m)m=$3}END{print m+0}' $G/logs/gpumem.log) MiB"
elif [ "$1" = b ]; then
  [ -f $G/ft/ft_$STEPS.pt ] || { echo "학습 안 됨 — 멈춤"; exit 1; }
  g=$(pick g9_b); export CUDA_VISIBLE_DEVICES=$g
  SETS="g9_s1_p1|$G/tok_s1/tokens|$PT|$IN/s1_p1.json|-" GPU=$g OUT=$G/b bash $SD/run_gen_only.sh
  N=$(find $G/b -name '*.glb' | wc -l); echo "SET|g9_s1_p1|$N/104|빈 파일 $(find $G/b -name '*.glb' -size -2k | wc -l)"
  (cd $G && { find b -type f | sort | xargs sha256sum; find tok_s1 ft -type f | sort | xargs sha256sum; }) > $G/manifest_g9b.sha256
  echo "=== G9B_DONE $(date '+%m-%d %H:%M:%S')"
fi
