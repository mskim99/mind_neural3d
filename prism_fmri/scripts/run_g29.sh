#!/bin/bash
# G-29 (12-12 총괄 인계, 사용자 확인 04:17 — 12:00까지 자동): 피험자 1 형상 단계 LoRA 학습 설정 탐색 (5090 GPU 0)
#  기준 = G-28 ㉯ 잡음 0 (조건 토큰 · 겉면 정답 zsurf · LoRA Q·V r = α = 64 · lr 1e-4 · 4 × 누적 2 · 4,000 step · EMA 0.999 · 조건 버림 0.1 · seed 1)
#  학습 코드 = 4090 커밋 8cd3ab0의 v4_train.py 그대로(v4_train_g28.py) — 5090 v4_train.py(G-27)와 갈라져 있어 합치지 않고 따로 둠
#  데이터 = 4090 prism_g28/{feat/sub-0001/{train,test}/tokens, zsurf, tgt_surf, lists, ft_b} → $G/g28 (로컬 경유, sha256 확인)
#  세트마다: train → ss(test 104 1단계, seed 42, 가이던스 없음) → full(full32: G-7 16 + 범주마다 2개, 외형 = P-10 문장 + s3_b06 β 0.6 조향) → tar
#  IoU · 덩어리 · 렌더는 로컬 PC
# 사용: SETS="lr3e-4:LR=3e-4 lr3e-5:LR=3e-5" nohup bash run_g29.sh > $W/logs/g29.log 2>&1 < /dev/null & disown
#   세트 문법 = 이름:키=값,키=값 (키: LR STEPS R NOISE). 특수 세트 frz(얼린 원본) · g28b(4090 기준 ft_b/ft_best) = 평가만
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
G=$W/prism_g29; D=$G/g28; F=$D/feat/sub-0001; TR=$MG/repo/third_party/TRELLIS; PY=$W/venv/bin/python
PT=$G/in/prism_p10/in/prompt_text.json; RUNS=$G/in/prism_a18/in/runs_s3_b06_0.6.json; TM=microsoft/TRELLIS-text-base
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
# 메모리 대기: 최대 $2분, 넘으면 0이 아닌 값 (kill이 필요 없게 스스로 끝남)
freewait() { local n=0; until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; n=$((n+1)); [ $n -ge $(( ${2:-240} * 2 )) ] && return 1; done; return 0; }
b2wait() { local n=0; while [ -f $W/logs/g27B.log ] && ! grep -qE "G27_DONE|멈춤|Traceback" $W/logs/g27B.log && [ $n -lt 120 ]; do sleep 30; n=$((n+1)); done; }
echo "=== G-29 [$SETS] 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
[ $(ls $F/train/tokens | wc -l) -ge 1300 ] && [ $(ls $F/test/tokens | wc -l) -ge 104 ] && [ $(ls $D/zsurf | wc -l) -ge 1403 ] && [ -f $PT ] && [ -f $RUNS ] || { echo "데이터 모자람 — 멈춤"; exit 1; }
first=1
for spec in $SETS; do
  name=${spec%%:*}; kv=${spec#*:}; [ "$kv" = "$spec" ] && kv=
  LR=1e-4; STEPS=4000; R=64; NOISE=0; for x in ${kv//,/ }; do eval "$x"; done
  O=$G/ft_$name; E=$G/ev/$name; mkdir -p $E
  [ $first = 1 ] || b2wait; first=0
  wait_gpu_free g29_$name
  if [ $name = frz ]; then FT=()
  elif [ $name = g28b ]; then FT=(--ss_ft $D/ft_b/ft_best.pt)
  else
    if [ ! -f $O/ft_best.pt ] || ! grep -q TRAIN_DONE $O/train.log 2>/dev/null; then
      freewait 23000 240 || { echo "TRAIN|$name|메모리 4시간 기다려도 안 빔 — 건너뜀|$(date +%H:%M:%S)"; continue; }
      mkdir -p $O
      A=(train --cond tok --lora_r $R --lora_alpha $R --data $F/train --z $D/zsurf --train_list $D/lists/train_uids.txt --val_list $D/lists/val_uids.txt
         --bs 4 --accum 2 --lr $LR --lr_new $LR --tok_noise $NOISE --p_uncond 0.1 --seed 1 --ema 0.999 --trellis_repo $TR)
      echo "TRAIN|$name|시작 LR $LR STEPS $STEPS R $R NOISE $NOISE|$(date +%H:%M:%S)"
      mgpy $PR/v4_train_g28.py "${A[@]}" --steps $STEPS --val_every 500 --save_best 1 --save $STEPS --out $O > $O/train.log 2>&1
      grep -aE "\[lists\]|\[train\] cond|최저 검증|TRAIN_DONE|Error|Traceback" $O/train.log | tail -4 | cut -c1-250
      grep -q TRAIN_DONE $O/train.log || { echo "TRAIN|$name|실패 — 다음 세트로|$(date +%H:%M:%S)"; continue; }
    fi
    FT=(--ss_ft $O/ft_best.pt)
  fi
  freewait 16000 120 || { echo "EV|$name|메모리 안 빔 — 평가 건너뜀"; continue; }
  [ $(ls $E/ss/*/occ.npy 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $F/test/tokens "${FT[@]}" --ss_only 1 --seed 42 --out $E/ss 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
  echo "SS|$name|$(ls $E/ss/*/occ.npy 2>/dev/null | wc -l) / 104|$(date +%H:%M:%S)"
  [ $(ls $E/full/s3_b06/*/*.glb 2>/dev/null | wc -l) -ge $(wc -l < $D/lists/full32.txt) ] || mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $F/test/tokens "${FT[@]}" --gen_names $D/lists/full32.txt --slat_text $PT --steer_runs $RUNS --text_model $TM --seed 42 --save_occ 1 --out $E/full 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
  echo "FULL|$name|$(ls $E/full/s3_b06/*/*.glb 2>/dev/null | wc -l) / $(wc -l < $D/lists/full32.txt)|$(date +%H:%M:%S)"
  (cd $W && tar cf $G/ev_$name.tar prism_g29/ev/$name $(ls prism_g29/ft_$name/train_log.csv prism_g29/ft_$name/best.json prism_g29/ft_$name/train.log 2>/dev/null)) && echo "TAR|$G/ev_$name.tar|$(du -h $G/ev_$name.tar | cut -f1)"
  echo "SET_DONE|$name|$(date '+%m-%d %H:%M:%S')"
done
echo "=== G29_DONE $(date '+%m-%d %H:%M:%S')"
