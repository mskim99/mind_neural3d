#!/bin/bash
# G01 (12-14 총괄 인계, 사용자 확인 15:15): 7명 공통 LoRA — 7명(1 · 2 · 3 · 5 · 6 · 7 · 8) × 학습 물체 1,169를 섞어 LoRA 하나 학습 → 피험자 1 → 8 → 5 → 6 test 104 끝까지 생성
#  학습 = Base 피험자별 LoRA(run_g33_4090.sh ③)와 같은 인자, 바뀌는 것은 데이터(--data 7폴더) · 8,000 step · 4,000 · 8,000 저장 · 검증 7명 × 130 전부(피험자별 값 val_subj.csv)
#  조건 토큰(학습 1,300, P-10 얼림, g33_feat.py): 1 = prism_g28/feat/sub-0001/train, 7 = prism_g33/slot_A/train(체인 A 마지막 = s7), 8 = slot_B(= s8), 2 · 3 · 5 · 6 = 여기서 다시 만듦(prism_g01/feat/s<k>)
#  생성 = Base와 같고 --ss_ft만 공통 LoRA(검증 최저): 그 피험자 test 토큰 · 문장 · 조향, TRELLIS-text-base, seed 42, 가이던스 없음 + 1단계만 104(seed 42, 덩어리 수)
#   토큰: 1 = prism_g28/feat/sub-0001/test, 5 · 6 = prism_g33/s<k>/test, 8 = 5090 토큰(prism_g01/in/s8_5090, Base 8이 5090이라) / 문장 · 조향: 1 = prism_a4/in/s1, 그 외 prism_g33/in/s<k>
#  피험자마다 끝나면 $G/gen/s<k>/GEN.done (로컬 평가 · 5090 전달이 이것을 봄)
#  WAITFILES · WAITPID: 그 파일이 다 생기고 그 PID가 없어질 때까지 기다린 뒤 시작 (G-31c tex · CLIP, P-16 GPU 0 대기 작업)
# 사용: GPU=0 nohup bash run_g01_4090.sh > $W/prism_g01/logs/chain.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
G=$W/prism_g01; G31=$W/prism_g31; G28=$W/prism_g28; G33=$W/prism_g33; TR=$MG/repo/third_party/TRELLIS; DR=$W/data/fMRI-Shape; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; O=$G/ft; mkdir -p $G/logs $G/feat $G/gen $O
export GEN_LOCK=$G/gen_gpu$GPU.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
gpufree() { local t0=$(now); while [ -n "$(others_on_gpu)" ]; do [ $(( $(now) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤 $(ts)"; exit 1; }; sleep 60; done; }
t0=$(now); for f in $WAITFILES; do until [ -f $f ]; do [ $(( $(now) - t0 )) -gt 21600 ] && { echo "기다림 6시간 — 멈춤"; exit 1; }; sleep 60; done; done
[ -n "$WAITPID" ] && while kill -0 $WAITPID 2> /dev/null; do [ $(( $(now) - t0 )) -gt 21600 ] && { echo "PID $WAITPID 6시간 — 멈춤"; exit 1; }; sleep 60; done
echo "=== G01 GPU $GPU 시작 $(ts) (서버 시각, 실제 KST −45분) | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -BG $W | tail -1 | awk '{print $4}')"
# ① 조건 토큰 2 · 3 · 5 · 6 (학습 1,300)
for k in 2 3 5 6; do
  F=$G/feat/s$k; [ $(ls $F/train/tokens 2>/dev/null | wc -l) = 1300 ] && continue; gpufree
  (cd $W/MinD-3D && $CPU $PY $PR/g33_feat.py $W/prism_p10/run/model_final.pt $DR $W/MinD-3D sub-000$k $F/train $F/test 2>&1 | grep -aE "G33_FEAT_DONE|Error|Traceback")
  n=$(ls $F/train/tokens | wc -l); echo "FEAT|s$k|학습 $n|$(ts)"; [ $n = 1300 ] || { echo "토큰 수 안 맞음 s$k — 멈춤"; exit 1; }
  # 같은 계산인지: test 토큰을 G-33 것과 비교 (같은 서버 · 같은 코드면 md5 같아야 함)
  a=$(cd $F/test/tokens && md5sum *.npy | md5sum | cut -c1-8); b=$(cd $G33/s$k/test/tokens && md5sum *.npy | md5sum | cut -c1-8); echo "FEATCHK|s$k|test 토큰 G01 $a · G-33 $b"
done
DATA=$G28/feat/sub-0001/train,$G/feat/s2/train,$G/feat/s3/train,$G/feat/s5/train,$G/feat/s6/train,$G33/slot_A/train,$G33/slot_B/train
for d in ${DATA//,/ }; do [ $(ls $d/tokens | wc -l) = 1300 ] || { echo "토큰 1,300개 아님 $d — 멈춤"; exit 1; }; done
echo "$DATA" | tr ',' '\n' | paste -d' ' <(printf "s1\ns2\ns3\ns5\ns6\ns7\ns8\n") - > $O/data_dirs.txt
# ② 학습
if [ ! -f $O/TRAIN.done ]; then
  gpufree; echo "TRAIN시작|$(ts)"
  mgpy $PR/v4_train.py train --cond tok --lora_r 64 --lora_alpha 64 --data $DATA --z $G31/z_off --train_list $G28/lists/train_uids.txt --val_list $G28/lists/val_uids.txt \
    --bs 4 --accum 2 --lr 1e-4 --lr_new 1e-4 --tok_noise 0 --p_uncond 0.1 --seed 1 --ema 0.999 --trellis_repo $TR \
    --steps 8000 --val_every 500 --val_max 0 --val_by_dir 1 --save_best 1 --save 4000,8000 --out $O > $G/logs/train.log 2>&1
  grep -aE "\[lists\]|\[train\]|TRAIN_DONE|Error|Traceback" $G/logs/train.log | tail -4
  [ -f $O/ft_best.pt ] && grep -q TRAIN_DONE $G/logs/train.log || { echo "TRAIN실패|$(ts)"; exit 1; }
  touch $O/TRAIN.done; echo "TRAIN끝|검증 최저 $(cat $O/best.json)|$(ts)"
fi
FT=$O/ft_best.pt
# ③ 생성 1 → 8 → 5 → 6
tok() { case $1 in 1) echo $G28/feat/sub-0001/test/tokens;; 8) echo $G/in/s8_5090/tokens;; *) echo $G33/s$1/test/tokens;; esac; }
txt() { case $1 in 1) echo $W/prism_a4/in/s1;; *) echo $G33/in/s$1;; esac; }
for k in 1 8 5 6; do
  S=$G/gen/s$k; T=$(tok $k); I=$(txt $k); mkdir -p $S; [ -f $S/GEN.done ] && continue
  [ $(ls $T | wc -l) = 104 ] && [ -f $I/prompt_text.json ] && [ -f $I/steer.json ] || { echo "입력 없음 s$k — 멈춤"; exit 1; }
  gpufree; echo "GEN시작|s$k|LoRA md5 $(md5sum $FT | cut -c1-8)|$(ts)"
  for try in 1 2 3; do
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $T --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model $TM --ss_ft $FT \
      --seed 42 --out $S/glb 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
    [ $(ls $S/glb/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; echo "RETRY|s$k|$try|$(ts)"; sleep 60; done
  n=$(ls $S/glb/*/*.glb 2>/dev/null | wc -l); echo "GEN|s$k|$n / 104|$(ts)"; [ $n = 104 ] || { echo "생성 수 안 맞음 s$k — 멈춤"; exit 1; }
  for try in 1 2 3; do mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $T --ss_ft $FT --ss_only 1 --seed 42 --out $S/ss 2>&1 | grep -aE "GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
    [ $(ls $S/ss/*/occ.npy 2>/dev/null | wc -l) = 104 ] && break; sleep 60; done
  CC=$($CPU $PY - $S <<'P'
import sys, glob, numpy as np
from scipy import ndimage
fs = sorted(glob.glob(f'{sys.argv[1]}/ss/*/occ.npy')); c = [int(ndimage.label(np.unpackbits(np.load(f))[:64 ** 3].reshape(64, 64, 64).astype(bool), np.ones((3, 3, 3)))[1]) for f in fs]
print(f'{len(fs)}개 덩어리 {np.mean(c):.3f}')
P
)
  echo "$T | $FT | $I" > $S/inputs.txt; touch $S/GEN.done; echo "SS|s$k|$CC|$(ts)"
done
echo "=== G01_GEN_DONE $(ts)"
