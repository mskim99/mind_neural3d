#!/bin/bash
# G-33 5090 몫 (12-13 총괄 인계, 사용자 16:59 "5090 비어있으면 거기도 피험자 나눠서 돌려") — run_g33_4090.sh(8596b60)를 5090 경로 · CPU 몫으로만 바꿈. 피험자 7 · 8, GPU 0
#  바뀐 것: z_off = 4090 prism_g31/z_off 복사본($W/prism_g33/z_off) · 나눔 목록 = 4090 prism_g28/lists 복사본 · P-10 = $W/ckpt4090/p10/model_final_5090.pt(가중치 같음, enc_paths만 5090 경로) · 문장 · 조향 = $W/prism_s3/s<k>(md5 같음) · CPU 6-11,18-23
# 원래 머리말: G-33 (12-13 총괄 인계, 사용자 확인 16:00 "4090 기준으로 나머지 피험자 다 돌려줘"): 찢어짐 없는 LoRA(G-31 공식 방식 정답)를 피험자별로 학습 + test 104 끝까지 생성
#  한 GPU 체인이 피험자 여러 명을 차례로 (GPU 0: 6 → 3 → 7, GPU 3: 2 → 5 → 8). 피험자마다:
#   ① 조건 토큰(g33_feat.py, P-10 얼림 — g28_feat.py와 같은 계산): 학습 1,300은 체인 몫 칸(slot_<SLOT>/train, 다음 피험자가 덮어씀 — 디스크), test 104는 s<k>/test
#   ② 얼린 원본 끝까지 생성 104 (G-27 B2 · G-31b 얼린 행과 같은 설정: 그 피험자 토큰 · prism_s3/s<k> 문장 · 조향(5090에서 옮김, md5 확인) · TRELLIS-text-base · seed 42)
#   ③ LoRA 학습 = G-31 off와 같은 인자(정답 z_off, 학습 1,169 · 검증 130, Q · V r 64, lr 1e-4, 4 × 누적 2, 4,000 step, 시드 1, EMA 0.999, 조건 버림 0.1, 잡음 0)
#      저장은 검증 최저(ft_best · lora_best · online_best)만 (--save "" → step 저장 · state 없음)
#   ④ 1단계 104 (가이던스 없음 · seed 42) 얼린 · LoRA → 덩어리 수(26-연결) 평균. LoRA ≥ 1.3이고 얼린보다 많으면 STOP_lora (끝까지 생성 안 함)
#   ⑤ LoRA 끝까지 생성 104 (②와 같고 --ss_ft만 다름)
#  로컬 평가 단계(yawsel · tex · CLIP)가 q/req_<세트>를 올리면 단계 사이에서 비켜 줌(최대 90분). 디스크가 모자라면 기다림(최대 6시간)
# 사용: GPU=0 SLOT=A SUBJ="6 3 7" nohup bash run_g33_4090.sh > $W/prism_g33/logs/chain_A.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=$GPU
G=$W/prism_g33; G31=$W/prism_g33; G28=$W/prism_g28; TR=$MG/repo/third_party/TRELLIS; DR=$W/data/fMRI-Shape; PY=$W/venv/bin/python; TM=microsoft/TRELLIS-text-base
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"; Q=$G/q; TRN=$G/slot_$SLOT/train; mkdir -p $G/logs $Q $TRN
export GEN_LOCK=$G/gen_gpu$GPU.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
now() { date +%s; }; ts() { date '+%m-%d %H:%M:%S'; }
gpufree() { local t0=$(now); while [ -n "$(others_on_gpu)" ]; do [ $(( $(now) - t0 )) -gt 7200 ] && { echo "GPU $GPU에 다른 사람 2시간 — 멈춤 $(ts)"; exit 1; }; sleep 60; done; }
freegb() { df -BG $W | tail -1 | awk '{print $4}' | tr -d G; }
diskok() { local t0=$(now) w=0; while [ $(freegb) -lt $1 ]; do [ $w = 0 ] && { echo "DISK대기|남은 $(freegb) GB < $1 GB|$(ts)"; w=1; }; [ $(( $(now) - t0 )) -gt 21600 ] && { echo "디스크 6시간 — 멈춤 $(ts)"; exit 1; }; sleep 120; done; }
pending() { for r in $Q/req_*; do [ -e "$r" ] || continue; [ -f $Q/done_${r##*/req_} ] || return 0; done; return 1; }
yieldq() { local t0=$(now); while pending && [ $(( $(now) - t0 )) -lt 5400 ]; do sleep 30; done; }
gen() {   # gen <세트 이름> [ft]
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $S/test/tokens --slat_text $I/prompt_text.json --slat_steer $I/steer.json --text_model $TM ${2:+--ss_ft $2} \
    --seed 42 --out $S/glb_$1 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
  local n=$(ls $S/glb_$1/*/*.glb 2>/dev/null | wc -l); echo "GEN|s$k|$1|$n / 104|$(ts)"; [ $n = 104 ] && touch $S/GEN_$1.done; }
echo "=== G-33 체인 $SLOT GPU $GPU 피험자 $SUBJ 시작 $(ts) (5090 서버 시각) | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(freegb) GB"
for k in $SUBJ; do
  SUB=sub-000$k; S=$G/s$k; I=$W/prism_s3/s$k; O=$S/ft; mkdir -p $S
  [ -f $I/prompt_text.json ] && [ -f $I/steer.json ] || { echo "문장 · 조향 없음 s$k — 멈춤"; exit 1; }
  # ① 조건 토큰
  yieldq; diskok 5; gpufree; touch $S/feat_start; echo "FEAT시작|s$k|$(ts)"
  (cd $W/MinD-3D && $CPU $PY $PR/g33_feat.py $W/ckpt4090/p10/model_final_5090.pt $DR $W/MinD-3D $SUB $TRN $S/test 2>&1 | grep -aE "G33_FEAT|Error|Traceback")
  ntr=$(find $TRN/tokens -name '*.npy' -newer $S/feat_start | wc -l); nte=$(find $S/test/tokens -name '*.npy' -newer $S/feat_start | wc -l)
  echo "FEAT|s$k|학습 새로 쓴 것 $ntr / 칸 전체 $(ls $TRN/tokens | wc -l) · test $nte|$(ts)"
  [ $ntr = 1300 ] && [ $(ls $TRN/tokens | wc -l) = 1300 ] && [ $nte = 104 ] || { echo "토큰 수 안 맞음 s$k — 멈춤"; exit 1; }
  # ② 얼린 원본 끝까지 생성
  yieldq; diskok 2; gpufree; gen frz
  # ③ 학습
  yieldq; diskok 2; gpufree; echo "TRAIN시작|s$k|$(ts)"
  mgpy $PR/v4_train.py train --cond tok --lora_r 64 --lora_alpha 64 --data $TRN --z $G31/z_off --train_list $G28/lists/train_uids.txt --val_list $G28/lists/val_uids.txt \
    --bs 4 --accum 2 --lr 1e-4 --lr_new 1e-4 --tok_noise 0 --p_uncond 0.1 --seed 1 --ema 0.999 --trellis_repo $TR \
    --steps 4000 --val_every 500 --save_best 1 --save "" --out $O > $G/logs/train_s$k.log 2>&1
  grep -aE "\[lists\]|\[train\]|TRAIN_DONE|Error|Traceback" $G/logs/train_s$k.log | tail -4
  [ -f $O/ft_best.pt ] || { echo "TRAIN실패|s$k|$(ts)"; exit 1; }
  echo "TRAIN끝|s$k|검증 최저 $(cat $O/best.json)|$(ts)"
  # ④ 1단계 104 얼린 · LoRA + 덩어리 수
  yieldq; gpufree
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $S/test/tokens --ss_only 1 --seed 42 --out $S/ss_frz 2>&1 | grep -aE "GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $S/test/tokens --ss_ft $O/ft_best.pt --ss_only 1 --seed 42 --out $S/ss_lora 2>&1 | grep -aE "형상 flow 미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-200
  CC=$($CPU $PY - $S <<'P'
import sys, glob, os, numpy as np
from scipy import ndimage
S = sys.argv[1]; r = {}
for t in ('frz', 'lora'):
    fs = sorted(glob.glob(f'{S}/ss_{t}/*/occ.npy')); c = [int(ndimage.label(np.load(f).astype(bool), np.ones((3, 3, 3)))[1]) for f in fs]; r[t] = (len(fs), float(np.mean(c)))
print(f"{r['frz'][0]} {r['frz'][1]:.3f} {r['lora'][0]} {r['lora'][1]:.3f}")
P
)
  read nf cf nl cl <<< "$CC"; echo "SS|s$k|얼린 $nf개 덩어리 $cf · LoRA $nl개 덩어리 $cl|$(ts)"
  if awk -v a=$cl -v b=$cf 'BEGIN{exit !(a >= 1.3 && a > b)}'; then echo "STOP|s$k|LoRA 덩어리 $cl ≥ 1.3 (얼린 $cf) — 끝까지 생성 안 함"; touch $S/STOP_lora; continue; fi
  # ⑤ LoRA 끝까지 생성
  yieldq; diskok 1; gpufree; gen lora $O/ft_best.pt
  echo "SUBJ끝|s$k|디스크 $(freegb) GB|$(ts)"
done
echo "=== G33_CHAIN_${SLOT}_DONE $(ts)"
