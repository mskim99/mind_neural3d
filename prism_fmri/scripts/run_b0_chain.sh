#!/bin/bash
# B-0 전체 순서 (11-30, 총괄 14:00 줄인 안 ①): 이전 150뷰 인코딩이 꺼지고 F-3 7번 평가가 끝나기를 기다림
#  → 주입 생성 확인(물체 2개, 실패하면 멈춤) → 외형 정답 40뷰 100개 → 주입 학습(600 스텝 · lr 1e-3 · 검증 50 스텝마다) → 1번 test 평가
source "$(dirname "$0")/common.sh" || exit 1
B=$W/prism_b0
until ! pgrep -f "prism_b0/uids_w" > /dev/null && grep -q "CV|st_s07" $W/logs/f3.log; do sleep 30; done
echo "=== 시작 $(date +%H:%M:%S) (이전 인코딩 꺼짐 · F-3 7번 평가 끝)"
rm_free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits); echo "GPU 0 남은 메모리 ${rm_free} MiB"
O=$B/smoke2; mkdir -p $O
(cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py gen --pred $W/prism_full/eval_ausvp/infer/s01/sub-0001_keep/tokens \
  --slat_text $W/prism_full/eval_ausvp/text/s01/prompt.json --text_model microsoft/TRELLIS-text-base --film $B/smoke/best.pt --film_z $B/smoke/z.json --gen_names $B/smoke/names.txt --out $O/glb) 2>&1 | grep -E "주입|GEN_DONE|rror" | tail -4
n=$(find $O/glb -name "*.glb" | wc -l); echo "SMOKE_GEN|GLB $n / 2"; [ $n -ge 1 ] || { echo "주입 생성 확인 실패 — 멈춤"; exit 1; }
bash $PR/scripts/run_b0_enc.sh
STEPS=${STEPS:-600} LR=${LR:-1e-3} EVERY=${EVERY:-50} bash $PR/scripts/run_b0_train.sh
