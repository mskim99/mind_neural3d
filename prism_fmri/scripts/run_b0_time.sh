#!/bin/bash
# B-0 1단계 (11-30, 사용자 확인 13:17): 학습 물체 5개(서로 다른 category, 질감 있는 것)로 TRELLIS 외형 잠재 정답 만들기 시간 재기
source "$(dirname "$0")/common.sh" || exit 1
B=$W/prism_b0; mkdir -p $B; N=${N:-5}; L=${L:-$B/uids_time.txt}
if [ ! -s $L ]; then
  awk -F/ '!s[$1]++' $DR/annotations/core_train_list.txt | while read k; do [ -d $W/data/shapenet_b/$k/images ] && echo $k; done | head -$N > $L
fi
echo "물체 $(wc -l < $L)개: $(tr '\n' ' ' < $L)"
wait_gpu_free b0
(cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $PR/b0/b0_encode.py --uids $L --out $B/enc)
echo "=== B0_TIME_DONE $(date +%H:%M:%S)"
