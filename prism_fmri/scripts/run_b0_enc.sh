#!/bin/bash
# B-0 2단계 (11-30, 사용자 확인 13:17): 외형 정답 N개(기본 100, 13 category 고르게, 학습 split만)
#  14:00 총괄: 줄인 안 ① — 렌더 40뷰(TRELLIS 원래 150뷰, 시간 때문에) · 1병렬 · 출력 prism_b0/enc40 (2병렬은 공용 CPU가 바빠 1병렬보다 느렸음)
source "$(dirname "$0")/common.sh" || exit 1
B=$W/prism_b0; N=${N:-100}; NW=${NW:-1}; VIEWS=${VIEWS:-40}; EO=${EO:-$B/enc40}; L=$B/uids_n$N.txt
if [ ! -s $L ]; then
  python3 - $DR/annotations/core_train_list.txt $N $B/uids_time.txt > $L <<'PY'
import sys, random
K = [l.strip() for l in open(sys.argv[1]) if l.strip()]; N = int(sys.argv[2]); pre = [l.strip() for l in open(sys.argv[3]) if l.strip()]
C = sorted(set(k.split('/')[0] for k in K)); q = [N // len(C) + (i < N % len(C)) for i in range(len(C))]   # 100 = 8 × 9 + 7 × 4
out = []
for c, n in zip(C, q):
    ks = [k for k in K if k.startswith(c + '/')]; random.Random(0).shuffle(ks)
    keep = [k for k in pre if k.startswith(c + '/')]; out += (keep + [k for k in ks if k not in keep])[:n]   # 시간 재기 5개는 그대로 포함
print('\n'.join(out))
PY
fi
echo "물체 $(wc -l < $L)개 (category별 $(cut -d/ -f1 $L | sort | uniq -c | awk '{print $1}' | tr '\n' ' ')) · 병렬 $NW · 뷰 $VIEWS → $EO"
wait_gpu_free b0enc
for w in $(seq 0 $((NW - 1))); do awk -v w=$w -v n=$NW 'NR % n == w' $L > $B/uids_w$w.txt
  (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $PR/b0/b0_encode.py --uids $B/uids_w$w.txt --out $EO --views $VIEWS) > $W/logs/b0_enc40_w$w.log 2>&1 &
done
wait
echo "=== B0_ENC_DONE $(ls $EO/latents | wc -l)개 $(date +%H:%M:%S)"
