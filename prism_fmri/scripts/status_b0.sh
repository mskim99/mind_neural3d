#!/bin/bash
# B-0 진행: watch -n 1 bash status_b0.sh  — 외형 정답 끝난 수/전체 · 속도 · 남은 시간(KST 종료 시각), 학습 VAL 줄
B=/home/oem/jhj/MinD-3D++/prism_b0; L=$(ls $B/uids_n*.txt 2>/dev/null | head -1); S0=$(stat -c %Y $B/enc40 2>/dev/null); T=$(wc -l < ${L:-/dev/null} 2>/dev/null || echo 0); D=$(ls $B/enc40/latents 2>/dev/null | wc -l)
S=${S0:-$(date +%s)}; NOW=$(date +%s); E=$((NOW - S))
python3 -c "
d,t,e=$D,$T,$E
r=d/e*3600 if e>0 and d>0 else 0
import time; eta=time.strftime('%H:%M',time.localtime($NOW+(t-d)/r*3600)) if r>0 and t>d else '-'
print(f'외형 정답 {d}/{t} · {r:.0f}개/시간 · 끝 {eta} KST')"
grep -h "^T|" /home/oem/jhj/MinD-3D++/logs/b0_enc40_w*.log 2>/dev/null | tail -2 | cut -c1-150
grep -h "^VAL|\|TRAIN_DONE" /home/oem/jhj/MinD-3D++/logs/b0_train.log 2>/dev/null | tail -2
