#!/bin/bash
# A14 S1 진행 확인: watch -n 1 bash /home/oem/jhj/MinD-3D++/prism_a14/code/prism_fmri/scripts/a14/status_s1.sh
A=/home/oem/jhj/MinD-3D++/prism_a14; E=$A/s1/eval; now=$(date +%s)
echo "A14 S1 $(date '+%m-%d %H:%M:%S')"
for n in rd_true_l2 rd_true_l1 rd_shuf_l2 rd_shuf_l1; do l=$A/logs/s1_$n.log; [ -f $l ] || { echo "학습 $n: 대기"; continue; }
  grep -q A14_S1_TRAIN_DONE $l && { echo "학습 $n: 끝"; continue; }; echo "학습 $n: $(grep -aE '^\[train\]' $l | tail -1 | grep -oE 'step [0-9]+/[0-9]+|[0-9.]+s/step|끝 [0-9-]+ [0-9:]+' | tr '\n' ' ')"; done
d=$(ls $E/*/eval.json 2>/dev/null | wc -l); t=$((7 + 3 + 15))
f=$(ls -t $E/*/eval.json 2>/dev/null | tail -1); t0=$(stat -c %Y $f 2>/dev/null || echo $now); sp=$(awk -v d=$d -v e=$((now - t0)) 'BEGIN{print (d > 1 && e > 0) ? e / (d - 1) : 540}')
echo "평가 세트 $d / $t (세트당 ~$(awk -v s=$sp 'BEGIN{printf "%.0f", s/60}')분) · 남은 세트 $((t - d)) → 끝 $(date -d "@$((now + (t - d) * ${sp%.*} / 2))" '+%m-%d %H:%M') KST (GPU 2장 나눔, 렌더 섞기 학습 끝 기다림 따로)"
for g in 0 1; do echo "GPU $g: $(nvidia-smi -i $g --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"; done
grep -ahE "^(EVAL1?|PICK1?|LAMSTAR|TRAIN1?)" $A/logs/s1_eval2.log $A/logs/s1_gpu1.log 2>/dev/null | tail -5 | cut -c1-140
