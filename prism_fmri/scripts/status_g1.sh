#!/bin/bash
# G-1 진행: watch -n 1 bash status_g1.sh — 단계 · 끝난 수/전체 · 속도 · 종료 시각(KST)
W=/home/oem/jhj/MinD-3D++; G=$W/prism_g1
grep -aE "^===|^INFER|ENCZ|IOUZ|SMOKE|^TRAIN|^GLB|^CV" $W/logs/g1.log 2>/dev/null | tail -6 | cut -c1-160
t=$(ls $G/infer_train/*/tokens 2>/dev/null | grep -c npy); echo "학습 토큰 $t / 9100 · 정답 잠재 $(ls $G/zgt 2>/dev/null | wc -l) / 1403"
grep -aE "^\[train tok\]" $W/logs/g1_train.log 2>/dev/null | tail -1
for n in 01 06; do echo "s$n 형상 $(ls $G/gen/s$n/z 2>/dev/null | wc -l)/104 · GLB $(ls $G/gen/s$n/glb/*/*.glb 2>/dev/null | wc -l)/104"; done
