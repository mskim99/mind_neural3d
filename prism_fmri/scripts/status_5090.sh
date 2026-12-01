#!/bin/bash
# 5090에서 지금 도는 것만 한 화면: watch -n 10 bash status_5090.sh — 끝난 수/전체 · 속도 · 남은 시간 · 예상 종료(KST)
W=/home/oem/jhj/MinD-3D++; E=$W/prism_e1; V=/home/oem/jhj/fair_eval/fair_eval/out; now=$(date +%s)
eta() { local done=$1 total=$2 t0=$3; [ $done -le 0 ] && { echo "시작 전"; return; }; [ $done -ge $total ] && { echo "끝"; return; }
  local e=$(( now - t0 )); local r=$(( e * (total - done) / done )); echo "남은 약 $(( r / 60 ))분 · 끝 $(date -d @$(( now + r )) +%H:%M) KST"; }
echo "== $(date +%H:%M:%S) · GPU 0 $(nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"
# E-1: 지표 계산 tex json (4세트 × (A · B · A′) × 3묶음 = 36)
if pgrep -f "run_e1" > /dev/null; then n=$(ls $E/tex/*.json 2>/dev/null | wc -l); t0=$(stat -c %Y $(ls -tr $E/tex/*.json | head -1))
  echo "E-1   지표 $n/36 · $(eta $n 36 $t0) | MinD-3D++ 행: $(tail -1 $W/logs/e1_mpp.log | cut -c1-60)"; fi
# G-1d: 생성 4세트 (AP 104 × 2 · APAC 220 × 2 = 648) → 뒤처리
if pgrep -f "run_g1d.sh|until grep -q E1_MPP_DONE" > /dev/null; then n=0; for X in AP APAC; do for c in fixed ft; do n=$(( n + $(ls $W/prism_g1d/$X/$c/glb/*/*.glb 2>/dev/null | wc -l) )); done; done
  if grep -q "=== 뒤처리" $W/logs/g1d.log 2>/dev/null; then echo "G-1d  생성 끝 · 뒤처리 중: $(grep -aE 'CV\|' $W/logs/g1d.log | wc -l)/4 세트 평가 끝 (끝 01:00 추정)"
  elif pgrep -f "^bash mind_neural3d/prism_fmri/scripts/run_g1d.sh" > /dev/null; then t0=$(stat -c %Y $W/logs/g1d.log); echo "G-1d  생성 $n/648 (이번 실행 시작 $(date -d @$t0 +%H:%M)) · 1세트(104)당 약 25분"
  else echo "G-1d  E-1 끝나기를 기다림 (생성 $n/648 남아 있음)"; fi; fi
# G-1c: 생성 4세트 × 104 = 416 → 뒤처리
if pgrep -f "run_g1c.sh" > /dev/null; then n=0; for c in mix05 s2000; do for s in 01 06; do n=$(( n + $(ls $W/prism_g1c/$c/s$s/glb/*/*.glb 2>/dev/null | wc -l) )); done; done
  if grep -q "=== 뒤처리" $W/logs/g1c.log 2>/dev/null; then echo "G-1c  생성 끝 · 뒤처리 중: $(grep -aE 'CV\|' $W/logs/g1c.log | wc -l)/4 세트 평가 끝"
  elif [ $n -gt 0 ]; then echo "G-1c  생성 $n/416"; else echo "G-1c  G-1d 생성 끝나기를 기다림 (끝 04:00 추정)"; fi; fi
