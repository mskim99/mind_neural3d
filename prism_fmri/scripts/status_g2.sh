#!/bin/bash
# G-2 진행 표 — 기다림(S-3 학습) · 토큰 · 미세조정 A · B(스텝 · 속도 · 끝 시각 KST) · 평가 단계. 읽기만 함
# 사용: watch -n 1 bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_g2.sh
W=/home/oem/jhj/MinD-3D++; G=$W/prism_g2; FE2=$W/fair_eval_ref; now=$(date +%s); kst() { date -d "@$(( $1 + 32400 ))" +%H:%M; }
echo "=== G-2 S-3 토큰으로 형상 단계 미세조정 (Pro6000 GPU 1) · 지금 $(kst $now) KST"
L=$W/logs/g2.log; [ -f $L ] && grep -aE "^===|^INFER|^ZGT|IOUZ|SMOKE|^TRAIN|^CV\||Error|Traceback|멈춤|실패|부족" $L | tail -6 | cut -c1-200
[ -f $W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final.pt ] || echo "  (S-3 학습 끝 기다리는 중 — status_s3.sh)"
echo "  학습 물체 토큰: $(for k in 1 2 3 5 6 7 8; do printf "s0%s %s · " $k $(ls $G/infer_train/sub-000${k}_keep/tokens 2>/dev/null | wc -l); done)/1300"
for t in A B; do C=$G/ft_$t/train_log.csv; [ -f $C ] || continue
  st=$(grep -E '^[0-9]+,[0-9.]' $C | tail -1 | cut -d, -f1); t0=$(stat -c %Y $G/ft_$t/val_uids.json 2>/dev/null || stat -c %Y $C)
  if [ -f $G/ft_$t/ft_4000.pt ]; then echo "  미세조정 $t 4000/4000 끝남 | 검증 손실 $(grep -E '^[0-9]+,,,,' $C | tail -1 | cut -d, -f5)"
  elif [[ "$st" =~ ^[0-9]+$ ]] && [ $st -gt 0 ]; then e=$(( now - t0 )); r=$(( (4000 - st) * e / st ))
    echo "  미세조정 $t $st/4000 · $(awk "BEGIN{printf \"%.0f\", $st*60/$e}")스텝/분 · 남은 $(( r / 60 ))분 · 끝 $(kst $(( now + r ))) KST · 검증 손실 $(grep -E '^[0-9]+,,,,' $C | tail -1 | cut -d, -f5)"
  else echo "  미세조정 $t 시작 중"; fi; done
for t in A B; do for k in 1 6 2 3 5 7 8; do O=$G/gen_${t}_s0$k; [ -d $O ] || continue
  echo "  평가 g2${t}_s0$k: GLB $(ls $O/glb/*/*.glb 2>/dev/null | wc -l)/104 · 방향 보정 $(ls $G/yaw_${t}_s0$k/glb/*/*.glb 2>/dev/null | wc -l)/104 · 8지표 $([ -f $FE2/out/yaw_g2${t}_s0$k/values.txt ] && echo 끝 || echo -)"; done; done
[ -f $G/g2_16.tar ] && echo "  1 · 6번 묶음 $(ls -la $G/g2_16.tar | awk '{print $5}') · 7명 확장: $([ -f $G/GO_7 ] && echo 진행 || echo '판정 뒤 touch GO_7')"
echo "--- GPU 1: $(nvidia-smi -i 1 --query-gpu=memory.used,utilization.gpu --format=csv,noheader) · 프로세스(pid 메모리) $(nvidia-smi -i 1 --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';') · 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
