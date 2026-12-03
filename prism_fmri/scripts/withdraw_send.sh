#!/bin/bash
# Pro6000 철수 (12-03): 우리 결과 · 체크포인트를 5090 같은 경로로 옮김 (rsync, 이어받기 가능, 5090에 이미 있는 파일은 절대 덮어쓰지 않음 --ignore-existing)
#  bash withdraw_send.sh open        5090 연결 하나를 열어 둠 (5090 oem 비밀번호 한 번) — 이후 묶음은 이 연결로 비밀번호 없이 백그라운드
#  bash withdraw_send.sh manifest    묶음별 보낸 쪽 파일 수 · 총 크기 · 파일 목록(크기) + 체크포인트 sha256 → withdraw/manifest/ (대조용)
#  bash withdraw_send.sh all         B1 → B2 → B3 → B4 차례로 (nohup으로 띄움), 끝나면 SEND_DONE
#  bash withdraw_send.sh small       로컬로 받을 작은 것 묶음 withdraw/small.tar
#  bash withdraw_send.sh status      진행 (watch -n 1 로)
source /home/oem/jhj/MinD-3D++/jhj_guard.sh || exit 1
W=/home/oem/jhj/MinD-3D++; MG=/home/oem/jhj/meshgen_tools; O=$W/withdraw; M=$O/manifest; mkdir -p $M
R=oem@14.38.98.218; SOCK=$O/cm.sock
SSH="ssh -p 11027 -o UserKnownHostsFile=$O/known_hosts -o StrictHostKeyChecking=accept-new -o ControlPath=$SOCK -o ServerAliveInterval=60"
RO="--partial-dir=.rsync-partial --ignore-existing --info=progress2 --no-inc-recursive"   # 끊긴 파일은 .rsync-partial에 두고 이어 받음 (완성 전엔 제 이름으로 안 생김 → --ignore-existing과 같이 써도 안전)
EXC=(--exclude='*.tar' --exclude='*.lock' --exclude='__pycache__' --exclude='prism_g2/smoke' --exclude='prism_g2/infer_train')
# 묶음: 중요한 순서. 경로는 $W 기준
B1="prism_full prism_g2 prism_p5 prism_v4"                                            # 최종 인코더 S-3 · S-1 · S-2 · F-4 체크포인트, 미세조정 A · B, P-5, GT 형상 잠재
B2="prism_s1 prism_s2 prism_s3 prism_branch prism_g3 prism_g4 prism_g5 prism_a1d prism_e1 prism_diag prism_calib prism_v5 prism_v6 prism_v7 prism_v9 prism_v10 prism_v12 prism_vchange logs scripts eval_gt_shape v5_feat.npz"
B3="prism_yaw fair_eval_ref fair_eval_ref_apac fair_eval_v2_apac"                    # 방향 보정 GLB · 8지표 렌더 · 값
B4="data weights"                                                                     # 5090에 거의 다 있음 — 없는 파일만 감 (data의 tar 2개 포함)
case $1 in
open)
  which rsync > /dev/null || { echo "rsync 없음"; exit 1; }
  $SSH -O check $R 2> /dev/null && { echo "이미 열려 있음"; exit 0; }
  $SSH -o ControlMaster=yes -o ControlPersist=yes -fN $R && $SSH $R 'df -h /home/oem/jhj | tail -1' && echo "OPEN_OK $(date +%H:%M:%S)";;
manifest)
  cd $W
  for b in B1 B2 B3 B4; do eval L=\$$b
    find $L -type f ! -name '*.tar' ! -name '*.lock' ! -path '*/__pycache__/*' ! -path 'prism_g2/smoke/*' ! -path 'prism_g2/infer_train/*' -printf '%s\t%p\n' 2>/dev/null | sort -k2 > $M/$b.tsv
    [ $b = B4 ] && find data -type f -name '*.tar' -printf '%s\t%p\n' | sort -k2 >> $M/$b.tsv
    echo "$b 파일 $(wc -l < $M/$b.tsv)개 · $(awk -F'\t' '{s+=$1} END {printf "%.2f GB", s/1e9}' $M/$b.tsv)"
  done | tee $M/summary.txt
  find prism_full prism_g2/ft_A prism_g2/ft_B prism_p5 -name '*.pt' | sort | xargs sha256sum > $M/ckpt_sha256.txt; wc -l < $M/ckpt_sha256.txt | sed 's/^/체크포인트 sha256 /'
  echo "MANIFEST_DONE $(date +%H:%M:%S)";;
one)   # 내부: one B1
  eval L=\$$2; cd $W; T0=$(date +%s)
  echo "=== $2 시작 $(date +%H:%M:%S) | $(awk -F'\t' '{s+=$1} END {printf "%.2f GB", s/1e9}' $M/$2.tsv)"
  if [ $2 = B4 ]; then rsync -aR $RO --exclude='*.lock' -e "$SSH" $L $R:$W/
  else rsync -aR $RO "${EXC[@]}" -e "$SSH" $L $R:$W/; fi
  rc=$?; echo "=== $2 끝 rc=$rc $(date +%H:%M:%S) | $(( ($(date +%s) - T0) / 60 ))분"; exit $rc;;
all)
  $SSH -O check $R 2> /dev/null || { echo "연결이 안 열려 있음 — 먼저 open"; exit 1; }
  [ -s $M/B1.tsv ] || { echo "manifest 먼저"; exit 1; }
  nohup bash -c "for b in B1 B2 B3 B4; do bash $0 one \$b || echo \"=== \$b 실패 — 같은 명령으로 다시 띄우면 이어서 감\"; done; echo \"=== SEND_DONE \$(date +%H:%M:%S)\"" > $O/send.log 2>&1 < /dev/null & disown
  echo "띄움 — 로그 $O/send.log";;
small)
  cd $W
  { find prism_* fair_eval_ref*/out -type f \( -name values.txt -o -name 'values_*.txt' -o -name steer.json -o -name prompt_text.json -o -name yawsel.json -o -name train_log.csv -o -name components.npz -o -name 'dist_perobj.csv' -o -name 'tex_R2.json' -o -path '*/clip/*.json' \) ! -path 'prism_g2/infer_train/*' 2>/dev/null
    echo logs; echo scripts; echo status_branch.sh; echo mind_neural3d/prism_fmri/scripts/pack_ps7_qual.sh; echo withdraw/manifest; echo withdraw/inv.txt; echo withdraw/freeze_MinD-3D++.txt; echo withdraw/freeze_meshgen_tools.txt; } > $O/small.list
  tar -cf $O/small.tar -T $O/small.list -C $MG run_trellis.py 2>&1 | grep -v "Removing leading" | head -5
  echo "SMALL_DONE $(date +%H:%M:%S) | $(du -h $O/small.tar | cut -f1) | 항목 $(wc -l < $O/small.list)";;
status)
  T=$(awk -F'\t' '{s+=$1} END {print s}' $M/B?.tsv 2>/dev/null)
  D=$($SSH $R "cd $W && du -scb $B1 $B2 $B3 $B4 2>/dev/null | tail -1 | cut -f1" 2>/dev/null)
  echo "보낼 것 $(awk -v t=$T 'BEGIN{printf "%.1f GB", t/1e9}') (5090에 이미 있던 것 포함한 5090 쪽 현재 합 $(awk -v d=$D 'BEGIN{printf "%.1f GB", d/1e9}'))"
  grep -aE "===" $O/send.log 2>/dev/null | tail -6
  grep -aE "rc=" $O/send.log > /dev/null 2>&1; tail -c 300 $O/send.log 2>/dev/null | tr '\r' '\n' | grep -v "^$" | tail -2
  $SSH -O check $R 2>&1 | head -1; date +%H:%M:%S;;
*) echo "open | manifest | all | small | status"; exit 1;;
esac
