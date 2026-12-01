#!/bin/bash
# 12-01 밤 run_g2e.sh = run_g2.sh에서 학습 함수 이름 tr → trn만 바꿈. tr 함수가 셸 tr 명령을 가려 common.sh wait_gpu_free(others_on_gpu)가 우리 생성 프로세스를 남의 것으로 보고 평가 앞에서 무한 대기했음. 끝난 단계(토큰 · 짧은 확인 · A · B)는 파일이 있어 건너뜀
# G-2 (12-01, Pro6000 GPU 1, 총괄 인계 · 사용자 확인 16:28): 최종 모델(S-3) 토큰으로 TRELLIS 형상 단계 미세조정 — ㉮ 진짜 짝(A) · ㉯ 범주 안 뒤섞은 대조(B)
#  G-1(5090)과 같은 설정: 형상 flow cross-attention(+ norm2)만, 4,000 step, 실제 묶음 8(Pro6000 96 GB라 bs 8 × 누적 1), lr 1e-5, 토큰 잡음 0.36, 조건 버림 0.1, 학습 물체 10 % 검증(두 판 같은 목록)
#  ⓪ S-3 학습(model_final.pt) 끝날 때까지 기다림 ① S-3 모델로 7명 × 학습 1,300 예측 토큰 ② GT 형상 잠재(prism_v4/zgt, 1,403 미만이면 encz로 새로) + 되돌린 IoU
#  ③ 짧은 확인 50 step → A · B 4,000 step (메모리 되면 나란히) ④ 피험자 1 · 6 test 104: S-3 조향 있음과 같은 원래 경로(gen --pred · 같은 문장 · 같은 α) + --ss_ft → 방향 보정 → 8지표 → CLIP 범주(d1_clip.py, CPU)
#  → G2_16_DONE + 묶음 (판정은 로컬) ⑤ $G/GO_7 파일이 생기면(판정 통과 뒤 사용자가 touch) A로 나머지 5명 + AP · APAC
#  생성 잠금은 G-2 전용(GEN_LOCK) — S-2 · S-3 평가와 같은 GPU에서 나란히 (남은 메모리 19 GB 확인은 그대로)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_g2e.sh >> /home/oem/jhj/MinD-3D++/logs/g2.log 2>&1 < /dev/null & disown
GPU=1 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=1; export CUDA_VISIBLE_DEVICES=1; PY=$W/venv/bin/python; G=$W/prism_g2; mkdir -p $G
RUN3=aup_app_v384_noshapehead_semblock_nopatch_bank; CK=$W/prism_full/$RUN3/model_final.pt; S3=$W/prism_s3
FE2=$W/fair_eval_ref; FEA=$W/fair_eval_ref_apac; export FE_PY=$PY FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender FE_WORKERS=8 FE_THREADS=8 TORCH_HOME=$W/cache/torch
export GEN_LOCK=$W/gpu_heavy_g2.lock; TM=microsoft/TRELLIS-text-base; SUBS7="1 2 3 5 6 7 8"; STEPS=${STEPS:-4000}; BS=${BS:-8}; ACCUM=${ACCUM:-1}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
echo "=== G-2 걸어 둠 $(date +%H:%M:%S) | 코드 $(cd $PR/.. && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음 ("$5")"}')"
# ⓪ S-3 학습 끝
until [ -f $CK ]; do grep -qaE "짧은 확인 실패|학습 실패|NaN — 멈춤" $W/logs/s3.log 2>/dev/null && { echo "S-3 학습 실패 — G-2 멈춤"; exit 1; }; sleep 60; done; sleep 60
echo "=== S-3 학습 끝 확인 $(date +%H:%M:%S) | 모델 $(md5sum < $CK | cut -c1-8)"; wait_gpu_free g2
# ① 학습 물체 예측 토큰 (7명)
cd $W/run
for k in $SUBS7; do d=$G/infer_train/sub-000${k}_keep
  [ $(ls $d/tokens 2>/dev/null | wc -l) -ge 1300 ] || $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-000$k --split train --perceptive keep --out $G/infer_train > $W/logs/g2_infer_s$k.log 2>&1
  echo "INFER|s0$k train|토큰 $(ls $d/tokens 2>/dev/null | wc -l) | $(grep -aoE '범주 정확도 [0-9.]+' $W/logs/g2_infer_s$k.log 2>/dev/null | tail -1) | $(date +%H:%M:%S)"
done
# ② GT 형상 잠재
Z=$W/prism_v4/zgt; if [ $(ls $Z/*.npy 2>/dev/null | wc -l) -lt 1403 ]; then Z=$G/zgt; mgpy $PR/v4_train.py encz --tgt $TGT --out $Z | grep -aE "ENCZ_DONE|Error|Traceback"; fi
echo "ZGT|$Z|$(ls $Z/*.npy | wc -l)개"; mgpy $PR/v4_train.py iouz --tgt $TGT --out $Z --limit 64 | grep -aE "IOUZ_DONE|Error|Traceback"
DATA=$(for k in $SUBS7; do printf "%s," $G/infer_train/sub-000${k}_keep; done)
# ③ 짧은 확인 → A · B
if [ ! -f $G/smoke/OK ]; then
  mgpy $PR/v4_train.py train --cond tok --data $DATA --z $Z --out $G/smoke --steps 50 --bs $BS --accum $ACCUM --hold 0.1 --val_every 50 --save 50 > $W/logs/g2_smoke.log 2>&1
  grep -q TRAIN_DONE $W/logs/g2_smoke.log && { touch $G/smoke/OK; echo "SMOKE OK | $(grep -aE '^\[train' $W/logs/g2_smoke.log | tail -1 | cut -c1-200)"; } || { echo "SMOKE 실패 — 멈춤"; grep -aE "OutOfMemory|Error|Traceback" $W/logs/g2_smoke.log | tail -3; exit 1; }
fi
trn() { [ -f $G/ft_$1/ft_$STEPS.pt ] || mgpy $PR/v4_train.py train --cond tok --data $DATA --z $Z --out $G/ft_$1 --steps $STEPS --bs $BS --accum $ACCUM --hold 0.1 --save $((STEPS / 2)),$STEPS $2 > $W/logs/g2_train_$1.log 2>&1
  echo "TRAIN|$1|$(grep -aE '^\[train' $W/logs/g2_train_$1.log | tail -1 | cut -c1-200)|$(date +%H:%M:%S)"; grep -aE "Error|Traceback" $W/logs/g2_train_$1.log | tail -2; }
echo "=== 미세조정 A(진짜 짝) · B(범주 안 뒤섞음) $(date +%H:%M:%S)"
trn A "" & PA=$!; sleep 300
if [ "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 45000 ]; then trn B "--shuffle_in_cat 0" & PB=$!; wait $PA $PB; else echo "메모리 부족 — B는 A 뒤에"; wait $PA; trn B "--shuffle_in_cat 0"; fi
for t in A B; do [ -f $G/ft_$t/ft_$STEPS.pt ] || { echo "체크포인트 없음 $t — 멈춤"; exit 1; }; done
# ④ 평가: 원래 경로 + --ss_ft (S-3 조향 있음과 같은 토큰 · 문장 · α · seed)
evalg() {   # evalg <A|B> <피험자 번호>
  local t=$1 k=$2 s=s0$2; local D=$W/prism_branch/subs/s3/sub-000${2}_keep ST=$S3/s$2/steer.json O=$G/gen_${1}_s0$2 Y=$G/yaw_${1}_s0$2 E=yaw_g2${1}_s0$2; mkdir -p $O $Y
  until [ -f $ST ] && [ -d $D/tokens ]; do sleep 60; done   # S-3 평가가 조향 α를 만든 뒤
  wait_gpu_free g2_$t$s; freewait 19000
  [ $(cnt $O/glb) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $D/tokens --slat_text $D/prompt_text.json --slat_steer $ST --text_model $TM --ss_ft $G/ft_$t/ft_$STEPS.pt --out $O/glb 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
  if [ ! -f $Y/yawsel.json ]; then ls $O/glb/*/*.glb > $Y/list.txt
    $FE_BLENDER -b -t 4 -P $FE2/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $D/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
  [ $(cnt $Y/glb) -ge 104 ] || $PY $PR/yaw_apply.py --glb $O/glb --sel $Y/yawsel.json --out $Y/glb | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ -f $FE2/out/$E/values.txt ] || bash $FE2/run_eval.sh $E $Y/glb glb 1 > $W/logs/eval_$E.log 2>&1
  echo "CV|g2${t}_$s | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $FE2/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
}
(evalg A 1; evalg A 6) & sleep 120; (evalg B 1; evalg B 6) & wait
for k in 1 6; do until [ -f $FE2/out/yaw_s3st_s$k/values.txt ]; do sleep 60; done; done   # 고정 생성기(S-3 조향 있음) 렌더도 CLIP에
mgpy $PR/d1_clip.py --out $G/clip --dirs $(for t in A B; do for k in 1 6; do printf "g2%s_s0%s=%s " $t $k $FE2/out/yaw_g2${t}_s0$k/render_R2; done; done) s3st_s01=$FE2/out/yaw_s3st_s1/render_R2 s3st_s06=$FE2/out/yaw_s3st_s6/render_R2 2>&1 | grep -aE "CLIP_DONE|ALL_DONE|Error"
cd $W && tar cf $G/g2_16.tar $(ls -d fair_eval_ref/out/yaw_g2*_s0[16]/values.txt fair_eval_ref/out/yaw_s3st_s[16]/values.txt prism_g2/clip prism_g2/ft_*/train_log.csv prism_g2/ft_*/val_uids.json prism_g2/ft_B/shuffle_map.json 2>/dev/null) \
  $(ls fair_eval_ref/out/yaw_g2*_s0[16]/render_R2/*/0.png fair_eval_ref/out/yaw_s3st_s[16]/render_R2/*/0.png 2>/dev/null)
echo "=== G2_16_DONE $(date +%H:%M:%S) | $(ls -la $G/g2_16.tar | awk '{print $5}') | 7명 확장은 판정 뒤 touch $G/GO_7"
# ⑤ 판정 통과 뒤: A로 나머지 5명 + AP · APAC
until [ -f $G/GO_7 ]; do [ -f $G/STOP ] && { echo "=== G-2 7명 안 함 (STOP)"; exit 0; }; sleep 120; done
echo "=== 7명 확장 $(date +%H:%M:%S)"
(for k in 2 5 8; do evalg A $k; done) & sleep 120; (for k in 3 7; do evalg A $k; done) & sleep 120
( I=$S3/apac; for X in AP APAC; do S=$([ $X = AP ] && echo sub-0009 || echo sub-0011); N=$([ $X = AP ] && echo 104 || echo 220); d=$I/${S}_as01_keep; O=$G/apac_${X}
    until [ -f $I/prompt_$X.json ] && [ $(ls $d/tokens 2>/dev/null | wc -l) -ge $N ]; do sleep 120; done
    freewait 19000; [ $(cnt $O/glb) -ge $N ] || mgpy $PR/trellis_tools.py gen --pred $d/tokens --slat_text $I/prompt_$X.json --text_model $TM --ss_ft $G/ft_A/ft_$STEPS.pt --out $O/glb 2>&1 | grep -aE "GEN_DONE|Error|없음"
  done
  SETS="g2A_AP:$G/apac_AP/glb:$I/sub-0009_as01_keep/tokens:shape:v2 g2A_APAC220:$G/apac_APAC/glb:$I/sub-0011_as01_keep/tokens:shape:apac" PAR=2 FE2=$FE2 FEA=$FEA FE_RUN=run_eval.sh GPU=1 bash $PR/scripts/run_yaw_v2.sh > $W/logs/g2_apac.log 2>&1
  echo "CV|g2A_AP | $(grep -E '^(CD|EMD|FPD)\s' $FE2/out/yaw_g2A_AP/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | CV|g2A_APAC | $(grep -E '^(CD|EMD|FPD)\s' $FEA/out/yaw_g2A_APAC220/values.txt 2>/dev/null | tr -s ' \t\n' ' ')" ) &
wait
cd $W && tar cf $G/g2_7.tar $(ls -d fair_eval_ref/out/yaw_g2A_s0*/values.txt fair_eval_ref/out/yaw_g2A_AP/values.txt fair_eval_ref_apac/out/yaw_g2A_APAC220/values.txt 2>/dev/null) $(ls fair_eval_ref/out/yaw_g2A_s0[23578]/render_R2/*/0.png 2>/dev/null)
echo "=== G2_DONE $(date +%H:%M:%S) | $(ls -la $G/g2_7.tar | awk '{print $5}') | 디스크 $(df -h $W | tail -1 | awk '{print $4" 남음"}')"
