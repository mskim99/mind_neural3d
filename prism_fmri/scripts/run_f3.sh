#!/bin/bash
# F-3 (11-29, 5090 GPU 0): F-1(ausvp_app)과 같고 Statistic Regressor 입력만 Variational 갈래 384(Mixed [384:768]) → 7명 2만 스텝 다시 학습
#  ① 짧은 확인 300 스텝(검증 물체 HOLD 8, 손실 기록 · NaN 없음) ② 2만 스텝 7명(HOLD 0) ③ 피험자 1번 먼저: 조향 없음 평가 → 조향 생성 · 진단 렌더 · Blender ④ 나머지 6명
#  w 1.0 · 시드 · 스텝 · 조향 식(f1_steer_json.py) · 평가 번들 · 방향 보정 모두 F-1과 같음. AP · APAC 안 함
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_f3.sh > $W/logs/f3.log 2>&1 < /dev/null & disown
GPU=0 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=0; export CUDA_VISIBLE_DEVICES=0; PY=$W/venv/bin/python; F=$W/prism_f3; mkdir -p $F/react; RUN=ausvp_app_v384
FE=/home/oem/jhj/fair_eval; V=$FE/fair_eval; export FE_PY=$FE/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home
cd $W/run; wait_gpu_free f3
echo "=== 짧은 확인 300 스텝 $(date +%H:%M:%S)"
POLITE=0 MAXJ=1 HOLD=8 OUT=$W/prism_f3chk LP=prism_f3chk STEPS=300 SAVE="" GPU=0 RUNS=$RUN bash $PR/scripts/run_branch.sh
tail -2 $W/prism_f3chk/$RUN/train_log.csv; grep -qi nan $W/prism_f3chk/$RUN/train_log.csv && { echo "NaN — 멈춤"; exit 1; }
echo "=== 2만 스텝 7명 학습 $(date +%H:%M:%S)"
POLITE=0 HOLD=0 OUT=$W/prism_full LP=prism_full STEPS=20000 SAVE=10000 GPU=0 RUNS=$RUN bash $PR/scripts/run_branch.sh
CK=$W/prism_full/$RUN/model_final.pt; [ -f $CK ] || { echo "학습 실패"; exit 1; }; C=$W/prism_full/eval_$RUN
steer() {  # $1 = 번호 (01 …): 조향 α → 생성 → 방향 보정 → 진단 렌더(조향 있음 · 없음) → 반응 · 질감 → Blender(조향 있음)
  local n=$1 S=sub-00$1
  $PY $PR/f1_steer_json.py --comp $C/infer/s$n/${S}_keep/components.npz --base $C/text/s$n/prompt.json --out $F/steer_s$n.json
  SUBN=s$n O8=$F TOK=$C/infer/s$n/${S}_keep/tokens P0=$C/text/s$n/prompt.json SEL=$W/prism_yaw/f3_s$n/yawsel.json STEERS="st_s$n=$F/steer_s$n.json" bash $PR/scripts/run_v8_steer.sh
  [ -d $F/diag/ns_s$n ] || (cd $MG && source $MG/mg_guard.sh >/dev/null && python $PR/v8_diag_render.py --glb $W/prism_yaw/f3_s$n/glb --out $F/diag/ns_s$n) 2>&1 | grep -E "DONE|Error"
  $PY -I $PR/v8_react_feat.py --diag $F/diag --sets ns_s$n,st_s$n --out $F/react | grep REACT
  $PY -I $PR/v10_render_tex.py --diag $F/diag --sets ns_s$n,st_s$n --out $F/react | grep TEX
  echo "DIAG_READY|s$n|$(date +%H:%M:%S)"
  local E=yaw_f3st_s$n; [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $F/st_s$n/yawg glb 0 > $FE/logs/eval_$E.log 2>&1
  echo "CV|st_s$n | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
}
echo "=== 피험자 1번 조향 없음 평가 $(date +%H:%M:%S)"
GPU=0 NS="01" CK=$CK CK_ROOT=$C TAG=f3 bash $PR/scripts/run_sub_eval.sh
echo "=== 피험자 1번 조향 $(date +%H:%M:%S)"; steer 01; echo "S01_DONE $(date +%H:%M:%S)"
echo "=== 나머지 6명 조향 없음 평가 $(date +%H:%M:%S)"
GPU=0 NS="02 03 05 06 07 08" CK=$CK CK_ROOT=$C TAG=f3 bash $PR/scripts/run_sub_eval.sh
for n in 02 03 05 06 07 08; do echo "=== s$n 조향 $(date +%H:%M:%S)"; steer $n; done
echo "=== F3_DONE $(date +%H:%M:%S)"
