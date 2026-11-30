#!/bin/bash
# F-3 다시 하기 (11-30 15:4x): B-0 외형 정답 인코딩(GPU 0 약 12 GB)과 겹쳐 메모리가 모자라 실패한 두 단계만 다시
#  ① 7번 조향 있음 8지표: 렌더는 끝, 질감 지표(LPIPS)에서 OOM → run_eval.sh 다시 (렌더 그대로)
#  ② 8번 조향 생성: OOM으로 GLB 0개 → 빈 출력은 _oom으로 옮기고(mv) steer 08 전체 다시 (α → 생성 → 방향 보정 → 진단 렌더 → 반응 · 질감 → 8지표)
#  run_f3.sh가 끝나기를 기다리고, GPU 0 남은 메모리가 21 GB 넘을 때 시작. 끝나면 prism_f3/FIX_DONE (B-0 학습 · 평가가 이것을 기다림)
GPU=0 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
GPU=0; export CUDA_VISIBLE_DEVICES=0; PY=$W/venv/bin/python; F=$W/prism_f3; RUN=ausvp_app_v384; C=$W/prism_full/eval_$RUN
FE=/home/oem/jhj/fair_eval; V=$FE/fair_eval; export FE_PY=$FE/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home
while pgrep -f "scripts/run_f3.sh" > /dev/null; do sleep 30; done
echo "=== run_f3.sh 끝 확인 $(date +%H:%M:%S)"
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
# ②의 빈 출력 옮기기 (지우지 않음)
for d in $F/st_s08 $F/diag/st_s08 $V/out/yaw_f3st_s08; do [ -d $d ] && mv $d ${d}_oom; done
for f in $F/react/react_st_s08.npz $F/react/tex_st_s08.npz; do [ -f $f ] && mv $f ${f%.npz}_oom.npz; done
# ① 7번 8지표
freewait 21000; echo "=== 7번 조향 있음 8지표 다시 $(date +%H:%M:%S)"
bash $V/run_eval.sh yaw_f3st_s07 $F/st_s07/yawg glb 0 > $FE/logs/eval_yaw_f3st_s07_fix.log 2>&1
echo "CV|st_s07 | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/yaw_f3st_s07/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
# ② 8번 조향 (run_f3.sh steer()와 같은 줄)
freewait 21000; echo "=== 8번 조향 다시 $(date +%H:%M:%S)"; n=08; S=sub-0008
$PY $PR/f1_steer_json.py --comp $C/infer/s$n/${S}_keep/components.npz --base $C/text/s$n/prompt.json --out $F/steer_s$n.json
SUBN=s$n O8=$F TOK=$C/infer/s$n/${S}_keep/tokens P0=$C/text/s$n/prompt.json SEL=$W/prism_yaw/f3_s$n/yawsel.json STEERS="st_s$n=$F/steer_s$n.json" bash $PR/scripts/run_v8_steer.sh
$PY -I $PR/v8_react_feat.py --diag $F/diag --sets ns_s$n,st_s$n --out $F/react | grep REACT
$PY -I $PR/v10_render_tex.py --diag $F/diag --sets ns_s$n,st_s$n --out $F/react | grep TEX
echo "DIAG_READY|s$n|$(date +%H:%M:%S)"
bash $V/run_eval.sh yaw_f3st_s$n $F/st_s$n/yawg glb 0 > $FE/logs/eval_yaw_f3st_s$n.log 2>&1
echo "CV|st_s$n | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/yaw_f3st_s$n/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
touch $F/FIX_DONE; echo "=== F3_FIX_DONE $(date +%H:%M:%S)"
