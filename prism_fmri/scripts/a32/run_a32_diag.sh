#!/bin/bash
# A32 ① 생성 없는 진단 (총괄 인계 12-21, 사용자 21:11 · 바탕 모델 사용자 12-22 01:03 = prism_a28/vit_7000, 총괄 05:37 실행 지시)
#  A28 AP · APAC 생성(run_a28ns.sh)이 끝난 뒤 GPU 0에서 (생성과 메모리가 겹치지 않게). 문턱 판정까지만, 생성은 하지 않음
# 사용: setsid -f bash run_a32_diag.sh > $W/prism_a32/logs/diag.log 2>&1 < /dev/null
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A=$W/prism_a32; mkdir -p $A/logs $A/diag; PY=$W/venv/bin/python; DR=$W/data/fMRI-Shape
CK=$W/prism_a28/vit_7000/enc/model_final.pt; WL=$W/prism_a28/ns7000/logs/run.log
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
ts() { date '+%m-%d %H:%M:%S'; }
echo "=== A32 진단 대기 $(ts) | 코드 $(cat $A/code/COMMIT 2>/dev/null) | 인코더 $(md5sum < $CK | cut -c1-8)"
[ "${A32_NOW:-0}" = 1 ] || until grep -aq "^GEN|apac" $WL || grep -aq "A28NS_END\|멈춤" $WL; do sleep 60; done   # 총괄 05:43: A32_NOW=1이면 생성 안 기다리고 바로
echo "=== A32 진단 시작 $(ts)"; wait_gpu_free a32_diag
for L in vit mixed; do echo "=== 자리 $L $(ts)"   # vit = ViT 인코더 출력(이 모델 Semantic이 주로 가는 길) · mixed = 인계 정의(SV Encoder 출력)
  (cd $W/MinD-3D && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && $CPU $PY $PR/a32_diag.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --prism $PR \
    --app_npz $W/prism_a9/app_target_global.npz --tgt $W/data/shape_targets --level $L --swap ${A32_SWAP:-1} --out $A/diag_$L${A32_SFX:-} 2>&1); done
echo "=== A32_DIAG_END $(ts)"
