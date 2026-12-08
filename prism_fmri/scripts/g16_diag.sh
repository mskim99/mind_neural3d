#!/bin/bash
# G-16 진단 1 (ⓐ 토큰 오차 · ⓑ Mixed 풀링 같은 범주 양자택일 · ⓒ 1단계 GT IoU 104 · ⓓ category): 체크포인트 하나에 대해, 같은 GPU에서
# 사용: GPU=<2|3> CK=<pt> R=<결과 폴더> bash g16_diag.sh
SD=$W_SCRIPTS; source ~/neuro3d_work/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/common.sh || exit 1
G=$W/prism_g16; DR=$W/data/fMRI-Shape; TR=$MG/repo/third_party/TRELLIS; mkdir -p $R
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
echo "=== 진단 1 $(date '+%H:%M:%S') | $CK → $R | GPU $CUDA_VISIBLE_DEVICES"
(cd $W/MinD-3D && $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-0001,sub-0006 --split test --perceptive keep --out $R/infer_test) 2>&1 | grep -aE "범주 정확도|Error"
$W/venv/bin/python $PR/g16_tokerr.py $R/infer_test $W/data/shape_targets/dino $R/diag_a_d.json sub-0001 sub-0006
(cd $W/MinD-3D && $W/venv/bin/python $PR/g16_feat.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-0001,sub-0006 --g13 $W/prism_g13/feat --out $R) 2>&1 | grep -aE "DONE|Error"
ln -sfn $G/teacher $R/teacher; ln -sf $G/feat/targets_dino0.npz $R/feat/; ln -sf $G/feat/targets_ss_pca64.npz $R/feat/
taskset -c 5-9,15-19 nice -n 10 $W/venv/bin/python $PR/g16_readout.py --dir $R --ann $DR/annotations --subs 1 6 --out $R/readout.json 2>&1 | grep -aE "trunk  uni3d|sem    uni3d|DONE|Error"
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $R/infer_test/sub-0001_keep/tokens --ss_only 1 --seed 42 --out $R/ss 2>&1 | grep -aE "GEN_DONE|Error|Traceback"
mgpy $PR/g14_iou.py $R/iou.json "p10=$W/prism_p10/gen/{u}/occ.npy" "this=$R/ss/{u}/occ.npy" 2>&1 | grep -v Warn
echo "=== G16_DIAG_DONE $(date '+%H:%M:%S')"
