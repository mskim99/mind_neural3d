#!/bin/bash
# G-10b (12-07 총괄 인계, 사용자 확인 17:54): G-10(겉면 정답 band2 · 토큰 모듈 · 얼린 생성기)을 P-9 모델 토큰으로. GPU 0 (GPU 3 = G-10)
#  ① P-9로 7명 train 1,300 + 1번 test 104 토큰 ② G-10과 같은 학습(정답 prism_g10/band2/zsurf) ③ tokapply → 16개 ss · GLB · GPU 렌더 (판정은 눈으로, 통과해야 5개 · 104)
# 사용: nohup bash run_g10b_4090.sh > $W/logs/g10b0.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); GPU=0 source $SD/common.sh || exit 1
G=$W/prism_g10b; CK=$W/prism_p9/run/model_final.pt; IN=$W/prism_t1/in; PT=$IN/prompt_text.json; ST=$IN/steer.json; L=$PR/g3; DR=$W/data/fMRI-Shape; Z=$W/prism_g10/band2/zsurf
TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; MOD="--tokmod 2 --tokmod_heads 8"; VX="--ann $DR/annotations/core_train_list.txt --trellis_repo $TR"
mkdir -p $G/logs; mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU 0에 다른 사람 — 멈춤"; exit 1; }
[ $(ls $Z/*.npy | wc -l) -ge 1403 ] || { echo "겉면 zsurf 모자람 — 멈춤"; exit 1; }
echo "=== G-10b 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU 0 | 디스크 $(df -h $W | tail -1 | awk '{print $4}')"
for k in 1 2 3 5 6 7 8; do d=$G/infer_train/sub-000${k}_keep
  [ $(ls $d/tokens 2>/dev/null | wc -l) -ge 1300 ] || (cd $W/MinD-3D && $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-000$k --split train --perceptive keep --out $G/infer_train) > $G/logs/infer_s$k.log 2>&1
  echo "INFER|s0$k train|$(ls $d/tokens | wc -l)|$(grep -aoE '범주 정확도 [0-9.]+' $G/logs/infer_s$k.log | tail -1)"; done
(cd $W/MinD-3D && $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-0001 --split test --perceptive keep --out $G/infer_test) 2>&1 | grep -aE "범주 정확도|Error"
DATA=$(for k in 1 2 3 5 6 7 8; do printf "%s," $G/infer_train/sub-000${k}_keep; done)
[ -f $G/ft/ft_4000.pt ] || mgpy $PR/v4_train.py train --cond tok $MOD $VX --data $DATA --z $Z --out $G/ft --steps 4000 --bs 4 --accum 2 --hold 0.1 --save 2000,4000 > $G/logs/train.log 2>&1
grep -aE "\[G-9\]|TRAIN_DONE|Error|Traceback" $G/logs/train.log | tail -3; [ -f $G/ft/ft_4000.pt ] || { echo "학습 실패 — 멈춤"; exit 1; }
mgpy $PR/v4_train.py tokapply $MOD $VX --ckpt $G/ft/ft_4000.pt --data $G/infer_test/sub-0001_keep --out $G/tok_s1 2>&1 | grep -aE "TOKAPPLY_DONE|Error"
O=$G/a/g10b; P=$G/tok_s1/tokens
mgpy $PR/trellis_tools.py ss --trellis_repo $TR --pred $P --names $L/g3_test16.txt --ss_noise cpu --bs 1 --seed 42 --out $O/ss 2>&1 | grep -aE "SS_DONE|Error"
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P --gen_names $L/g3_test16.txt --slat_text $PT --slat_steer $ST --text_model $TM --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|Error"
mgpy $PR/g9_glbsnap.py --dirs g10b=$O/glb --names $L/g3_test16.txt --out $G/snap 2>&1 | tail -1
echo "=== G10B_A_DONE $(date '+%m-%d %H:%M:%S')"
