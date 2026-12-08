#!/bin/bash
# G-17 B (12-09, 총괄 인계 · 사용자 확인 02:52): 피험자 1 train 검증 104개(13 category × 8, category마다 uid 정렬 뒤 seed 0) — 오늘 최종과 같은 생성(P-10 + 세밀함 조향 + 밝기 쌍 ① β 1, 얼린 TRELLIS, seed 42)
#  → 자기 토큰 12방위 yawsel(ⓐ의 방향을 ⓑ · ⓒ에 그대로) → g17_B.py(CPU)로 ⓐ · ⓑ · ⓒ CD · EMD
#  GPU 0만 (GPU 1은 사용자 직접 확인 전 쓰지 않음)
# 사용: nohup bash .../run_g17_B.sh > /home/oem/jhj/MinD-3D++/logs/g17_B.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; V=/home/oem/jhj/fair_eval/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender; T=$W/prism_g17; mkdir -p $T
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
CK=$W/ckpt4090/p10/model_final_5090.pt
echo "=== G-17 B 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | $CK"
$PY - $W/data/fMRI-Shape/annotations/core_train_list.txt $T/train104.txt <<'P'
import sys, numpy as np, collections
L = [l.strip() for l in open(sys.argv[1]) if l.strip()]; by = collections.defaultdict(list)
for k in L: by[k.split('/')[0]].append(k)
rng = np.random.default_rng(0); sel = []
for c in sorted(by): x = sorted(by[c]); sel += [x[i] for i in sorted(rng.choice(len(x), 8, replace=False))]
open(sys.argv[2], 'w').write('\n'.join(sel) + '\n'); print('TRAIN104', len(sel))
P
cut -d/ -f2 $T/train104.txt > $T/names.txt
wait_gpu_free g17B
I=$T/infer_train/sub-0001_keep
[ -f $I/components.npz ] || (cd $W/MinD-3D && $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $W/data/fMRI-Shape --ckpt $CK --subs sub-0001 --split train --perceptive keep --out $T/infer_train) 2>&1 | grep -aE "범주 정확도|Error|Traceback"
echo "INFER|토큰 $(ls $I/tokens | wc -l)|$(date +%H:%M:%S)"
mkdir -p $T/gen_in; $PY $PR/qtab_prep.py $I/components.npz $(paste -sd, $T/names.txt) $T/gen_in b1 2> $T/gen_in/prep.log; ls $T/gen_in
freewait 24000
mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $I/tokens --gen_names $T/names.txt --slat_text $T/gen_in/prompt_text.json --steer_runs $T/gen_in/runs.json --text_model microsoft/TRELLIS-text-base --seed 42 --out $T/gen > $T/gen.log 2>&1
echo "GEN|$(ls $T/gen/qt/*/*.glb 2>/dev/null | wc -l) / 104|$(date +%H:%M:%S)"
# ⓐ 방향: 자기 토큰 12방위 yawsel
mkdir -p $T/tok; for u in $(cat $T/names.txt); do ln -sfn $I/tokens/$u.npy $T/tok/$u.npy; done
ls $T/gen/qt/*/*.glb > $T/l12.txt
$BL -b -t 4 -P $V/scripts/render.py -- --list $T/l12.txt --out_root $T/r12 --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -3
freewait 16000; mgpy $PR/trellis_tools.py yawsel --frames $T/r12 --pred $T/tok --out $T/yaw --nview 12 2>&1 | grep -E "YAWSEL_DONE|Error"
$PY $PR/yaw_apply.py --glb $T/gen/qt --sel $T/yaw/yawsel.json --out $T/yawg_a | grep -o "YAWAPPLY_DONE [0-9]*개"
nice -n 10 /home/oem/jhj/fair_eval/venv/bin/python $PR/g17_B.py --dir $T 2>&1 | tail -8
echo "=== G17_B_DONE $(date +%H:%M:%S)"
