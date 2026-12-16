#!/bin/bash
# A14 P1 (총괄 인계 12-16): val 123 ⓑ GT SLat 디코딩 렌더(방향 맞춤) + ⓒ GT 질감 메시 렌더(평가 R2 설정 6뷰) → 자극 ⓐ와 s₁ · s₂ 상관
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a14; L=$W/prism_a03/lat150; TR=$MG/repo/third_party/TRELLIS; F=/home/oem/jhj/fair_eval/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender; mkdir -p $A/p1
ts() { date '+%m-%d %H:%M:%S'; }
echo "=== A14 P1 시작 $(ts) | 코드 $(cat $A/code/COMMIT)"; wait_gpu_free a14_p1
$W/venv/bin/python - $W/data/fMRI-Shape/annotations/core_train_list.txt $W/data/shapenet_b $L/val_uids.txt $A/p1/gt_val.txt <<'P'
import sys, os
ann, B, V, O = sys.argv[1:5]; cat = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(ann) if l.strip()}
fs = [f'{B}/{cat[u]}/{u}/models/model_normalized.obj' for u in (l.strip() for l in open(V)) if u and os.path.exists(f'{B}/{cat[u]}/{u}/models/model_normalized.obj')]
open(O, 'w').write('\n'.join(fs) + '\n'); print('GT val 메시', len(fs))
P
for try in 1 2 3; do [ $(ls $A/p1/rc/*/5.png 2>/dev/null | wc -l) -ge $(wc -l < $A/p1/gt_val.txt) ] && break
  $BL -b -t 6 -P $F/scripts/render.py -- --list $A/p1/gt_val.txt --out_root $A/p1/rc --name shapenet --obj_up Y --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30,60:30,120:30,180:30,240:30,300:30 > $A/logs/p1_rc.log 2>&1; done
echo "RC|$(ls $A/p1/rc/*/5.png | wc -l) / $(wc -l < $A/p1/gt_val.txt)|$(ts)"
(cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $A/code/prism_fmri/a14_p1.py --trellis_repo $TR --lat $L --val $L/val_uids.txt --frames $W/data/shape_targets/frames --app_npz $W/prism_a9/app_target_global.npz --out $A/p1) 2>&1 | grep -aE "^\[|A14_P1B|Error|Traceback"
$W/venv/bin/python $A/code/prism_fmri/a14_p1_ana.py --b $A/p1/p1_b.json --cdir $A/p1/rc --app_npz $W/prism_a9/app_target_global.npz --ann $W/data/fMRI-Shape/annotations/core_train_list.txt --out $A/p1/p1_ana.json
echo "=== A14_P1_END $(ts)"
