#!/bin/bash
# G-20 정성 β 0.6 (사용자 16:02 "임시로 β 0.6"): qual26 완성 생성 — 밝기 쌍 ① β 1 → 0.6만 바꿈(세밀함 갈래 그대로)
#  GPU 0: 기준 seed 42 s 0 → ⓚ K4(고른 seed + s 0.01) 차례로. GPU 3의 β 1 ⓚ는 그대로 끝냄(참고)
W=~/neuro3d_work/jhj/MinD-3D++; G=$W/prism_g20; F=$G/full26; PR=$W/mind_neural3d/prism_fmri; MG=~/neuro3d_work/jhj/meshgen_tools; source $PR/scripts/common.sh > /dev/null
python3 - <<PY
import json
d = json.load(open("$W/from5090/prism_g17/gen_in/runs.json"))
for t in d.values():
    for u in t.values():
        for b in u['branches']:
            if 'light-colored' in b['plus']: assert b['alpha'] == 1.0; b['alpha'] = 0.6
json.dump(d, open("$F/runs_b06.json", 'w'))
PY
export CUDA_VISIBLE_DEVICES=0 GEN_LOCK=$F/gen_b06.lock
gen() { (cd $MG && source mg_guard.sh > /dev/null && HF_HUB_OFFLINE=1 python $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $W/prism_g18/infer_train/sub-0001_keep/tokens --slat_text $W/from5090/prism_g17/gen_in/prompt_text.json --steer_runs $F/runs_b06.json --text_model microsoft/TRELLIS-text-base --save_occ 1 "$@" 2>&1 | grep -aE "GEN_DONE|Error|Traceback"); }
gen --gen_names $W/prism_g19/qual26_uid.txt --seed 42 --out $F/b06_base; echo B06_BASE_DONE $(date +%H:%M:%S)
for f in $F/k_seed*.txt; do s=$(basename $f .txt | sed 's/k_seed//')
  gen --gen_names $f --seed $s --ss_g3d $G/k/guide_cmean.json --ss_g3d_g $W/prism_g19/g/g.pt --ss_g3d_s 0.01 --ss_g3d_frac 0.6 --out $F/b06_k_seed$s; done
echo G20_B06_DONE $(date +%H:%M:%S)
