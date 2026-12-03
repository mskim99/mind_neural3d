#!/bin/bash
# A-5 (12-03, 5090, 총괄 인계 · 사용자 확인 10:50): 외형 단어(무늬 · 재질 · 광택)가 category와 별개로 fMRI에서 읽히나 — 학습 · 생성 없음
#  준비: $W/prism_a5/frames/<synset>__<uid>/0..9.jpg (로컬 a5_frames.py, 1,404개 × 10프레임) · $W/prism_v9/v9_feat.npz (V-9 질감 특징)
#  ① CLIP 단어 판정 (a5_clip.py, CPU만) → ② 단어 표 (a5_read.py --labels_only) → ③ 읽기 8명 (a5_read.py, GPU 0 — G-6 생성과 같은 잠금 gpu_heavy.lock 안에서)
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a5.sh > /home/oem/jhj/MinD-3D++/logs/a5.log 2>&1 < /dev/null & disown
GPU=0 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
PY=$W/venv/bin/python; O=$W/prism_a5; mkdir -p $O/out
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
echo "=== A-5 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 프레임 $(ls $O/frames | wc -l)개"
[ -f $O/out/a5_clip.json ] || mgpy $PR/a5_clip.py --frames $O/frames --out $O/out 2>&1 | grep -aE "A5_CLIP_DONE|/1404|Error|Traceback"
[ -f $O/out/a5_clip.json ] || { echo "CLIP 판정 없음 — 멈춤"; exit 1; }
cd $W/run
A="--repo $W/MinD-3D --data_root $DR --ckpt $W/prism_full/ausvp/model_final.pt --clip $O/out/a5_clip.json --v9 $W/prism_v9/v9_feat.npz --out $O/out"
$PY $PR/a5_read.py $A --subs sub-0001 --labels_only 1 2>&1 | grep -vE "^\["
wait_gpu_free a5
echo "=== 읽기 $(date +%H:%M:%S) (잠금 기다림)"
flock $W/gpu_heavy.lock $PY $PR/a5_read.py $A --subs sub-0001,sub-0002,sub-0003,sub-0004,sub-0005,sub-0006,sub-0007,sub-0008
cd $W && tar cf $O/a5.tar prism_a5/out/a5_clip.json prism_a5/out/labels.json prism_a5/out/read.json
echo "=== A5_DONE $(date +%H:%M:%S)"
