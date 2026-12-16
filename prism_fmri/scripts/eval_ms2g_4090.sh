#!/bin/bash
# MS-2 ① 평가 (12-11): 생성 끝(MS2G_GEN_DONE) 기다린 뒤 — 바뀐 27개만 12뷰 렌더 → 자기 yawsel, 안 바뀐 77개는 기준(A-18 s3_b06 4090 평가 = P-10 yawsel)과 같은 yaw
#  → 104 방향 적용 → run_eval.sh 8지표 → CLIP 범주(이번 + 기준 chk104_s3_b06)
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval
source $PR/scripts/common.sh > /dev/null
export FE_PY=$FE/venv/bin/python FE_BLENDER=$J/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home FE_WORKERS=5 FE_THREADS=5 OMP_NUM_THREADS=5
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python; A=$W/prism_ms2g; G=$A/gen/ms2f; Y=$A/yaw; E=ms2g_s1; O=$V/out/$E
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
pickgpu() { local need=${1:-4000}; while true; do best=""; bf=0
    for g in 0 3; do [ -n "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] && continue
      f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '); [ "$f" -gt "$bf" ] && { bf=$f; best=$g; }; done
    [ -n "$best" ] && [ $bf -ge $need ] && { echo $best; return; }; sleep 120; done; }
until grep -q MS2G_GEN_DONE $A/logs/gen_b.log 2>/dev/null; do sleep 60; done
echo "=== MS-2 ① 평가 시작 $(date '+%m-%d %H:%M:%S')"
mkdir -p $Y; for u in $(cat $A/in/changed.txt); do ls $G/$u/*.glb; done > $Y/list.txt
for k in 1 2 3; do r=$(for d in $Y/render/*/; do [ -f $d/11.png ] && echo; done | wc -l); [ $r -ge $(wc -l < $Y/list.txt) ] && break; g=$(pickgpu 3000); echo "  렌더 $r → 채움(GPU $g)"
  CUDA_VISIBLE_DEVICES=$g $CPU $FE_BLENDER -b -t 5 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5; done
for k in 1 2 3 4 5 6; do g=$(pickgpu 3000); echo "  yawsel 시도 $k GPU $g $(date +%H:%M:%S)"
  (export CUDA_VISIBLE_DEVICES=$g; mgpy $PR/trellis_tools.py yawsel --trellis_repo $MG/repo/third_party/TRELLIS --frames $Y/render --pred $W/prism_p10/infer_test/sub-0001_keep/tokens --out $Y --nview 12 2>&1 | grep -E "YAWSEL_DONE|Error|없음" | tail -2)
  [ -f $Y/yawsel.json ] && break; sleep 300; done
python3 - $W/prism_p10/yaw/yawsel.json $Y/yawsel.json $A/in/changed.txt $A/yawsel_merged.json <<'PY'
import json, sys
b = json.load(open(sys.argv[1])); n = json.load(open(sys.argv[2])); ch = [l.strip() for l in open(sys.argv[3]) if l.strip()]
assert all(u in n for u in ch), [u for u in ch if u not in n]
m = dict(b); m.update({u: n[u] for u in ch}); json.dump(m, open(sys.argv[4], 'w')); print('YAW_MERGED', len(m), '바뀐 것', len(ch))
PY
$CPU $PY $PR/yaw_apply.py --glb $G --sel $A/yawsel_merged.json --out $A/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
for k in 1 2 3 4; do [ -f $O/values.txt ] && break; g=$(pickgpu 5000); echo "  평가 시도 $k GPU $g $(date +%H:%M:%S)"
  $CPU bash $V/run_eval.sh $E $A/yawg glb $g > $A/logs/eval_run.log 2>&1
  grep -q "^CD" $O/values.txt 2>/dev/null || { [ -f $O/values.txt ] && mv $O/values.txt $O/values_fail_$k.txt; sleep 300; }; done
g=$(pickgpu 3000); (export CUDA_VISIBLE_DEVICES=$g; mgpy $PR/d1_clip.py --out $A/clip --dirs ms2f=$O/render_R2 base=$V/out/chk104_s3_b06/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -2)
mkdir -p $A/out; cp $O/values.txt $A/out/values_ms2f.txt; cp $O/dist_perobj.csv $A/out/dist_perobj_ms2f.csv; cp $V/out/chk104_s3_b06/values.txt $A/out/values_base.txt; cp $V/out/chk104_s3_b06/dist_perobj.csv $A/out/dist_perobj_base.csv
echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $O/values.txt | tr -s ' \t\n' ' ')"
(cd $W && tar cf $A/ms2g_4090.tar prism_ms2g/out prism_ms2g/clip prism_ms2g/in prism_ms2g/yawsel_merged.json) && (cd $V/out && tar rf $A/ms2g_4090.tar $(for u in $(cat $A/in/changed.txt); do echo $E/render_R2/$u/0.png chk104_s3_b06/render_R2/$u/0.png; done))
echo "=== MS2G_EVAL_DONE $(date '+%m-%d %H:%M:%S')"
