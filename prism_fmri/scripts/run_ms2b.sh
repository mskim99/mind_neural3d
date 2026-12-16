#!/bin/bash
# MS-2 ①b (12-11 총괄 인계, 사용자 확인 12:48): 피험자 2 · 3 · 5 · 6 · 7 · 8 Frozen(A-18 s3_b06 · G-22 설정)에서 범주 결정만 ⓪ (b) 합침 1위로 교체 — 4090 피험자 1 ①과 같은 처리
#  기준: 3 · 5 = G-22(5090) 그대로, 2 · 6 · 7 · 8 = 같은 설정 104 새로 생성(P-10 토큰 · prompt_text · runs_s3_b06, seed 42, 가이던스 없음) → 자기 yawsel → 8지표 · CLIP
#  이번: 바뀐 물체만 생성(+ 안 바뀐 2개 확인 생성) → 나머지는 기준 GLB. 방향 = 바뀐 물체 자기 yawsel, 안 바뀐 물체 기준 yawsel → 8지표 · CLIP. GPU 0만
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_ms2b.sh > /home/oem/jhj/MinD-3D++/logs/ms2b.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
T=$W/prism_ms2b; MJ=$T/ms2.json; SUBS="2 3 5 6 7 8"; mkdir -p $T/set $T/out $T/clip
[ -f $MJ ] || { echo "없음 $MJ — 멈춤"; exit 1; }
TG=(--trellis_repo $MG/repo/third_party/TRELLIS --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1)
I() { echo $W/prism_g20k/in/sub-000$1; }
BS() { case $1 in 3|5) echo $W/prism_g22/sub-000$1/set;; *) echo $T/set/base_s$1;; esac; }
BY() { case $1 in 3|5) echo $W/prism_g22/sub-000$1/out/yawsel_set.json;; *) echo $T/out/yawsel_base_s$1.json;; esac; }
echo "=== MS-2 ①b 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cd $PR && git log -1 --format=%h)"
for n in $SUBS; do D=$T/s$n; mkdir -p $D; RUNS=$(ls $(I $n)/runs*.json | head -1)
  $PY $PR/ms2b_prep.py $MJ sub-000$n $(I $n)/components.npz $RUNS $(I $n)/prompt_text.json $D || { echo "준비 실패 $n — 멈춤"; exit 1; }
  comm -23 <(ls $(I $n)/tokens | sed 's/\.npy$//' | sort) <(sort $D/changed.txt) | head -2 > $D/recheck.txt; cat $D/changed.txt $D/recheck.txt > $D/gen_names.txt; done
gen() {
  for n in 2 6 7 8; do D=$T/s$n; S=$(BS $n); mkdir -p $S; [ -f $S/glb.sha256 ] && continue; ls $(I $n)/tokens | sed 's/\.npy$//' > $D/names_base.txt; freewait 20000
    mgpy $PR/trellis_tools.py gen "${TG[@]}" --pred $(I $n)/tokens --gen_names $D/names_base.txt --slat_text $(I $n)/prompt_text.json --steer_runs $(ls $(I $n)/runs*.json | head -1) --out $D/raw_base > $D/gen_base.log 2>&1
    ln -sfn $D/raw_base/s3_b06 $S/gen; ln -sfn $(I $n)/tokens $S/tokens; (cd $S/gen && sha256sum */*.glb > $S/glb.sha256)
    echo "GEN|base s$n|$(ls $S/gen/*/*.glb | wc -l) / 104|$(date +%H:%M:%S)"; done
  for n in $SUBS; do D=$T/s$n; B=$(BS $n); S=$T/set/new_s$n; [ -f $S/glb.sha256 ] && continue; freewait 20000
    mgpy $PR/trellis_tools.py gen "${TG[@]}" --pred $(I $n)/tokens --gen_names $D/gen_names.txt --slat_text $D/prompt_text.json --steer_runs $D/runs_ms2f.json --out $D/raw_new > $D/gen_new.log 2>&1
    for u in $(cat $D/recheck.txt); do python3 -c "import numpy as np,sys; a=np.load(sys.argv[1]); b=np.load(sys.argv[2]); print('RECHECK s$n', sys.argv[3][:8], 'occ 같음' if a.shape==b.shape and (a==b).all() else f'occ 다름 {(a!=b).sum()}/{a.size}')" $D/raw_new/ms2f/$u/occ.npy $B/gen/$u/occ.npy $u; done
    mkdir -p $S/gen; for u in $(ls $(I $n)/tokens | sed 's/\.npy$//'); do if grep -qx $u $D/changed.txt; then ln -sfn $D/raw_new/ms2f/$u $S/gen/$u; else ln -sfn $(readlink -f $B/gen)/$u $S/gen/$u; fi; done
    ln -sfn $(I $n)/tokens $S/tokens; (cd $S/gen && sha256sum */*.glb > $S/glb.sha256)
    echo "GEN|new s$n|$(ls $S/gen/*/*.glb | wc -l) / 104 (새로 $(wc -l < $D/changed.txt))|$(date +%H:%M:%S)"; done; }
gen &
rdy() { [ $(ls $1/gen/*/*.glb 2>/dev/null | wc -l) -ge 104 ] && [ -f $1/glb.sha256 ]; }
for n in 2 6 7 8; do until rdy $(BS $n); do sleep 60; done; evalset $T $(BS $n) ms2b_base_s$n own; done
for n in $SUBS; do D=$T/s$n; S=$T/set/new_s$n; E=ms2b_new_s$n; Y=$T/yaw_new_s$n; until rdy $S; do sleep 60; done; mkdir -p $Y
  if [ ! -f $Y/yawsel.json ]; then wait_gpu_free $E; for u in $(cat $D/changed.txt); do ls $S/gen/$u/*.glb; done > $Y/list.txt
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $S/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
  [ -f $Y/yawsel.json ] || { echo "yawsel 없음 $E — 건너뜀"; continue; }
  python3 - $(BY $n) $Y/yawsel.json $D/changed.txt $T/out/yawsel_new_s$n.json <<'P'
import json, sys
b = json.load(open(sys.argv[1])); m = json.load(open(sys.argv[2])); ch = [l.strip() for l in open(sys.argv[3]) if l.strip()]
assert all(u in m for u in ch); o = dict(b); o.update({u: m[u] for u in ch}); json.dump(o, open(sys.argv[4], 'w')); print('YAW_MERGED', len(o), '바뀐 것', len(ch))
P
  [ $(ls $T/yawg_new_s$n/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $PY $PR/yaw_apply.py --glb $S/gen --sel $T/out/yawsel_new_s$n.json --out $T/yawg_new_s$n | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $T/yawg_new_s$n glb 0 > $F/logs/eval_$E.log 2>&1
  mgpy $PR/d1_clip.py --out $T/clip --dirs new_s$n=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
  cp $V/out/$E/values.txt $T/out/values_new_s$n.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_new_s$n.csv
  echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; done
wait
(cd $W && tar cf $T/ms2b.tar prism_ms2b/out prism_ms2b/clip $(ls prism_ms2b/s*/changes.json prism_ms2b/s*/changed.txt) $(for n in 3 5; do echo prism_g22/sub-000$n/out prism_g22/sub-000$n/clip; done))
(cd $V/out && tar rf $T/ms2b.tar $(for n in $SUBS; do for u in $(cat $T/s$n/changed.txt); do echo ms2b_new_s$n/render_R2/$u/0.png; done; done))
echo "=== MS2B_DONE $(date '+%m-%d %H:%M:%S')"
