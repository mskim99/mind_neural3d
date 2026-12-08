#!/bin/bash
# N-1 (12-08, 5090 GPU 0, 총괄 인계 · 사용자 확인 14:29): P-10 1번 test — seed 42(P-10) + 0 · 1 · 2 후보, fMRI 예측(Semantic sem_clip)과 CLIP 이미지 cos가 가장 큰 후보를 고름 (GT 안 봄, 학습 없음)
#  생성 = P-10 생성과 같은 인자(P-10 토큰 · prompt_text · steer, 얼린 TRELLIS), seed만 다름. 생성은 gpu_heavy.lock(평가 LPIPS와 같은 잠금)으로 겹치지 않게
#  ① qual: 정성 31개(qual31.txt) 먼저 → 후보 12방위 렌더 → 점수 · 고르기 → 후보마다 자기 yawsel(P-10 토큰) → R2 뷰 0 렌더(그림용)
#  ② all: 나머지 73개 → 104개 고른 세트 n1_sel = 고른 후보 + 그 후보의 yawsel → 8지표 + CLIP
# 사용: nohup bash .../run_n1.sh > /home/oem/jhj/MinD-3D++/logs/n1.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
T=$W/prism_n1; mkdir -p $T; PY=$W/venv/bin/python; P10=$W/prism_p10
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; BL=$W/tools/blender-4.2.3-linux-x64/blender; export FE_PY=$F/venv/bin/python FE_BLENDER=$BL TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
R12() { $BL -b -t 4 -P $V/scripts/render.py -- --list $1 --out_root $2 --res 512 --light 8000 --camera_dist 1.5 --fov 56 --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -3; }
echo "=== N-1 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
tr -d '\r' < $W/qual31.txt > $T/q31.txt; ls $P10/in/tokens | sed 's/\.npy$//' | sort > $T/all.txt; sort $T/q31.txt | comm -23 $T/all.txt - > $T/rest73.txt; wc -l $T/q31.txt $T/rest73.txt | head -2
phase() { local L=$1 TAG=$2
  for s in 0 1 2; do
    n=$(for u in $(cat $L); do [ -f $T/gen_s$s/$u/$u.glb ] && echo x; done | wc -l); [ $n -ge $(wc -l < $L) ] && continue
    wait_gpu_free n1_gen; freewait 24000
    echo "GEN|$TAG|seed $s|시작 $(date +%H:%M:%S)"
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P10/in/tokens --gen_names $L --slat_text $P10/in/in/prompt_text.json --slat_steer $P10/in/in/steer.json --text_model $TM --seed $s --save_occ 1 --out $T/gen_s$s > $T/gen_s${s}_$TAG.log 2>&1
    echo "GEN|$TAG|seed $s|$(for u in $(cat $L); do [ -f $T/gen_s$s/$u/$u.glb ] && echo x; done | wc -l) / $(wc -l < $L)|$(date +%H:%M:%S)"
  done
  for s in 0 1 2; do for u in $(cat $L); do echo $T/gen_s$s/$u/$u.glb; done > $T/l12_s${s}_$TAG.txt; R12 $T/l12_s${s}_$TAG.txt $T/r12_s$s; done
  $PY $PR/n1_score.py --comp $T/p10_components.npz --names $L --cand 42=$P10/yaw/render 0=$T/r12_s0 1=$T/r12_s1 2=$T/r12_s2 --out $T/score_$TAG.json | grep -E "N1_SCORE_DONE|Error"
  for s in 0 1 2; do mkdir -p $T/tok_$TAG; for u in $(cat $L); do ln -sfn $P10/in/tokens/$u.npy $T/tok_$TAG/$u.npy; done
    freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $T/r12_s$s --pred $T/tok_$TAG --out $T/ys_s${s}_$TAG --nview 12 | grep -E "YAWSEL_DONE|Error"; done
}
# ① 정성 31개
phase $T/q31.txt q31
for s in 0 1 2; do mkdir -p $T/q31sub_s$s; for u in $(cat $T/q31.txt); do mkdir -p $T/q31sub_s$s/$u; ln -sfn $T/gen_s$s/$u/$u.glb $T/q31sub_s$s/$u/$u.glb; done
  $PY $PR/yaw_apply.py --glb $T/q31sub_s$s --sel $T/ys_s${s}_q31/yawsel.json --out $T/q31yawg_s$s | grep -o "YAWAPPLY_DONE [0-9]*개"
  ls $T/q31yawg_s$s/*/*.glb > $T/l0_s$s.txt
  $BL -b -t 4 -P $V/scripts/render.py -- --list $T/l0_s$s.txt --out_root $T/q31r_s$s --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 2>&1 | grep -E "FAIL" | head -3; done
(cd $W && tar cf $T/n1_q31.tar prism_n1/score_q31.json prism_n1/q31r_s0 prism_n1/q31r_s1 prism_n1/q31r_s2 prism_n1/ys_s0_q31/yawsel.json prism_n1/ys_s1_q31/yawsel.json prism_n1/ys_s2_q31/yawsel.json)
echo "=== N1_Q31_DONE $(date +%H:%M:%S)"
# ② 나머지 73개 → 104개 고른 세트
phase $T/rest73.txt r73
$PY - $T $P10/yaw/yawsel.json <<'P'
import sys, json, os
T, Y42 = sys.argv[1:]; S = {**json.load(open(f'{T}/score_q31.json')), **json.load(open(f'{T}/score_r73.json'))}
YS = {'42': json.load(open(Y42))}
for s in '012': YS[s] = {**json.load(open(f'{T}/ys_s{s}_q31/yawsel.json')), **json.load(open(f'{T}/ys_s{s}_r73/yawsel.json'))}
sel, ys = {}, {}
for u, r in S.items():
    k = r['pick']; sel[u] = k; ys[u] = YS[k][u]
    src = f'/home/oem/jhj/MinD-3D++/prism_p10/in/gen/{u}/{u}.glb' if k == '42' else f'{T}/gen_s{k}/{u}/{u}.glb'
    os.makedirs(f'{T}/sel/{u}', exist_ok=True); d = f'{T}/sel/{u}/{u}.glb'
    if os.path.lexists(d): os.remove(d)
    os.symlink(src, d)
json.dump(sel, open(f'{T}/sel.json', 'w'), indent=0); json.dump(ys, open(f'{T}/yawsel_sel.json', 'w'), indent=0)
from collections import Counter; print('SEL', len(sel), dict(Counter(sel.values())))
P
$PY $PR/yaw_apply.py --glb $T/sel --sel $T/yawsel_sel.json --out $T/yawg_sel | grep -o "YAWAPPLY_DONE [0-9]*개"
E=n1_sel; wait_gpu_free $E
[ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $T/yawg_sel glb 0 > $F/logs/eval_$E.log 2>&1
mgpy $PR/d1_clip.py --out $T/clip --dirs n1_sel=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
cp $V/out/$E/values.txt $T/values_n1_sel.txt; cp $V/out/$E/dist_perobj.csv $T/dist_perobj_n1_sel.csv
echo "CV|n1_sel | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
(cd $W && tar cf $T/n1.tar prism_n1/*.json prism_n1/values_n1_sel.txt prism_n1/dist_perobj_n1_sel.csv prism_n1/clip) && (cd $V/out && tar rf $T/n1.tar $E/render_R2/*/0.png)
echo "=== N1_DONE $(date +%H:%M:%S)"
