#!/bin/bash
# APC-1 (12-11 총괄 인계, 사용자 확인 12:48): 현재 모델(Frozen + 3D Shape Embedding Guidance + Confidence = 피험자 1 G-20cs 규칙)로 AP(9번 test 104) · APAC(11번 220)
#  새 피험자 처리 = AB-3p 켬(피험자 1 갈래, FiLM 켬, 같은 문장 · α · β 0.6 · seed 42 · 얼린 TRELLIS) 그대로
#  확신(1등 − 2등 ≥ 0.028) 물체: 후보 K 4(seed 42 · 0 · 1 · 2, 1단계만) → 예측 category train 평균 Uni3D cos 최대 seed → 그 seed로 1단계 + 가이던스 s 0.01(앞 60 %), 외형 --app_seed 42
#    (G-20cs = G-20k 점유 + 외형 seed 42를 한 번에: --seed_map으로 1단계 seed, --app_seed 42로 외형 난수 되돌림)
#  나머지 물체: AB-3p 켬 GLB 그대로(같은 설정 — 2개 다시 만들어 같은지 확인)
#  평가: AB-3p와 같음 — AP = 자기 yawsel → 8지표 · CLIP, APAC = 자기 yawsel → CD · EMD · FPD. GPU 0만
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_apc1.sh > /home/oem/jhj/MinD-3D++/logs/apc1.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; DR=$W/data/fMRI-Shape
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
T=$W/prism_apc1; B=$W/prism_ab3p; GG=$W/prism_g20k/from4090/g.pt; GE=$W/prism_g19/in/gt_emb_train.npz; U3=$W/tools/Uni3D; mkdir -p $T/in $T/out
declare -A FS=([AP]=sub-0009 [APAC]=sub-0011) LS=([AP]=$DR/annotations/core_test_list.txt [APAC]=$DR/annotations/apac_sub0011_list.txt) NN=([AP]=104 [APAC]=220)
for f in $GG $GE $U3 ${LS[AP]} ${LS[APAC]}; do [ -e $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
echo "=== APC-1 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cd $PR && git log -1 --format=%h)"
TG=(--trellis_repo $MG/repo/third_party/TRELLIS)
gen() { for X in AP APAC; do D=$T/$X; I=$B/infer/${FS[$X]}_as01_keep; J=$B/json/$X; St=$T/in/$X; mkdir -p $D $St
    [ -f $D/split.json ] || $PY $PR/apc1_pick.py split $I/components.npz $D
    for s in 42 0 1 2; do freewait 20000; mgpy $PR/trellis_tools.py gen "${TG[@]}" --pred $I/tokens --gen_names $D/on.txt --ss_only 1 --seed $s --out $D/cand/seed$s > $D/cand_$s.log 2>&1
      echo "CAND|$X|seed $s|$(ls $D/cand/seed$s/*/occ.npy | wc -l) / $(wc -l < $D/on.txt)|$(date +%H:%M:%S)"; done
    [ -f $D/seed_map.json ] || $PY $PR/apc1_pick.py pick $U3 $GE $I/components.npz $D/cand/seed $W/data/shape_targets $D 2>&1 | grep -aE "APC1_PICK|Error|Traceback"
    [ -f $D/seed_map.json ] || { echo "고르기 실패 $X — 멈춤"; return 1; }
    freewait 20000
    mgpy $PR/trellis_tools.py gen "${TG[@]}" --pred $I/tokens --gen_names $D/on.txt --slat_text $J/prompt_text.json --steer_runs $J/runs.json --text_model microsoft/TRELLIS-text-base \
      --seed 42 --seed_map $D/seed_map.json --app_seed 42 --save_occ 1 --ss_g3d $D/guide_cmean.json --ss_g3d_g $GG --ss_g3d_s 0.01 --ss_g3d_frac 0.6 --out $D/raw > $D/gen_on.log 2>&1
    head -2 $D/off.txt > $D/chk.txt
    mgpy $PR/trellis_tools.py gen "${TG[@]}" --pred $I/tokens --gen_names $D/chk.txt --slat_text $J/prompt_text.json --steer_runs $J/runs.json --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --out $D/chk > $D/chk.log 2>&1
    mgpy - $D/chk $B/raw_${X}_keep $D/chk.txt <<'P'
import sys, glob, trimesh, numpy as np
for u in [l.strip() for l in open(sys.argv[3]) if l.strip()]:
    a = trimesh.load(glob.glob(f'{sys.argv[1]}/*/{u}/{u}.glb')[0], force='mesh'); b = trimesh.load(glob.glob(f'{sys.argv[2]}/*/{u}/{u}.glb')[0], force='mesh')
    print(f'CHK|{u}|꼭짓점 {len(a.vertices)} vs {len(b.vertices)}|범위 차 최대 {np.abs(a.bounds - b.bounds).max():.4f}', flush=True)
P
    TAG=$(ls $D/raw | head -1); mkdir -p $St/gen
    for u in $(cat $D/on.txt); do ln -sfn $D/raw/$TAG/$u $St/gen/$u; done
    for u in $(cat $D/off.txt); do ln -sfn $B/raw_${X}_keep/$TAG/$u $St/gen/$u; done
    ln -sfn $I/tokens $St/tokens; cp $J/prompt_text.json $J/runs.json $D/split.json $D/pick.json $St/
    (cd $St/gen && sha256sum */*.glb > $St/glb.sha256); echo "GEN|$X|$(ls $St/gen/*/*.glb | wc -l) / ${NN[$X]} (새로 $(ls $D/raw/$TAG/*/*.glb | wc -l))|$(date +%H:%M:%S)"; done; }
gen &
rdy() { [ $(ls $1/gen/*/*.glb 2>/dev/null | wc -l) -ge $2 ] && ls $1/*.sha256 >/dev/null 2>&1; }
until rdy $T/in/AP 104; do sleep 60; done; evalset $T $T/in/AP apc1_AP own
St=$T/in/APAC; E=apc1_APAC; until rdy $St 220; do sleep 60; done
Y=$T/yaw_APAC; mkdir -p $Y
if [ ! -f $Y/yawsel.json ]; then wait_gpu_free $E; ls $St/gen/*/*.glb > $Y/list.txt
  $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
  freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $St/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
[ -f $Y/yawsel.json ] || { echo "yawsel 없음 $E — 멈춤"; exit 1; }
[ $(ls $T/yawg_APAC/*/*.glb 2>/dev/null | wc -l) -ge 220 ] || $PY $PR/yaw_apply.py --glb $St/gen --sel $Y/yawsel.json --out $T/yawg_APAC | grep -o "YAWAPPLY_DONE [0-9]*개"
[ -f $V/out/$E/values.txt ] || bash $SD/shape_eval_list.sh $E $T/yawg_APAC ${LS[APAC]}
cp $V/out/$E/values.txt $T/out/values_APAC.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_APAC.csv 2>/dev/null; cp $Y/yawsel.json $T/out/yawsel_APAC.json
echo "CV|$E | $(grep -E '^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
wait
(cd $W && tar cf $T/apc1.tar prism_apc1/out prism_apc1/clip prism_apc1/AP/split.json prism_apc1/AP/pick.json prism_apc1/APAC/split.json prism_apc1/APAC/pick.json)
echo "=== APC1_DONE $(date '+%m-%d %H:%M:%S')"
