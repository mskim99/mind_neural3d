#!/bin/bash
# G-25 (12-10 총괄 인계, 사용자 확인 22:05): 상위 3개 범주 확률 가중 목표로 형상 모듈(후보 고르기 + s 0.01 앞 60 % 당기기), 피험자 3 · 5 → 1, test 104
#  후보 = G-20k 1단계 후보 그대로(prism_g20k[/s<N>]/cand/seed{42,0,1,2}), 고르기 · 목표 = g25_pick.py, 외형 seed 42(--app_seed 42) · β 0.6(G-20cs와 같음)
#  TASKS = "pick:3 gen:3 eval:3 ..." 순서대로. gen:1a / gen:1b = 피험자 1을 반씩(두 GPU). gen 끝 GLB 104면 GEN_DONE, eval은 GEN_DONE 기다림
# 사용: GPU=<0|3> TASKS="..." nohup bash run_g25_4090.sh > <로그> 2>&1 &
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; K=$W/prism_g20k; C=$W/prism_g25; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval
source $PR/scripts/common.sh > /dev/null; export CUDA_VISIBLE_DEVICES=$GPU
[ -z "$(others_on_gpu)" ] || { echo "GPU $GPU에 다른 사람 — 멈춤"; exit 1; }
export FE_PY=$FE/venv/bin/python FE_BLENDER=$J/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home FE_WORKERS=5 FE_THREADS=5 OMP_NUM_THREADS=5
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
comp() { [ $1 = 1 ] && echo $W/prism_p10/infer_test/sub-0001_keep/components.npz || echo $K/s$1/infer/sub-000$1_keep/components.npz; }
echo "=== G-25 GPU $GPU 할 일 $TASKS 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for t in $TASKS; do m=${t%%:*}; a=${t#*:}; n=${a:0:1}; h=${a:1}; T=$C/sub-000$n; mkdir -p $T/out $T/clip
  if [ $n = 1 ]; then D=$K; I=$W/prism_p10/infer_test/sub-0001_keep; TXT=$W/prism_p10/in/prompt_text.json; RUNS=$W/prism_a18/in/runs_s3_b06_0.6.json
  else D=$K/s$n; I=$D/infer/sub-000${n}_keep; TXT=$D/in/prompt_text.json; RUNS=$D/in/runs_s3_b06.json; fi
  case $m in
  pick) [ -f $T/pick.json ] && continue; O=""; for o in 1 2 3 5 6 7 8; do [ $o = $n ] || O="$O $(comp $o)"; done
    $CPU $PY $PR/g25_pick.py $W/from5090/tools/Uni3D $W/prism_g19/gt_emb_train.npz $(comp $n) $D/cand/seed $W/data/shape_targets $T $O 2>&1 | grep -aE "G25_T|G25_PICK|Error|Traceback"
    $PY -c "import json;u=list(json.load(open('$T/seed_map.json')));open('$T/all.txt','w').write('\n'.join(u)+'\n');open('$T/half_a.txt','w').write('\n'.join(u[:52])+'\n');open('$T/half_b.txt','w').write('\n'.join(u[52:][::-1])+'\n')";;
  gen) [ -f $T/GEN_DONE ] && continue; L=$T/all.txt; [ -n "$h" ] && L=$T/half_$h.txt
    export GEN_LOCK=$C/gen_gpu$GPU.lock
    mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $I/tokens --gen_names $L --slat_text $TXT --steer_runs $RUNS --text_model microsoft/TRELLIS-text-base \
      --seed 42 --seed_map $T/seed_map.json --app_seed 42 --save_occ 1 --ss_g3d $T/guide_g25.json --ss_g3d_g $W/prism_g19/g/g.pt --ss_g3d_s 0.01 --ss_g3d_frac 0.6 --out $T/raw 2>&1 | grep -aE "GEN_DONE|빈 형상|Error|Traceback"
    c=$(ls $T/raw/s3_b06/*/*.glb 2>/dev/null | wc -l); echo "GEN|sub $n$h|$c / 104|$(date +%H:%M:%S)"
    if [ $c -ge 104 ] && [ ! -f $T/GEN_DONE ]; then (cd $T/raw/s3_b06 && sha256sum */*.glb > glb.sha256); touch $T/GEN_DONE; fi;;
  eval) until [ -f $T/GEN_DONE ]; do sleep 60; done; [ -f $T/out/EVAL_DONE ] && continue
    E=g25_s$n; G=$T/raw/s3_b06; Y=$T/yaw; mkdir -p $Y
    bad=$(cd $G && sha256sum -c --quiet glb.sha256 2>&1 | wc -l); echo "SET|$E|GLB $(ls $G/*/*.glb | wc -l)|sha 불일치 $bad|$(date +%H:%M:%S)"; [ $bad -eq 0 ] || continue
    if [ ! -f $Y/yawsel.json ]; then ls $G/*/*.glb > $Y/list.txt
      $CPU $FE_BLENDER -b -t 5 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
        --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
      mgpy $PR/trellis_tools.py yawsel --trellis_repo $MG/repo/third_party/TRELLIS --frames $Y/render --pred $I/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
    [ -f $Y/yawsel.json ] || { echo "SET|$E|yawsel 없음 — 건너뜀"; continue; }
    [ $(ls $T/yawg/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $CPU $PY $PR/yaw_apply.py --glb $G --sel $Y/yawsel.json --out $T/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
    [ -f $V/out/$E/values.txt ] || $CPU bash $V/run_eval.sh $E $T/yawg glb $GPU > $T/out/eval.log 2>&1
    mgpy $PR/d1_clip.py --out $T/clip --dirs s3_b06=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    cp $V/out/$E/values.txt $T/out/values.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj.csv; $CPU $PY $PR/scripts/a17_lstat.py $V/out/$E/render_R2 --json $T/out/L.json
    echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $T/out/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; touch $T/out/EVAL_DONE;;
  esac
done
echo "=== G25_GPU${GPU}_DONE $(date +%H:%M:%S)"
