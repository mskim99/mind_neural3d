#!/bin/bash
# G-20cs 4090 몫 (12-10, 5090 세션 전달 · 사용자 확인 05:31): 피험자 2 · 5 · 7 test 104 — 5090 run_g20cs_sub.sh(0ef096d)와 같은 정의 · 같은 생성 명령
#  확신(P-10 Semantic cls_score 1등 − 2등 ≥ 0.028) 물체 = G-20s(G-20k 최종 1단계 점유 그대로 --occ_in + 외형 seed 42 --app_seed 42), 나머지 = 기존 β 0.6(seed 42, 가이던스 없음)
#  입력 = 4090 prism_g20k/s<N>/ (tokens · components · gen/s3_b06/<uid>/occ.npy · in/prompt_text.json · in/runs_s3_b06.json)
#  MODE=gen: 생성만(GPU별 잠금) → s<N>/GEN_DONE / MODE=eval: GEN_DONE 기다려 yawsel(자기 토큰) → 8지표 → CLIP → 밝기
# 사용: MODE=gen|eval GPU=<0|3> SUBS="2 7" nohup bash run_g20cs_4090.sh > <로그> 2>&1 &
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; K=$W/prism_g20k; C=$W/prism_g20cs; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval
source $PR/scripts/common.sh > /dev/null; export CUDA_VISIBLE_DEVICES=$GPU
[ -z "$(others_on_gpu)" ] || { echo "GPU $GPU에 다른 사람 — 멈춤"; exit 1; }
export FE_PY=$FE/venv/bin/python FE_BLENDER=$J/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home FE_WORKERS=5 FE_THREADS=5 OMP_NUM_THREADS=5
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
echo "=== G-20cs $MODE 피험자 $SUBS GPU $GPU 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
for n in $SUBS; do D=$K/s$n; I=$D/infer/sub-000${n}_keep; T=$C/sub-000$n; S=$T/set; mkdir -p $S $T/occ_in $T/out $T/clip
  if [ $MODE = gen ]; then [ -f $T/GEN_DONE ] && continue
    for d in $D/gen/s3_b06/*/; do u=$(basename $d); [ -f $T/occ_in/$u.npy ] || cp $d/occ.npy $T/occ_in/$u.npy; done
    $PY - $I/components.npz $T 0.028 <<'P'
import sys, numpy as np
c = np.load(sys.argv[1], allow_pickle=True); sc = c['cls_score'].astype(np.float64); s2 = np.sort(sc, 1); m = s2[:, -1] - s2[:, -2]; t = float(sys.argv[3])
nm = [str(x).split('/')[-1] for x in c['name']]; on = [u for u, v in zip(nm, m) if v >= t]; off = [u for u, v in zip(nm, m) if v < t]
open(f'{sys.argv[2]}/on.txt', 'w').write('\n'.join(on) + '\n'); open(f'{sys.argv[2]}/off.txt', 'w').write('\n'.join(off) + '\n')
acc = (c['cls_pred'] == c['cls']); ia = {u: a for u, a in zip(nm, acc)}
print('SPLIT', len(on), len(off), '| Semantic 정확도 확신', round(float(np.mean([ia[u] for u in on])), 3) if on else None, '· 나머지', round(float(np.mean([ia[u] for u in off])), 3) if off else None, flush=True)
P
    export GEN_LOCK=$C/gen_gpu$GPU.lock
    G=(--trellis_repo $MG/repo/third_party/TRELLIS --pred $I/tokens --slat_text $D/in/prompt_text.json --steer_runs $D/in/runs_s3_b06.json --text_model microsoft/TRELLIS-text-base --seed 42 --out $T/raw)
    [ -s $T/on.txt ] && mgpy $PR/trellis_tools.py gen "${G[@]}" --gen_names $T/on.txt --occ_in $T/occ_in --app_seed 42 2>&1 | grep -aE "GEN_DONE|Error|Traceback"
    [ -s $T/off.txt ] && mgpy $PR/trellis_tools.py gen "${G[@]}" --gen_names $T/off.txt 2>&1 | grep -aE "GEN_DONE|Error|Traceback"
    c=$(ls $T/raw/s3_b06/*/*.glb 2>/dev/null | wc -l); (cd $T/raw/s3_b06 && sha256sum */*.glb > glb.sha256)
    echo "GEN|sub $n|$c / 104|$(date +%H:%M:%S)"; [ $c -ge 104 ] && touch $T/GEN_DONE
  else
    until [ -f $T/GEN_DONE ]; do sleep 60; done; [ -f $T/out/EVAL_DONE ] && continue
    E=g20cs_s$n; G=$T/raw/s3_b06; Y=$T/yaw; mkdir -p $Y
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
    echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $T/out/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; touch $T/out/EVAL_DONE
  fi
done
echo "=== G20CS_4090_${MODE}_GPU${GPU}_DONE $(date +%H:%M:%S)"
