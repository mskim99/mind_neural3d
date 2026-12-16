#!/bin/bash
# AB-3p 4090 (12-11 00:4x 총괄: 사용자가 00:13 5090에 지시한 AB-3p의 생성 · 평가를 4090 GPU 0 · 3으로. 설정 = run_ab3p.sh(5090)와 같음, 켬 · 끔 평가 둘 다 4090)
#  P-10 모델(4090 원본 prism_p10/run/model_final.pt) + 기준 설정 a18_s3_b06(형상 모듈 없음 · 세밀함 조향 · 밝기 β 0.6 · seed 42 · 얼린 TRELLIS)
#  AP = 9번 fMRI(test 104) · APAC = 11번 fMRI(220), 둘 다 1번 갈래(--subs sub-0001 --fmri_sub). 세트 keep(Perceptive 켬) · noP(FiLM 끔), 문장 · 조향은 keep 추론에서 두 세트 같게
#  확인 ⓪: 4090 1번 test keep(prism_p10/infer_test) 성분으로 같은 절차 → 기준 문장(prism_p10/in/prompt_text.json) · 조향(prism_a18/in/runs_s3_b06_0.6.json)과 같아야 넘어감
#  생성: GPU 0 = AP_keep → APAC_keep, GPU 3 = AP_noP → APAC_noP (세트마다 다른 사람 확인)
#  평가: AP = 자기 토큰 12방위 yawsel → yaw_apply → run_eval(8지표) → d1_clip → a17_lstat (eval_g20k_4090.sh와 같음) / APAC = 자기 yawsel → 형태 지표(CD · EMD · FPD, shape_eval_list.sh와 같은 계산)
#  CPU 우리 몫(taskset 5-9,15-19 · nice 10 · ionice), Blender -t 4 · 5
# 사용: nohup bash run_ab3p_4090.sh > $W/prism_ab3p/logs/run.log 2>&1 < /dev/null & disown
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval; DR=$W/data/fMRI-Shape
source $PR/scripts/common.sh > /dev/null
export FE_PY=$FE/venv/bin/python FE_BLENDER=$J/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home FE_WORKERS=5 FE_THREADS=5 OMP_NUM_THREADS=5
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
T=$W/prism_ab3p; CK=$W/prism_p10/run/model_final.pt; mkdir -p $T/in $T/infer $T/json $T/out $T/clip $T/logs
declare -A FS=([AP]=sub-0009 [APAC]=sub-0011) LS=([AP]=$DR/annotations/core_test_list.txt [APAC]=$DR/annotations/apac_sub0011_list.txt) NN=([AP]=104 [APAC]=220)
for f in $CK ${LS[AP]} ${LS[APAC]} $W/prism_p10/in/prompt_text.json $W/prism_a18/in/runs_s3_b06_0.6.json $W/prism_p10/infer_test/sub-0001_keep/components.npz; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
echo "=== AB-3p(4090) 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | ckpt $(sha256sum < $CK | cut -c1-8)"
mkjson() { mkdir -p $2; $PY $PR/text_prompts.py --comp $1 --out $2/prompt_text.json | cut -c1-100
  $PY $PR/f1_steer_json.py --comp $1 --base $2/prompt_text.json --out $2/steer.json; $PY $PR/a18_prep.py $2 $2/runs.json s3_b06=0.6 > /dev/null; }
# ⓪ 절차 확인 (4090 1번 test 성분 → 기준 문장 · 조향)
mkjson $W/prism_p10/infer_test/sub-0001_keep/components.npz $T/json/chk
$PY - <<PY || { echo "절차 확인 실패 — 멈춤"; exit 1; }
import json
a = json.load(open('$T/json/chk/prompt_text.json')); b = json.load(open('$W/prism_p10/in/prompt_text.json'))
ra = json.load(open('$T/json/chk/runs.json'))['s3_b06']; rb = json.load(open('$W/prism_a18/in/runs_s3_b06_0.6.json'))['s3_b06']
diff = [k for k in b if a.get(k) != b[k]]; da = max(abs(ra[k]['branches'][0]['alpha'] - rb[k]['branches'][0]['alpha']) for k in rb)
bad = sum(ra[k]['branches'][i][s] != rb[k]['branches'][i][s] for k in rb for i in (0, 1) for s in ('plus', 'minus', 'alpha'))
print(f'CHECK|문장 다름 {len(diff)}/{len(b)} | 조향 항목 다름 {bad} | α 최대 차 {da:.4f}')
raise SystemExit(0 if not diff and bad == 0 else 1)
PY
# ① 추론 (GPU 0, 가벼움)
export CUDA_VISIBLE_DEVICES=0; [ -z "$(others_on_gpu)" ] || { echo "GPU 0에 다른 사람 — 멈춤"; exit 1; }
inf() { (cd $W/MinD-3D && $CPU $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-0001 --perceptive keep --out $T/infer "$@") 2>&1 | grep -aE "film|범주 정확도|Error|Traceback"; }
for X in AP APAC; do S=${FS[$X]}; d=$T/infer/${S}_as01_keep
  [ -f $d/components.npz ] || inf --fmri_sub $S --list ${LS[$X]}
  [ -f ${d}_filmoff/components.npz ] || inf --fmri_sub $S --list ${LS[$X]} --film_off 1
  echo "INFER|$X|keep $(ls $d/tokens | wc -l) · filmoff $(ls ${d}_filmoff/tokens | wc -l) / ${NN[$X]}|$(date +%H:%M:%S)"
  [ $(ls $d/tokens | wc -l) -eq ${NN[$X]} ] && [ $(ls ${d}_filmoff/tokens | wc -l) -eq ${NN[$X]} ] || { echo "추론 개수 다름 — 멈춤"; exit 1; }
  mkjson $d/components.npz $T/json/$X; done
# ② 생성 — 줄 두 개
gen1() {   # $1 = GPU, $2 = AP|APAC, $3 = keep|noP
  local g=$1 X=$2 c=$3 St=$T/in/$2_$3 d=$T/infer/${FS[$2]}_as01_keep; [ $c = noP ] && d=${d}_filmoff
  [ -f $St/glb.sha256 ] && return 0
  until [ -z "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ]; do echo "GPU $g 다른 사람 — 기다림 ${X}_$c $(date +%H:%M)"; sleep 300; done
  mkdir -p $St; cp $T/json/$X/prompt_text.json $T/json/$X/runs.json $St/; ls $d/tokens | sed 's/\.npy$//' > $St/names.txt; ln -sfn $d/tokens $St/tokens
  echo "GEN|${X}_$c|GPU $g|시작|$(date +%H:%M:%S)"
  (export CUDA_VISIBLE_DEVICES=$g GEN_LOCK=$T/gen_gpu$g.lock STEER_NORM_LOG=$T/logs/steer_gpu$g.jsonl
   mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $d/tokens --gen_names $St/names.txt --slat_text $St/prompt_text.json --steer_runs $St/runs.json \
     --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --out $T/raw_${X}_$c > $St/gen.log 2>&1)
  ln -sfn $T/raw_${X}_$c/s3_b06 $St/gen; n=$(ls $St/gen/*/*.glb 2>/dev/null | wc -l)
  [ $n -ge ${NN[$X]} ] && (cd $St/gen && sha256sum */*.glb > $St/glb.sha256); echo "GEN|${X}_$c|$n / ${NN[$X]}|$(date +%H:%M:%S)"; }
( gen1 0 AP keep; gen1 0 APAC keep ) & ( gen1 3 AP noP; gen1 3 APAC noP ) &
# ③ 평가 (세트가 끝나는 대로, 차례로)
yawsel() {   # $1 = 세트 폴더, $2 = 방향 폴더, $3 = GPU
  [ -f $2/yawsel.json ] && return 0; mkdir -p $2; ls $1/gen/*/*.glb > $2/list.txt
  $CPU $FE_BLENDER -b -t 5 -P $V/scripts/render.py -- --list $2/list.txt --out_root $2/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
  (export CUDA_VISIBLE_DEVICES=$3; mgpy $PR/trellis_tools.py yawsel --frames $2/render --pred $1/tokens --out $2 --nview 12 | grep -E "YAWSEL_DONE|Error|없음"); }
for X in AP APAC; do for c in keep noP; do St=$T/in/${X}_$c; E=ab3p4090_${X}_$c; Y=$T/yaw_${X}_$c; g=0; [ $c = noP ] && g=3
  until [ -f $St/glb.sha256 ]; do sleep 60; done
  yawsel $St $Y $g; [ -f $Y/yawsel.json ] || { echo "yawsel 없음 $E — 건너뜀"; continue; }
  [ $(ls $T/yawg_${X}_$c/*/*.glb 2>/dev/null | wc -l) -ge ${NN[$X]} ] || $CPU $PY $PR/yaw_apply.py --glb $St/gen --sel $Y/yawsel.json --out $T/yawg_${X}_$c | grep -o "YAWAPPLY_DONE [0-9]*개"
  cp $Y/yawsel.json $T/out/yawsel_${X}_$c.json
  if [ $X = AP ]; then
    [ -f $V/out/$E/values.txt ] || $CPU bash $V/run_eval.sh $E $T/yawg_${X}_$c glb $g > $T/logs/eval_${X}_$c.log 2>&1
    mgpy $PR/d1_clip.py --out $T/clip --dirs ${X}_$c=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    $CPU $PY $PR/scripts/a17_lstat.py $V/out/$E/render_R2 --json $T/out/L_${X}_$c.json > /dev/null
    echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  else   # 형태 지표만 — shape_eval_list.sh와 같은 계산(4090 경로)
    O=$V/out/$E; mkdir -p $O/logs; F="+x,+y,+z"
    if [ ! -f $O/values.txt ]; then
      awk -F/ -v d="$T/yawg_${X}_$c" 'NF{u=$2; sub(/\r$/,"",u); print u"\t"d"/"u"/"u".glb"}' ${LS[$X]} > $O/pairs.tsv; echo "$F" > $O/frame.txt
      (cd $V/scripts && CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY -I dist.py --pairs $O/pairs.tsv --root $V --frame="$F" --out $O --workers 5 > $O/logs/dist.log 2>&1)
      CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY $V/scripts/fpd.py --pairs $O/pairs.tsv --root $V --frame="$F" --out $O/fpd.json > $O/logs/fpd.log 2>&1
      $FE_PY $V/scripts/collect.py --out $O > $O/values.txt; fi
    echo "CV|$E | 물체 $(wc -l < $O/pairs.tsv) | $(grep -E '^(CD|EMD|FPD)\s' $O/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  fi
  cp $V/out/$E/values.txt $T/out/values_${X}_$c.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_${X}_$c.csv 2>/dev/null; echo "=== SET_DONE ${X}_$c $(date +%H:%M:%S)"
done; done
wait
(cd $W && tar cf $T/ab3p_4090.tar prism_ab3p/out prism_ab3p/clip prism_ab3p/json $(ls prism_ab3p/infer/*/components.npz)) && (cd $V/out && for c in keep noP; do tar rf $T/ab3p_4090.tar ab3p4090_AP_$c/render_R2/*/0.png; done)
echo "=== AB3P_4090_DONE $(date '+%m-%d %H:%M:%S')"
