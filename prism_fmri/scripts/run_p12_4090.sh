#!/bin/bash
# P-12 (12-11 총괄 인계, 사용자 확인 01:12): 새 피험자 무적응 기본값 — AB-3p(머리 1 × P 1 · 항등) 뒤에 세 세트 이어 붙임
#  ㉠ A = 머리 1 · P 7명 FiLM 평균 / ㉡ B = 머리 7명 평균 · P 항등 / ㉢ C = 머리 7명 평균 · P 7명 평균 (p12_infer.py)
#  ⓪ 끝(4번 48개): P 평균으로 바꾼 토큰 변화 2.8e-4(1 − cos) > 반복 실행 오차 5.3e-5 → ㉠도 생성
#  문장 · 조향: 머리 1 = AB-3p json 그대로(같은 성분인지 확인), 머리 평균 = 평균 범주로 text_prompts → 1번 app α(f1_steer) → 밝기 β 0.6(a18_prep)
#  생성: AB-3p 생성 줄(GPU 0 · 3)이 끝나면 남은 세트를 줄마다 하나씩 가져감(AP_A AP_B AP_C APAC_A APAC_B APAC_C)
#  평가: AB-3p와 같음(자기 yawsel → AP 8지표 · CLIP · 밝기 / APAC 형태 지표)
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval; DR=$W/data/fMRI-Shape
source $PR/scripts/common.sh > /dev/null
export FE_PY=$FE/venv/bin/python FE_BLENDER=$J/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home FE_WORKERS=5 FE_THREADS=5 OMP_NUM_THREADS=5
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
T=$W/prism_p12; AB=$W/prism_ab3p; CK=$W/prism_p10/run/model_final.pt; mkdir -p $T/in $T/infer $T/json $T/out $T/clip $T/logs $T/claim
declare -A FS=([AP]=sub-0009 [APAC]=sub-0011) LS=([AP]=$DR/annotations/core_test_list.txt [APAC]=$DR/annotations/apac_sub0011_list.txt) NN=([AP]=104 [APAC]=220)
echo "=== P-12(4090) 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
mkjson() { mkdir -p $2; $PY $PR/text_prompts.py --comp $1 --out $2/prompt_text.json | cut -c1-100
  $PY $PR/f1_steer_json.py --comp $1 --base $2/prompt_text.json --out $2/steer.json; $PY $PR/a18_prep.py $2 $2/runs.json s3_b06=0.6 > /dev/null; }
# ① 추론 (GPU 3, 생성과 같이 — 약 4 GB)
for X in AP APAC; do S=${FS[$X]}; d=$T/infer/${S}_p12
  if [ ! -f $d/headavg/components.npz ]; then
    until [ -z "$(CUDA_VISIBLE_DEVICES=3 others_on_gpu)" ]; do sleep 300; done
    (cd $W/MinD-3D && CUDA_VISIBLE_DEVICES=3 $CPU $PY $PR/p12_infer.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --fmri_sub $S --list ${LS[$X]} --out $T/infer) 2>&1 | grep -aE "P12|Error|Traceback"; fi
  for c in keep noP A B C; do echo "INFER|$X|$c $(ls $d/$c/tokens | wc -l) / ${NN[$X]}"; done
  # 확인: keep · noP 토큰이 AB-3p와 같은지(파일별 최대 차), 머리 1 성분이 AB-3p keep 성분과 같은 범주인지
  $PY - <<PY
import numpy as np, glob, os
d = '$d'; ab = '$AB/infer/${S}_as01_keep'; mx = {}
for c, o in (('keep', ab), ('noP', ab + '_filmoff')):
    fs = sorted(glob.glob(f'{d}/{c}/tokens/*.npy')); mx[c] = max(float(np.abs(np.load(f).astype(np.float32) - np.load(f'{o}/tokens/{os.path.basename(f)}').astype(np.float32)).max()) for f in fs)
a = np.load(f'{d}/head1/components.npz'); b = np.load(f'{ab}/components.npz'); ib = {str(k): i for i, k in enumerate(b['name'])}; j = [ib[str(k)] for k in a['name']]
print(f"CHECK|$X|AB-3p 대비 토큰 최대 차 keep {mx['keep']:.4f} · noP {mx['noP']:.4f} | 머리 1 범주 일치 {(a['cls_pred'] == b['cls_pred'][j]).mean():.3f} · app 최대 차 {np.abs(a['app'] - b['app'][j]).max():.4f}")
PY
  mkjson $d/headavg/components.npz $T/json/${X}_headavg
  cp $AB/json/$X/prompt_text.json $AB/json/$X/runs.json $T/json/ 2>/dev/null; mkdir -p $T/json/${X}_head1; cp $AB/json/$X/prompt_text.json $AB/json/$X/runs.json $T/json/${X}_head1/
  $PY -c "
import json; a=json.load(open('$T/json/${X}_head1/prompt_text.json')); b=json.load(open('$T/json/${X}_headavg/prompt_text.json'))
print('PROMPT|$X|머리 1 대 머리 평균 문장 다름', sum(a[k]!=b[k] for k in a), '/', len(a))"
done
# ② 생성 — AB-3p 줄이 끝난 GPU부터, 남은 세트를 하나씩 가져감
ORDER="AP_A AP_B AP_C APAC_A APAC_B APAC_C"
gen1() { local g=$1 t=$2 X=${2%_*} c=${2#*_} St=$T/in/$2 d=$T/infer/${FS[${2%_*}]}_p12/${2#*_} hd=head1; [ $c != A ] && hd=headavg
  mkdir -p $St; cp $T/json/${X}_$hd/prompt_text.json $T/json/${X}_$hd/runs.json $St/; ls $d/tokens | sed 's/\.npy$//' > $St/names.txt; ln -sfn $d/tokens $St/tokens
  until [ -z "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ]; do echo "GPU $g 다른 사람 — 기다림 $t $(date +%H:%M)"; sleep 300; done
  echo "GEN|$t|GPU $g|시작|$(date +%H:%M:%S)"
  (export CUDA_VISIBLE_DEVICES=$g GEN_LOCK=$T/gen_gpu$g.lock STEER_NORM_LOG=$T/logs/steer_gpu$g.jsonl
   mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $d/tokens --gen_names $St/names.txt --slat_text $St/prompt_text.json --steer_runs $St/runs.json \
     --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --out $T/raw_$t > $St/gen.log 2>&1)
  ln -sfn $T/raw_$t/s3_b06 $St/gen; n=$(ls $St/gen/*/*.glb 2>/dev/null | wc -l)
  [ $n -ge ${NN[$X]} ] && (cd $St/gen && sha256sum */*.glb > $St/glb.sha256); echo "GEN|$t|$n / ${NN[$X]}|$(date +%H:%M:%S)"; }
lane() { local g=$1 prev=$2
  until [ -f $prev ]; do sleep 60; done   # 이 GPU의 AB-3p 마지막 세트(sha256)가 나오면 시작
  while :; do t=""; for x in $ORDER; do [ -f $T/in/$x/glb.sha256 ] && continue; mkdir $T/claim/$x 2>/dev/null && { t=$x; break; }; done
    [ -z "$t" ] && break; gen1 $g $t; done; }
lane 0 $AB/in/APAC_keep/glb.sha256 & lane 3 $AB/in/APAC_noP/glb.sha256 &
# ③ 평가 (AB-3p와 같은 절차, 세트가 나오는 대로 ORDER 차례)
yawsel() { [ -f $2/yawsel.json ] && return 0; mkdir -p $2; ls $1/gen/*/*.glb > $2/list.txt
  $CPU $FE_BLENDER -b -t 5 -P $V/scripts/render.py -- --list $2/list.txt --out_root $2/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
  (export CUDA_VISIBLE_DEVICES=$3; mgpy $PR/trellis_tools.py yawsel --frames $2/render --pred $1/tokens --out $2 --nview 12 | grep -E "YAWSEL_DONE|Error|없음"); }
for t in $ORDER; do X=${t%_*}; St=$T/in/$t; E=p12_$t; Y=$T/yaw_$t; g=0
  until [ -f $St/glb.sha256 ]; do sleep 60; done
  yawsel $St $Y $g; [ -f $Y/yawsel.json ] || { echo "yawsel 없음 $E — 건너뜀"; continue; }
  [ $(ls $T/yawg_$t/*/*.glb 2>/dev/null | wc -l) -ge ${NN[$X]} ] || $CPU $PY $PR/yaw_apply.py --glb $St/gen --sel $Y/yawsel.json --out $T/yawg_$t | grep -o "YAWAPPLY_DONE [0-9]*개"
  cp $Y/yawsel.json $T/out/yawsel_$t.json
  if [ $X = AP ]; then
    [ -f $V/out/$E/values.txt ] || $CPU bash $V/run_eval.sh $E $T/yawg_$t glb $g > $T/logs/eval_$t.log 2>&1
    mgpy $PR/d1_clip.py --out $T/clip --dirs $t=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
    $CPU $PY $PR/scripts/a17_lstat.py $V/out/$E/render_R2 --json $T/out/L_$t.json > /dev/null
    echo "CV|$E | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  else
    O=$V/out/$E; mkdir -p $O/logs; F="+x,+y,+z"
    if [ ! -f $O/values.txt ]; then
      awk -F/ -v d="$T/yawg_$t" 'NF{u=$2; sub(/\r$/,"",u); print u"\t"d"/"u"/"u".glb"}' ${LS[$X]} > $O/pairs.tsv; echo "$F" > $O/frame.txt
      (cd $V/scripts && CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY -I dist.py --pairs $O/pairs.tsv --root $V --frame="$F" --out $O --workers 5 > $O/logs/dist.log 2>&1)
      CUDA_VISIBLE_DEVICES=$g $CPU $FE_PY $V/scripts/fpd.py --pairs $O/pairs.tsv --root $V --frame="$F" --out $O/fpd.json > $O/logs/fpd.log 2>&1
      $FE_PY $V/scripts/collect.py --out $O > $O/values.txt; fi
    echo "CV|$E | 물체 $(wc -l < $O/pairs.tsv) | $(grep -E '^(CD|EMD|FPD)\s' $O/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
  fi
  cp $V/out/$E/values.txt $T/out/values_$t.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_$t.csv 2>/dev/null; echo "=== SET_DONE $t $(date +%H:%M:%S)"
done
wait
(cd $W && tar cf $T/p12_4090.tar prism_p12/out prism_p12/clip prism_p12/json prism_p12/check $(ls prism_p12/infer/*/head*/components.npz)) && (cd $V/out && for c in A B C; do tar rf $T/p12_4090.tar p12_AP_$c/render_R2/*/0.png; done)
echo "=== P12_4090_DONE $(date '+%m-%d %H:%M:%S')"
