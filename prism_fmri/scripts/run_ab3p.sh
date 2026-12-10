#!/bin/bash
# AB-3p (12-11 00:13 사용자 "해봐 일단"): Perceptive 갈래 기여를 새 피험자(AP · APAC)에서 — P-10 기준 설정(a18_s3_b06: 형상 모듈 없음 · 세밀함 조향 · 밝기 쌍 ① β 0.6 · seed 42 · 얼린 TRELLIS)
#  AP = 9번 fMRI (test 104), APAC = 11번 fMRI (220) — 둘 다 1번 피험자 갈래로 (--subs sub-0001 --fmri_sub, FINAL-7 AP · APAC와 같은 절차)
#  세트: keep(Perceptive 켬) · noP(FiLM 끔, γ = β = 0). 문장 · 조향 값은 두 세트 같게(keep 추론에서) — AB-3 noP와 같음
#  확인: 1번 test로 같은 절차를 돌려 기준 세트(from4090 prompt_text · runs_s3_b06_0.6)와 문장 · α가 같아야 넘어감
#  평가: AP = 자기 yawsel → 8지표 · CLIP (AB-3 evalset 그대로), APAC = 자기 yawsel → 형태 지표(CD · EMD · FPD, GT 렌더 없음). GPU 0만
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_ab3p.sh > /home/oem/jhj/MinD-3D++/logs/ab3p.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval; DR=$W/data/fMRI-Shape
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
YS_P10=$W/prism_p10/yaw/yawsel.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
[ -z "$(others_on_gpu)" ] || { echo "GPU $CUDA_VISIBLE_DEVICES에 다른 사람 — 멈춤"; exit 1; }
T=$W/prism_ab3p; G=$W/prism_g20k/from4090; CK=$W/ckpt4090/p10/model_final_5090.pt; mkdir -p $T/in $T/infer $T/json $T/out
declare -A FS=([AP]=sub-0009 [APAC]=sub-0011) LS=([AP]=$DR/annotations/core_test_list.txt [APAC]=$DR/annotations/apac_sub0011_list.txt) NN=([AP]=104 [APAC]=220)
for f in $CK ${LS[AP]} ${LS[APAC]} $G/prompt_text.json $G/runs_s3_b06_0.6.json; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
echo "=== AB-3p 시작 $(date '+%m-%d %H:%M:%S') | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cd $PR && git log -1 --format=%h)"
inf() { (cd $W/MinD-3D && $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-0001 --perceptive keep --out $T/infer "$@") 2>&1 | grep -aE "film|범주 정확도|Error|Traceback"; }
mkjson() {   # $1 = components.npz, $2 = 출력 폴더 → prompt_text.json · steer.json · runs.json(태그 s3_b06, β 0.6)
  mkdir -p $2; $PY $PR/text_prompts.py --comp $1 --out $2/prompt_text.json | cut -c1-100
  $PY $PR/f1_steer_json.py --comp $1 --base $2/prompt_text.json --out $2/steer.json
  $PY $PR/a18_prep.py $2 $2/runs.json s3_b06=0.6 > /dev/null; }
# ⓪ 절차 확인: 1번 test
[ -f $T/infer/sub-0001_keep/components.npz ] || inf --split test
mkjson $T/infer/sub-0001_keep/components.npz $T/json/chk
$PY - <<PY || { echo "절차 확인 실패 — 멈춤"; exit 1; }
import json
a=json.load(open('$T/json/chk/prompt_text.json')); b=json.load(open('$G/prompt_text.json'))
ra=json.load(open('$T/json/chk/runs.json'))['s3_b06']; rb=json.load(open('$G/runs_s3_b06_0.6.json'))['s3_b06']
import numpy as np
z=np.load('$T/infer/sub-0001_keep/components.npz'); nm=[str(x).split('/')[-1] for x in z['name']]; sc=np.sort(z['cls_score'],1)
ks=sorted(b); diff=[k for k in ks if a.get(k)!=b[k]]; tie=[k for k in diff if sc[nm.index(k),-1]-sc[nm.index(k),-2]<0.005]   # 12-11: 4090 · 5090 추론 수치 차로 1 · 2등이 거의 같은 물체만 바뀌는 것은 허용
da=max(abs(ra[k]['branches'][0]['alpha']-rb[k]['branches'][0]['alpha']) for k in ks)
bad_t=sum(ra[k]['branches'][i][s]!=rb[k]['branches'][i][s] for k in ks if k not in diff for i in (0,1) for s in ('plus','minus'))
print(f'CHECK|문장 다름 {len(diff)}/{len(ks)} (그중 1 · 2등 차 0.005 미만 {len(tie)}: {diff}) | 나머지 조향 문장 다름 {bad_t} | α 최대 차 {da:.4f}')
raise SystemExit(0 if len(diff)==len(tie) and bad_t==0 and da<=0.01 else 1)
PY
# ① 추론 (AP · APAC × keep · FiLM 끔) → 문장 · 조향 (keep에서)
for X in AP APAC; do S=${FS[$X]}; d=$T/infer/${S}_as01_keep
  [ -f $d/components.npz ] || inf --fmri_sub $S --list ${LS[$X]}
  [ -f ${d}_filmoff/components.npz ] || inf --fmri_sub $S --list ${LS[$X]} --film_off 1
  echo "INFER|$X|keep $(ls $d/tokens | wc -l) · filmoff $(ls ${d}_filmoff/tokens | wc -l) / ${NN[$X]}|$(date +%H:%M:%S)"
  mkjson $d/components.npz $T/json/$X; done
# ② 생성 (차례로) — 세트 이름 <X>_keep · <X>_noP
gen() { for X in AP APAC; do for c in keep noP; do St=$T/in/${X}_$c; d=$T/infer/${FS[$X]}_as01_keep; [ $c = noP ] && d=${d}_filmoff
    [ $(ls $St/gen/*/*.glb 2>/dev/null | wc -l) -ge ${NN[$X]} ] && ls $St/*.sha256 >/dev/null 2>&1 && continue
    mkdir -p $St; cp $T/json/$X/prompt_text.json $T/json/$X/runs.json $St/; ls $d/tokens | sed 's/\.npy$//' > $St/names.txt; freewait 20000
    echo "GEN|${X}_$c|start|$(date +%H:%M:%S)"
    mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $d/tokens --gen_names $St/names.txt --slat_text $St/prompt_text.json --steer_runs $St/runs.json --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --out $T/raw_${X}_$c > $St/gen.log 2>&1
    TAG=$(ls $T/raw_${X}_$c | head -1); ln -sfn $T/raw_${X}_$c/$TAG $St/gen; ln -sfn $d/tokens $St/tokens
    (cd $St/gen && sha256sum */*.glb > $St/glb.sha256); echo "GEN|${X}_$c|$(ls $St/gen/*/*.glb | wc -l) / ${NN[$X]}|$(date +%H:%M:%S)"; done; done; }
gen &
# ③ 평가 — AP는 evalset(8지표 · CLIP), APAC은 자기 yawsel → 형태 지표
rdy() { [ $(ls $1/gen/*/*.glb 2>/dev/null | wc -l) -ge $2 ] && ls $1/*.sha256 >/dev/null 2>&1; }
for c in keep noP; do until rdy $T/in/AP_$c 104; do sleep 60; done; evalset $T $T/in/AP_$c ab3p_AP_$c own; done
for c in keep noP; do St=$T/in/APAC_$c; E=ab3p_APAC_$c; until rdy $St 220; do sleep 60; done
  Y=$T/yaw_APAC_$c; mkdir -p $Y
  if [ ! -f $Y/yawsel.json ]; then wait_gpu_free $E; ls $St/gen/*/*.glb > $Y/list.txt
    $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
      --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 2>&1 | grep -E "FAIL" | head -5
    freewait 6000; mgpy $PR/trellis_tools.py yawsel --frames $Y/render --pred $St/tokens --out $Y --nview 12 | grep -E "YAWSEL_DONE|Error|없음"; fi
  [ -f $Y/yawsel.json ] || { echo "yawsel 없음 $E — 건너뜀"; continue; }
  [ $(ls $T/yawg_APAC_$c/*/*.glb 2>/dev/null | wc -l) -ge 220 ] || $PY $PR/yaw_apply.py --glb $St/gen --sel $Y/yawsel.json --out $T/yawg_APAC_$c | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ -f $V/out/$E/values.txt ] || bash $SD/shape_eval_list.sh $E $T/yawg_APAC_$c ${LS[APAC]}
  cp $V/out/$E/values.txt $T/out/values_APAC_$c.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_APAC_$c.csv 2>/dev/null; cp $Y/yawsel.json $T/out/yawsel_APAC_$c.json
  echo "CV|$E | $(grep -E '^(CD|EMD|FPD)\s' $V/out/$E/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; done
wait
(cd $W && tar cf $T/ab3p.tar prism_ab3p/out prism_ab3p/clip prism_ab3p/json $(ls prism_ab3p/infer/*/components.npz))
echo "=== AB3P_DONE $(date '+%m-%d %H:%M:%S')"
