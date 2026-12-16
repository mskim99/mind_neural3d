#!/bin/bash
# A-22 ① 4090 (12-11 총괄 00:3x: 5090이 AB-3p로 GPU를 써서 ① 생성 · 평가를 4090 GPU 0 · 3으로 옮김, 사용자 확인 00:21)
#  기준 br = a18_s3_b06 (4090 생성 prism_a18/gen/s3_b06, 4090 평가 chk104_s3_b06 · 방향 파일 prism_p10/yaw/yawsel.json)
#  새 세트 (같은 토큰 prism_p10 keep · 같은 문장 · seed 42 · 얼린 TRELLIS · 밝기 β 0.6, 세밀함 α만 다름 — a22_prep.py):
#    cx = 피질 원 신호 세밀함 값(5090 ⓪이 만든 a22_sub-0001.npz) · cxsh = cx를 정답 범주 안에서 섞음 · na = α 0(조향 없음, 같은 서버 기준) · knob = 몇 물체 α ±1
#  방향 보정: 모든 세트가 prism_p10/yaw/yawsel.json 하나 (형상 단계는 세트끼리 같음)
#  평가: run_eval(8지표, Blender -t 4 · 우리 CPU 몫) → d1_clip → a17_lstat → 진단 렌더(nvdiffrast) → v8_react_feat
# 사용: nohup bash run_a22_4090.sh > $W/prism_a22/logs/run.log 2>&1 < /dev/null & disown   (GPU 0 · 3 둘 다 씀)
J=/home/jhj/neuro3d_work/jhj; W=$J/MinD-3D++; PR=$W/mind_neural3d/prism_fmri; MG=$J/meshgen_tools; FE=$J/fair_eval; V=$FE/fair_eval
source $PR/scripts/common.sh > /dev/null
export FE_PY=$FE/venv/bin/python FE_BLENDER=$J/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$FE/torch_home FE_WORKERS=5 FE_THREADS=5 OMP_NUM_THREADS=5
CPU="taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7"; PY=$W/venv/bin/python
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
T=$W/prism_a22; P=$W/prism_p10; TK=$P/infer_test/sub-0001_keep/tokens; YS=$P/yaw/yawsel.json; BJ=$W/prism_a18/in/runs_s3_b06_0.6.json; NZ=$T/read/a22_sub-0001.npz
mkdir -p $T/in $T/logs $T/out $T/clip $T/diag $T/react
for f in $YS $BJ $P/in/prompt_text.json; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
[ $(ls $TK | wc -l) -eq 104 ] || { echo "토큰 모자람 — 멈춤"; exit 1; }
echo "=== A-22(4090) 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | ㉠ 값 기다림: $NZ"
until [ -f $NZ ]; do sleep 60; done
ls $TK | sed "s/.npy$//" > $T/in/names.txt
$PY $PR/a22_prep.py $BJ $NZ $T/in || { echo "준비 실패 — 멈춤"; exit 1; }
# 세트별 조향표: cx · cxsh · na(α 0) · knob(±1)
$PY - "$T/in" <<'EOF'
import json, sys, copy
O = sys.argv[1]; R = json.load(open(f'{O}/runs_a22.json', encoding='utf-8')); K = json.load(open(f'{O}/runs_knob.json', encoding='utf-8'))
na = copy.deepcopy(R['br'])
for u in na: na[u]['branches'][0]['alpha'] = 0.0; na[u]['branches'][0]['z'] = 0.0
for tag, d in (('cx', {'cx': R['cx']}), ('cxsh', {'cxsh': R['cxsh']}), ('na', {'na': na}), ('knob', K)):
    json.dump(d, open(f'{O}/runs_{tag}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
print('A22_SPLIT', {k: len(v) for k, v in R.items()}, 'knob', {k: len(v) for k, v in K.items()})
EOF
gen() {   # $1 = GPU, $2 = 조향표 태그(json), $3 = 이름 목록
  export CUDA_VISIBLE_DEVICES=$1 GEN_LOCK=$T/gen_gpu$1.lock STEER_NORM_LOG=$T/logs/steer_gpu$1.jsonl
  [ -z "$(others_on_gpu)" ] || { echo "GPU $1에 다른 사람 — $2 생성 안 함"; return 1; }
  echo "GEN|$2|GPU $1|시작|$(date +%H:%M:%S)"
  mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $TK --gen_names $3 --slat_text $P/in/prompt_text.json --steer_runs $T/in/runs_$2.json \
    --text_model microsoft/TRELLIS-text-base --seed 42 --save_occ 1 --out $T/gen > $T/logs/gen_$2.log 2>&1
  echo "GEN|$2|GPU $1|끝 $(ls $T/gen/*/*/*.glb 2>/dev/null | wc -l)개(전체)|$(date +%H:%M:%S)"; }
( gen 0 cx $T/in/names.txt; gen 0 knob $T/in/knob_names.txt ) & ( gen 3 cxsh $T/in/names.txt; gen 3 na $T/in/names.txt ) &
evalset() {   # $1 = 세트, $2 = GLB 폴더
  s=$1; G=$2; E=a22_$s
  until [ $(ls $G/*/*.glb 2>/dev/null | wc -l) -ge 104 ]; do sleep 60; done
  (cd $G && sha256sum */*.glb > $T/out/glb_$s.sha256)
  [ $(ls $T/yawg_$s/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $CPU $PY $PR/yaw_apply.py --glb $G --sel $YS --out $T/yawg_$s | grep -o "YAWAPPLY_DONE [0-9]*개"
  [ -f $V/out/$E/values.txt ] || $CPU bash $V/run_eval.sh $E $T/yawg_$s glb 0 > $T/logs/eval_$s.log 2>&1
  mgpy $PR/d1_clip.py --out $T/clip --dirs $s=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
  cp $V/out/$E/values.txt $T/out/values_$s.txt; cp $V/out/$E/dist_perobj.csv $T/out/dist_perobj_$s.csv; $CPU $PY $PR/scripts/a17_lstat.py $V/out/$E/render_R2 --json $T/out/L_$s.json > /dev/null
  echo "CV|$s | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $T/out/values_$s.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"; }
diag() {   # $1 = 세트, $2 = 방향 보정된 GLB 폴더 — GPU 0 (진단 렌더는 가벼움)
  [ "$(ls $T/diag/$1/*/5.png 2>/dev/null | wc -l)" -ge $(ls $2 | wc -l) ] || (export CUDA_VISIBLE_DEVICES=0; mgpy $PR/v8_diag_render.py --glb $2 --out $T/diag/$1 2>&1 | grep -aE "DONE|Error"); }
# 기준 br: 4090 생성 그대로, 평가값은 chk104_s3_b06(같은 방향 파일) — 진단 렌더만 새로
[ $(ls $T/yawg_br/*/*.glb 2>/dev/null | wc -l) -ge 104 ] || $CPU $PY $PR/yaw_apply.py --glb $W/prism_a18/gen/s3_b06 --sel $YS --out $T/yawg_br | grep -o "YAWAPPLY_DONE [0-9]*개"
diag br $T/yawg_br
for s in cx cxsh na; do evalset $s $T/gen/$s; diag $s $T/yawg_$s; done
wait
for t in knob_m1 knob_p1; do $CPU $PY $PR/yaw_apply.py --glb $T/gen/$t --sel $YS --out $T/yawg_$t | grep -o "YAWAPPLY_DONE [0-9]*개"; diag $t $T/yawg_$t; done
$CPU $PY -I $PR/v8_react_feat.py --diag $T/diag --sets br,cx,cxsh,na,knob_m1,knob_p1 --out $T/react --workers 5 2>&1 | grep -aE "DONE|Error" | tail -1
(cd $W && tar cf $T/a22_4090.tar prism_a22/in prism_a22/out prism_a22/clip prism_a22/react prism_a22/diag) && (cd $V/out && for s in cx cxsh na; do tar rf $T/a22_4090.tar a22_$s/render_R2/*/0.png; done)
echo "=== A22_4090_DONE $(date '+%m-%d %H:%M:%S')"
