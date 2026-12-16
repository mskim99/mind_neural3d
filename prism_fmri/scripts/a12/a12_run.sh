#!/bin/bash
# A12 렌더 밝기 보정 (총괄 인계 12-16, 사용자 확인 15:24 — 5090 GPU 1은 이번만, 사용자가 직접 실행): 밝기 조향 β 0.6 대신 생성 뒤 GLB 재질 밝기 × k
#  입력 = Base 밝기 조향 없음 seed 42 GLB (A03 ⓐ prism_a03/gen/base_s42: 피험자 1 LoRA · 텍스트판 · 세밀함 쌍만 · seed 42), 새 생성 없음
#  R가 목표 = train 자극 프레임 0 물체 평균 밝기(target_Rga.json) · R나 목표 = train GT 130개(범주당 10, 목록 앞부터)를 평가 R2 설정 0번 뷰로 렌더한 평균 밝기
#  k: 0번 뷰 렌더 밝기(전경 알파 > 127 RGB 평균, A06 식)로 물체마다 k1 = T / b0 → 렌더로 다시 재 k2 = k1 · T / b1 (2회), 선형 RGB로 곱함, k ≤ 3 · k ≤ 1 / 텍스처 99번째 백분위
#  평가 = scripts/base/base_eval.sh (8지표 R2 + CLIP, 방향 보정 = Base s42 yawsel) — 정성용 0번 뷰 렌더는 A06 qual_r0와 같은 설정(--metallic0)
SD=$(cd "$(dirname "$0")/.." && pwd); GPU=1 source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=1
A=$W/prism_a12; G0=$W/prism_a03/gen/base_s42; YS=$W/prism_a03/yaw/base_s42/yawsel.json; PY=$W/venv/bin/python; K=$PR/a12_glbk.py
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
ts() { date '+%m-%d %H:%M:%S'; }
mkdir -p $A/in $A/logs $A/k $A/eval
echo "=== A12 시작 $(ts) | GPU $CUDA_VISIBLE_DEVICES | 코드 $(cat $SD/../../COMMIT 2>/dev/null) | 입력 $(ls $G0/*/*.glb | wc -l) GLB"
[ "$(ls $G0/*/*.glb | wc -l)" = 104 ] || { echo "입력 GLB 104개 아님 — 멈춤"; exit 1; }
wait_gpu_free a12
rend() {   # rend <GLB 폴더(방향 보정 전)> <이름> : 방향 보정 → 0번 뷰 렌더(빠진 것 없을 때까지) → 밝기
  local g=$1 n=$2; $PY $PR/yaw_apply.py --glb $g --sel $YS --out $A/yaw_$n > /dev/null; ls $A/yaw_$n/*/*.glb > $A/in/list_$n.txt
  for try in 1 2 3; do [ $(ls $A/r0_$n/*/0.png 2>/dev/null | wc -l) -ge 104 ] && break
    $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $A/in/list_$n.txt --out_root $A/r0_$n --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 > $A/logs/r0_$n.log 2>&1; done
  $PY $K bright --dir $A/r0_$n --out $A/k/bright_$n.json; echo "R0|$n|$(ls $A/r0_$n/*/0.png | wc -l) / 104|$(ts)"; }
# ① R나 목표: train GT 130 렌더 (GT R2 만들 때와 같이 --name shapenet --obj_up Y, --metallic0 없음)
$PY - $W/data/fMRI-Shape/annotations/core_train_list.txt $W/data/shapenet_b $A/in/gt130.txt <<'P'
import sys, os
L, B, O = sys.argv[1:4]; by = {}
for l in open(L):
    l = l.strip()
    if not l: continue
    s, u = l.split('/'); f = f'{B}/{s}/{u}/models/model_normalized.obj'
    if os.path.exists(f) and len(by.setdefault(s, [])) < 10: by[s].append(f)
open(O, 'w').write('\n'.join(f for v in by.values() for f in v) + '\n'); print('GT130', sum(len(v) for v in by.values()), '범주', len(by))
P
for try in 1 2 3; do [ $(ls $A/gt130_r0/*/0.png 2>/dev/null | wc -l) -ge 130 ] && break
  $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $A/in/gt130.txt --out_root $A/gt130_r0 --name shapenet --obj_up Y --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 > $A/logs/gt130.log 2>&1; done
$PY $K bright --dir $A/gt130_r0 --out $A/k/bright_gt130.json; $PY $K bright --dir $FE/gt_render/R2 --out $A/k/bright_gtR2_test.json
TNA=$($PY -c "import json, numpy as np; print(round(float(np.mean(list(json.load(open('$A/k/bright_gt130.json')).values()))), 3))"); TGA=$($PY -c "import json; print(round(json.load(open('$A/in/target_Rga.json'))['target'], 3))")
echo "TARGET|R가 $TGA|R나 $TNA|(참고 test GT R2 0번 뷰 $($PY -c "import json, numpy as np; print(round(float(np.mean(list(json.load(open('$A/k/bright_gtR2_test.json')).values()))), 1))"))|$(ts)"
# ② 기준 렌더 (조향 없음)
rend $G0 base
# ③ R가 · R나: k1 → 렌더 → k2 → 렌더(최종) → 평가
for V in ga na; do T=$([ $V = ga ] && echo $TGA || echo $TNA)
  $PY $K k --glb_in $G0 --bright $A/k/bright_base.json --target $T --out $A/k/k1_$V.json | sed "s/^/K1|$V|/"
  $PY $K scale --glb_in $G0 --glb_out $A/glb1_$V --kjson $A/k/k1_$V.json > /dev/null; rend $A/glb1_$V R${V}1
  $PY $K k --glb_in $G0 --bright $A/k/bright_R${V}1.json --kin $A/k/k1_$V.json --target $T --out $A/k/k2_$V.json | sed "s/^/K2|$V|/"
  $PY $K scale --glb_in $G0 --glb_out $A/glb2_$V --kjson $A/k/k2_$V.json > /dev/null; rend $A/glb2_$V R${V}2
  GLB=$A/glb2_$V TOK=$W/prism_p16/in/s1/tokens NAME=a12_R$V OUT=$A/eval/R$V YS=$YS GPU=1 EVAL_GPU=1 bash $SD/base/base_eval.sh > $A/logs/eval_R$V.log 2>&1
  echo "EVAL|R$V|$(grep -aE '10way|^CD' $A/logs/eval_R$V.log | tr -s ' ' | tr '\n' ' ' | cut -c1-120)|$(ts)"
done
echo "=== A12_DONE $(ts)"
