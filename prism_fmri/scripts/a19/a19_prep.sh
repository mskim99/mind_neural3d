#!/bin/bash
# A19 준비 (총괄 인계 12-19, 사용자 확인 17:01 ~ 17:08): Appearance 2단계 모듈 7명 + 갈래 끄기
#  ① 입력 확인(토큰 · LoRA · Base 점유 · yawsel · 문장) ② 갈래 끈 토큰 = infer_prism.py(AB-3과 같음) --off S · --film_off 1, keep도 만들어 Base 토큰과 대조
#  ③ 피질 판독 2 · 3 · 5 · 7 (a14_s3_read.py, A14 S3와 같은 식) + 1 · 6 · 8은 A14 S3 판독 그대로 복사, 7명 모두 train 평균 a(= 0) 파일
#  ④ Semantic 끔 문장 "an object", Base 점유 폴더(<이름>.npy 링크)
# 사용: GPU=0 bash a19_prep.sh   (GPU 0만)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=${GPU:-0}
source $SD/a19/a19_cfg.sh
mkdir -p $A/infer $A/read $A/occ $A/txt $A/logs
echo "=== A19 준비 시작 $(ts) | 코드 $(cat $A/code/COMMIT) | GPU $CUDA_VISIBLE_DEVICES"
for k in $SUBS; do
  echo "IN|s$k|토큰 $(ls ${TOK[$k]} | wc -l) · LoRA $(md5sum < ${FT[$k]} | cut -c1-8) · 문장 $(md5sum < $W/prism_s3/s$k/prompt_text.json | cut -c1-8) · yawsel $(basename $(dirname ${YS[$k]}))/$(basename ${YS[$k]}) · Base 점유 $(ls ${OCC0[$k]} | wc -l)"
done
wait_gpu_free a19_prep
# ② 토큰
for k in $SUBS; do s=sub-000$k
  for o in keep offS filmoff; do d=$A/infer/${s}_keep; arg=""; [ $o = offS ] && { d=${d}_offS; arg="--off S"; }; [ $o = filmoff ] && { d=${d}_filmoff; arg="--film_off 1"; }
    [ -f $d/components.npz ] || (cd $W/MinD-3D && $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $W/data/fMRI-Shape --ckpt $CK --subs $s --split test --perceptive keep --out $A/infer $arg) 2>&1 | grep -aE "^\[off|film_off|Error|Traceback" | sed "s/^/INF|s$k|$o|/"
  done
  $PY - <<EOF
import os, numpy as np
a, b = '${TOK[$k]}', '$A/infer/${s}_keep/tokens'; n = sorted(os.listdir(a)); assert n == sorted(os.listdir(b)), 'Base 토큰과 이름 목록 다름'
d = [np.abs(np.load(f'{a}/{x}').astype(np.float32) - np.load(f'{b}/{x}').astype(np.float32)).max() for x in n]
c = [float((lambda u, v: (u * v).sum() / np.linalg.norm(u) / np.linalg.norm(v))(np.load(f'{a}/{x}').astype(np.float32).ravel(), np.load(f'{b}/{x}').astype(np.float32).ravel())) for x in n]
print(f'TOKCMP|s$k|Base 토큰 vs infer keep {len(n)}개 | 최대 절대차 {max(d):.4f} · 코사인 최소 {min(c):.5f}')
EOF
done
# ③ 판독
[ -f $A/read/a_cx7_true.json ] || (cd $W/MinD-3D && $PY $A/code/prism_fmri/a14_s3_read.py --data_root $W/data/fMRI-Shape --app_npz $W/prism_a9/app_target_global.npz \
  --test_list $W/data/fMRI-Shape/annotations/core_test_list.txt --prompt_root $W/prism_s3 --subs sub-0002,sub-0003,sub-0005,sub-0007 --out $A/read) 2>&1 | grep -aE "^\[|A14_S3_READ|Error|Traceback"
mv -n $A/read/read.json $A/read/read_2357.json 2>/dev/null
for k in 1 6 8; do cp -n $W/prism_a14/s3/a_cx${k}_true.json $A/read/; done; cp -n $W/prism_a14/s3/read.json $A/read/read_168.json
$PY - <<EOF
import json
for k in '$SUBS'.split():
    t = json.load(open(f'$A/read/a_cx{k}_true.json')); json.dump({u: [0.0, 0.0] for u in t}, open(f'$A/read/a_cx{k}_mean.json', 'w'))
    pt = json.load(open(f'$W/prism_s3/s{k}/prompt_text.json', encoding='utf-8')); json.dump({u: 'an object' for u in pt}, open(f'$A/txt/obj_s{k}.json', 'w'))
    print(f'READ|s{k}|test {len(t)} · a 표준편차 s1 {__import__("numpy").std([v[0] for v in t.values()]):.2f}')
EOF
# ④ Base 점유 링크 (A14 S3 occ 폴더와 같은 <이름>.npy 형식)
for k in $SUBS; do mkdir -p $A/occ/s$k
  if [ -f ${OCC0[$k]}/$(ls ${OCC0[$k]} | head -1) ]; then for f in ${OCC0[$k]}/*.npy; do ln -sf $(readlink -f $f) $A/occ/s$k/$(basename $f); done
  else for d in ${OCC0[$k]}/*/; do ln -sf $d/occ.npy $A/occ/s$k/$(basename $d).npy; done; fi
  echo "OCC|s$k|$(ls $A/occ/s$k/*.npy | wc -l) / 104"
done
touch $A/PREP_DONE; echo "=== A19_PREP_DONE $(ts)"
