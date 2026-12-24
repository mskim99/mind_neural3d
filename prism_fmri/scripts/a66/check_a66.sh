#!/bin/bash
# A66 되는지 확인: ① 1명 모델(A52) · 대상 1 → A54 ap_on 토큰 ② 7명 모델 · 피험자 1 본인 → A55 저장본. 그다음 7명 모델 토큰 만들기 (GPU 0)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 MKL_NUM_THREADS=4; A=$W/prism_a66; PY=$W/venv/bin/python
R="$PY $PR/a66_align.py --repo $W/MinD-3D --data_root $W/data/fMRI-Shape --prism $PR --enc $W/weights/LEA_Visual_UKB/ukb_encoder.pt"; C1=$W/prism_a54/from4090/prism_a52/sub-0001/enc/model_final.pt; C7=$W/prism_a55/enc/model_final.pt
chk() { [ "$(md5sum < $1 | cut -c1-8)" = $2 ] || { echo "md5 다름 $1 — 멈춤"; exit 1; }; }; chk $C1 aace5404; chk $C7 3206d83c; chk $PR/prism.py edafa4b0; cd $W/MinD-3D; wait_gpu_free a66_chk
$R --ckpt $C1 --mode dump --targets sub-0001 --units ap:sub-0009:core_test_list --out $A/chk1 2>&1 | grep -aE "^\[|Error|Traceback"
$R --ckpt $C7 --mode own --out $A/chk7 2>&1 | grep -aE "^\[|Error|Traceback"
$PY - $W/prism_a54/s2/tok/ap_on $A/chk1/ap_on7 $W/prism_a55/tok/test $A/chk7/own $W/prism_a55/tok/comp/sub-0001_keep/components.npz <<'P' || { echo "CHECK 실패 — 멈춤"; exit 1; }
import sys, glob, os, numpy as np
a, b, c, d, e = sys.argv[1:]; ok = True
for n, x, y, z in (('① A54 ap_on', a, b, f'{a}/components.npz'), ('② A55 본인', c, d, e)):
    fs = sorted(glob.glob(f'{x}/tokens/*.npy')); C, D = [], []
    for f in fs: u = np.load(f).astype(float); v = np.load(f'{y}/tokens/{os.path.basename(f)}').astype(float); C.append((u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum())); D.append(np.abs(u - v).max())
    p = {str(k): int(q) for k, q in zip(*(lambda t: (t['name'], t['cls_pred']))(np.load(z, allow_pickle=True)))}; r = {str(k): int(q) for k, q in zip(*(lambda t: (t['name'], t['cls_pred']))(np.load(f'{y}/components.npz', allow_pickle=True)))}
    s = sum(p[k] == r.get(k) for k in p); print(f'CHECK|{n}|토큰 {len(fs)} · cos 최소 {min(C):.8f} · 최대 절대차 {max(D):.5f} · 같은 파일 {sum(q == 0 for q in D)} | 예측 같음 {s} / {len(p)}'); ok &= len(fs) == 104 and min(C) > .9999 and s >= 103
sys.exit(not ok)
P
[ -f $A/tok/dump.json ] || $R --ckpt $C7 --mode dump --units ap:sub-0009:core_test_list,apac:sub-0011:apac_sub0011_list --out $A/tok 2>&1 | grep -aE "^\[|Error|Traceback"
for u in ap apac; do $PY $PR/text_prompts.py --comp $A/tok/${u}_on7/components.npz --out $A/tok/${u}_on7/prompt_text.json > /dev/null; done
echo "TOK|ap $(ls $A/tok/ap_on7/tokens | wc -l) apac $(ls $A/tok/apac_on7/tokens | wc -l)|$(date '+%m-%d %H:%M:%S')"
