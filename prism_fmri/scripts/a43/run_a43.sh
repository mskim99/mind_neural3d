#!/bin/bash
# A43 5090 단계 (GPU 0만). 사용: bash run_a43.sh mesh <목록> <first|last|orig|final.json> <메시 폴더> | render <목록> <메시 폴더> <렌더 폴더> [동시 3] | encode <목록> <렌더 폴더> <새 잠재 폴더> [watch 0|1] | cmp <목록> <새 잠재 폴더>
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0; P=$W/prism_a43/code/prism_fmri; LAT=$W/prism_a03/lat150; ANN=$W/data/fMRI-Shape/annotations/core_train_list.txt
[ -n "$(others_on_gpu)" ] && { echo "다른 사람이 GPU 0 사용 중 — 띄우지 않음"; exit 1; }
M=$1; shift
case $M in
mesh) $W/venv/bin/python $P/a43_mesh.py --uids $1 --mode $2 --out $3 --ann $ANN --src $W/data/shapenet_b --fix $W/prism_a43/fix;;
render) OMP_NUM_THREADS=2 $W/venv/bin/python $P/a43_render.py --uids $1 --mesh $2 --out $3 --ann $ANN --blender $W/tools/blender-4.2.3-linux-x64/blender --script $P/b0/blender_render_b0.py --jobs ${4:-3};;
encode) (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $P/a43_encode.py --uids $1 --renders $2 --out $3 --watch ${4:-0} --lat $LAT --trellis_repo $MG/repo/third_party/TRELLIS) 2>&1 | grep -aE '^E\||ENC_DONE|[Ee]rror|Traceback';;
cmp) $W/venv/bin/python - $1 $2 $LAT <<'P'
import sys, numpy as np
# 원본 메시를 다시 렌더 · 인코딩한 것이 옛 잠재와 같은가. 기준 비교 = 물체끼리의 차
U = [l.strip() for l in open(sys.argv[1]) if l.strip()]
for u in U:
    n, o = (np.load(f'{d}/{u}.npz') for d in sys.argv[2:4]); A, B = n['feats'].astype(np.float64), o['feats'].astype(np.float64)
    print(f"CMP|{u[:8]}|칸 순서 같음 {np.array_equal(n['coords'], o['coords'])}|상대 차 {np.linalg.norm(A - B) / np.linalg.norm(B - B.mean(0)):.4f}|상관 {np.corrcoef(A.ravel(), B.ravel())[0, 1]:.5f}|최대 차 {np.abs(A - B).max():.3f} (표준편차 {B.std():.3f})")
P
;;
esac
