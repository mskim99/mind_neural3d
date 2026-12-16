#!/bin/bash
# git 정리 재현 확인 (12-16 총괄 인계): 정리한 코드(지울 후보 뺀 트리)로 피험자 1 test 범주마다 1개(13개) seed 42 Base + 밝기 β 0.6 생성 → A06 b06_s42와 비교
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
B=$W/prism_a06; R=$W/repro_1216; I=$W/prism_s3/s1; TOK=$W/prism_p16/in/s1/tokens; FT1=$W/prism_p16/in/s1/ft_best.pt; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"; mkdir -p $R/out
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
awk -F/ '!s[$1]++{print $2}' $W/data/fMRI-Shape/annotations/core_test_list.txt > $R/names13.txt; echo "=== 재현 시작 $(ts) | 코드 PR=$PR | $(wc -l < $R/names13.txt)개"
wait_gpu_free repro
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT1 --gen_names $R/names13.txt --slat_text $I/prompt_text.json --slat_steer $B/in/steer_b06.json --text_model $TM --seed 42 --save_occ 1 --out $R/out/gen 2>&1 | grep -aE "미세조정|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-160 | head -4
echo "GEN|$(ls $R/out/gen/*/*.glb 2>/dev/null | wc -l) / 13|$(ts)"
$CPU $W/venv/bin/python $PR/yaw_apply.py --glb $R/out/gen --sel $W/prism_a03/yaw/base_s42/yawsel.json --out $R/out/yawg | grep -o "YAWAPPLY_DONE [0-9]*개"
ls $R/out/yawg/*/*.glb > $R/out/list.txt
$CPU $W/tools/blender-4.2.3-linux-x64/blender -b -t 6 -P /home/oem/jhj/fair_eval/fair_eval/scripts/render.py -- --list $R/out/list.txt --out_root $R/out/r0 --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 > $R/out/render.log 2>&1
$CPU $W/venv/bin/python - $R/out $B <<'P'
import sys, os, glob, numpy as np, trimesh
from PIL import Image
R, B = sys.argv[1:3]; rows = []
for d in sorted(glob.glob(f'{R}/gen/*/')):
    u = os.path.basename(d.rstrip('/')); o1 = np.load(f'{d}/occ.npy'); o0 = np.load(f'{B}/gen/b06_s42/{u}/occ.npy')
    g1 = trimesh.load(f'{d}/{u}.glb', force='mesh'); g0 = trimesh.load(f'{B}/gen/b06_s42/{u}/{u}.glb', force='mesh')
    vs = g1.vertices.shape == g0.vertices.shape and float(np.abs(g1.vertices - g0.vertices).max()) or -1
    by = open(f'{d}/{u}.glb', 'rb').read() == open(f'{B}/gen/b06_s42/{u}/{u}.glb', 'rb').read()
    p1 = glob.glob(f'{R}/r0/{u}*/0.png'); p0 = glob.glob(f'{B}/qual_r0_b06/{u}*/0.png')
    px = float(np.abs(np.asarray(Image.open(p1[0]).convert('RGB'), float) - np.asarray(Image.open(p0[0]).convert('RGB'), float)).mean()) if p1 and p0 else -1
    rows.append((u[:8], bool((o1 == o0).all()), by, g1.vertices.shape[0], g0.vertices.shape[0], vs, px))
    print('CMP', *rows[-1], flush=True)
print('REPRO_SUM 점유 같음', sum(r[1] for r in rows), '/', len(rows), '| GLB 바이트 같음', sum(r[2] for r in rows), '| 렌더 화소 평균 절댓값 차 최대', max(r[6] for r in rows))
P
echo "=== REPRO_DONE $(ts)"
