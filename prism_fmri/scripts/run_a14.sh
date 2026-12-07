#!/bin/bash
# A-14 (12-07, 5090 GPU 0, 총괄 인계 · 사용자 확인 13:36 "appearance는 1세트"): 외형 단계에 흑백으로 바꾼 정답 프레임을 넣으면 8지표가 움직이나 — 학습 없음, 1세트
#  형상: 기준 모델 1번(FINAL-7 1번 = A-4 쌍 1)과 같은 입력 · 같은 seed (S-3 1번 토큰 + 미세조정 ft_A, seed 42) → 같은 구조 (CD로 확인)
#  외형: 정답 프레임 0(shape_targets/frames/<uid>/0.png)을 흑백(L → 세 채널 같게)으로 → DINOv2 토큰(물체 알파는 원본 컬러 프레임에서 min RGB < 235, V-8 ㉤과 같은 처리) → 이미지판 SLat flow (--slat_pred, V-8 ㉤ 경로)
#  방향 보정: A-4 1번 yawsel 그대로(같은 구조) → 진단 렌더 · 세밀함 → 8지표(run_eval.sh) + CLIP 범주
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a14.sh > /home/oem/jhj/MinD-3D++/logs/a14.log 2>&1 < /dev/null & disown
# 진행: watch -n 1 'bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/status_a14.sh'
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
A=$W/prism_a14; I=$W/prism_a4/in; PY=$W/venv/bin/python; FT=$I/ft_A/ft_4000.pt; TK=$I/tokens/s1; YS=$W/prism_a4/yaw/s1/yawsel.json; FR=$TGT/frames
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
cnt() { ls $1/*/*.glb 2>/dev/null | wc -l; }
for f in $FT $YS; do [ -f $f ] || { echo "없음 $f — 멈춤"; exit 1; }; done
[ $(ls $TK | wc -l) -eq 104 ] || { echo "토큰 104개 아님 — 멈춤"; exit 1; }
mkdir -p $A/grey $A/dino_grey $A/gen $A/yawg $A/diag $A/react $A/clip
echo "=== A-14 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | ft_A $(md5sum < $FT | cut -c1-8)"
# ① 흑백 프레임 (test 104)
$PY - $TK $FR $A/grey <<'PYEOF'
import sys, os, glob
from PIL import Image
tk, fr, out = sys.argv[1:4]; n = 0
for f in sorted(glob.glob(f'{tk}/*.npy')):
    u = os.path.basename(f)[:-4]; o = f'{out}/{u}/0.png'
    if os.path.exists(o): n += 1; continue
    os.makedirs(f'{out}/{u}', exist_ok=True); Image.open(f'{fr}/{u}/0.png').convert('L').convert('RGB').save(o); n += 1
print('GREY_DONE', n, flush=True)
PYEOF
# ② DINOv2 토큰
wait_gpu_free a14; freewait 12000
[ $(ls $A/dino_grey/*.npy 2>/dev/null | wc -l) -ge 104 ] || mgpy $PR/trellis_tools.py dino --frames $A/grey --view 0 --thr 235 --alpha_frames $FR --out $A/dino_grey 2>&1 | grep -aE "DINO_DONE|cond shape|Error|Traceback"
echo "DINO|$(ls $A/dino_grey/*.npy | wc -l)/104|$(date +%H:%M:%S)"
# ③ 생성 (형상 = 기준 모델 1번과 같은 입력, 외형 = 흑백 토큰 · 이미지판)
freewait 22000
[ $(cnt $A/gen/grey) -ge 104 ] || mgpy $PR/trellis_tools.py gen --pred $TK --slat_pred $A/dino_grey --ss_ft $FT --seed 42 --out $A/gen/grey 2>&1 | grep -aE "GEN_DONE|형상 flow|Error|Traceback|없음"
echo "GLB|grey|$(cnt $A/gen/grey)/104|$(date +%H:%M:%S)"
[ $(cnt $A/gen/grey) -ge 104 ] || { echo "생성 모자람 — 멈춤"; exit 1; }
# ④ 방향 보정 · 진단 렌더 · 세밀함 · 8지표 · CLIP
[ $(cnt $A/yawg/grey) -ge 104 ] || $PY $PR/yaw_apply.py --glb $A/gen/grey --sel $YS --out $A/yawg/grey | grep -o "YAWAPPLY_DONE [0-9]*개"
mgpy $PR/v8_diag_render.py --glb $A/yawg/grey --out $A/diag/grey 2>&1 | grep -aE "DONE|Error"
$PY $PR/v8_react_feat.py --diag $A/diag --sets grey --out $A/react --workers 6 2>&1 | grep -aE "DONE|Error" | tail -1
E=a14_s1_grey; echo "EVAL|start|$(date +%H:%M:%S)"
[ -f $V/out/$E/values.txt ] || bash $V/run_eval.sh $E $A/yawg/grey glb 0 > $F/logs/eval_$E.log 2>&1
mgpy $PR/d1_clip.py --out $A/clip --dirs grey=$V/out/$E/render_R2 2>&1 | grep -aE "CLIP_DONE|Error" | tail -1
cp $V/out/$E/values.txt $A/values_grey.txt 2>/dev/null; cp $V/out/$E/dist_perobj.csv $A/dist_perobj_grey.csv 2>/dev/null
echo "CV|grey | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/$E/values.txt 2>/dev/null | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
(cd $W && tar cf $A/a14.tar prism_a14/react prism_a14/diag prism_a14/clip prism_a14/values_grey.txt prism_a14/dist_perobj_grey.csv prism_a14/grey prism_a14/dino_grey/_check_preprocessed.png)
echo "=== A14_DONE $(date +%H:%M:%S)"
