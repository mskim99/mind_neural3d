#!/bin/bash
# A-17 (12-08, 5090 GPU 0, 총괄 인계 · 사용자 확인 12-08 11:24): P-10 1번 test 104개 생성물 텍스처에 전역 배율 g — 학습 · 생성 없음
#  ⓪ GT 렌더 설정 확인(test GT 2개를 같은 인자로 다시 렌더해 gt_render/R2와 대조)
#  ① train 200개(category별 고르게, seed 0) GT를 R2 설정으로 렌더 → L_train (1024, 그리고 탐색용 256)
#  ② g 탐색: P-10 yawg에 g를 곱해 256으로 렌더한 물체 평균 L*가 L_train(256)과 같아지는 g* (test GT 안 봄)
#  ③ ㉠ g* 전체 평가(run_eval) · ㉡ 1 + (g*−1)/2 렌더 + 그림 지표만 ④ 밝기 표 → a17.tar
# 사용: nohup bash .../run_a17.sh > /home/oem/jhj/MinD-3D++/logs/a17.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
T=$W/prism_a17; mkdir -p $T; PY=$W/venv/bin/python
F=/home/oem/jhj/fair_eval; V=$F/fair_eval; export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
VW=0:30,60:30,120:30,180:30,240:30,300:30
rend() { $FE_BLENDER -b -t 4 -P $V/scripts/render.py -- --list $1 --out_root $2 --res $3 --light 8000 --camera_dist 1.5 --fov 56 --views $VW "${@:4}" 2>&1 | grep -E "FAIL" | head -5; }
echo "=== A-17 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
wait_gpu_free a17
# ⓪ GT 렌더 설정 확인
GS=$W/eval_gt_shape/ShapeNetCore_sub01
for k in 02691156/b5d0ae4f723bce81f119374ee5d5f944 02958343/5695a98b66b2b9a9c81ddeca50aa3117; do echo $GS/$k/models/model_normalized.obj; done > $T/gtchk_list.txt
rend $T/gtchk_list.txt $T/gtchk 1024 --name shapenet
$PY - $T/gtchk $V/gt_render/R2 <<'PY'
import sys, os, numpy as np; from PIL import Image
A, G = sys.argv[1:]
for u in sorted(os.listdir(A)):
    d = [np.abs(np.asarray(Image.open(f'{A}/{u}/{v}.png').convert('RGBA')).astype(float) - np.asarray(Image.open(f'{G}/{u}/{v}.png').convert('RGBA')).astype(float)).mean() for v in range(6)]
    print(f'GTCHK {u[:8]} 픽셀 평균 차 {np.mean(d):.2f} (0~255)')
PY
echo "GTCHK|다시 렌더 $($PY $SD/a17_lstat.py $T/gtchk) | 원래 GT $(mkdir -p $T/gtchk_ref && for u in $(ls $T/gtchk); do ln -sfn $V/gt_render/R2/$u $T/gtchk_ref/$u; done; $PY $SD/a17_lstat.py $T/gtchk_ref)"
# ① train 200
$PY - $W/data/fMRI-Shape/annotations/core_train_list.txt $W/data/shapenet_b $T/train200.txt <<'PY'
import sys, os, random, collections
L, D, O = sys.argv[1:]; by = collections.defaultdict(list)
for l in open(L):
    k = l.strip()
    if k and os.path.exists(f'{D}/{k}/models/model_normalized.obj'): by[k.split('/')[0]].append(k)
rng = random.Random(0); cats = sorted(by); n = {c: 200 // len(cats) + (1 if i < 200 % len(cats) else 0) for i, c in enumerate(cats)}
sel = []
for c in cats: x = sorted(by[c]); rng.shuffle(x); sel += x[:n[c]]
open(O, 'w').write(''.join(f'{D}/{k}/models/model_normalized.obj\n' for k in sel)); print('TRAIN200', len(sel), {c: n[c] for c in cats})
PY
rend $T/train200.txt $T/train_r1024 1024 --name shapenet
rend $T/train200.txt $T/train_r256 256 --name shapenet
LT=$($PY $SD/a17_lstat.py $T/train_r1024 --json $T/Ltrain_1024.json | awk '{print $2}'); LT2=$($PY $SD/a17_lstat.py $T/train_r256 | awk '{print $2}')
echo "LTRAIN|1024 $LT|256 $LT2|$(date +%H:%M:%S)"
# ② g 탐색 (256)
Y=$W/prism_p10/yawg; ls $Y | wc -l
Lg() { local g=$1 o=$T/s/g$1; [ -d $o/glb ] || $PY $SD/a17_gain_glb.py --src $Y --out $o/glb --g $g > /dev/null; ls $o/glb/*/*.glb > $o/list.txt; rend $o/list.txt $o/r256 256 --metallic0 >&2; $PY $SD/a17_lstat.py $o/r256 | awk '{print $2}'; }
lo=1.0; hi=4.0; Llo=$(Lg 1.0); Lhi=$(Lg 4.0); echo "GSEARCH|g 1.0 → $Llo|g 4.0 → $Lhi|목표 $LT2"
for it in 1 2 3 4 5 6 7 8; do
  g=$($PY -c "print(round(($lo+$hi)/2,4))"); L=$(Lg $g); echo "GSEARCH|$it|g $g → $L"
  if $PY -c "import sys; sys.exit(0 if $L < $LT2 else 1)"; then lo=$g; Llo=$L; else hi=$g; Lhi=$L; fi
  $PY -c "import sys; sys.exit(0 if abs($L-$LT2) < 0.15 else 1)" && break
done
GS_=$($PY -c "lo,hi,a,b,t=$lo,$hi,$Llo,$Lhi,$LT2; print(round(lo+(hi-lo)*(t-a)/(b-a),3) if b!=a else lo)")
GH=$($PY -c "print(round(1+($GS_-1)/2,3))"); echo "GSTAR|g* $GS_|㉡ $GH|$(date +%H:%M:%S)"
echo "$GS_ $GH $LT $LT2" > $T/gstar.txt
# ③ ㉠ · ㉡
$PY $SD/a17_gain_glb.py --src $Y --out $T/glb_g --g $GS_; $PY $SD/a17_gain_glb.py --src $Y --out $T/glb_h --g $GH
echo "EVAL|㉠ start|$(date +%H:%M:%S)"
[ -f $V/out/a17_g/values.txt ] || bash $V/run_eval.sh a17_g $T/glb_g glb 0 > $F/logs/eval_a17_g.log 2>&1
echo "CV|a17_g | $(grep -E '^R2\|(2way|10way|LPIPS|PSNR|SSIM)|^(CD|EMD|FPD)\s' $V/out/a17_g/values.txt | tr -s ' \t\n' ' ') | $(date +%H:%M:%S)"
O=$V/out/a17_h; mkdir -p $O/logs
cut -d/ -f2 $V/core_test_list.txt | tr -d '\r' | sed '/^$/d' > $O/keys.txt; awk -v d=$T/glb_h '{print d"/"$1"/"$1".glb"}' $O/keys.txt > $O/list.txt
if [ ! -f $O/tex_R2.json ]; then (export CUDA_VISIBLE_DEVICES=0; rend $O/list.txt $O/render_R2 1024 --metallic0)
  $FE_PY $V/scripts/tex.py --pred $O/render_R2 --gt $V/gt_render/R2 --keys $O/keys.txt --out $O/tex_R2.json > $O/logs/tex_R2.log 2>&1; fi
echo "CV|a17_h | $(cat $O/tex_R2.json | tr -d '\n' | head -c 400) | $(date +%H:%M:%S)"
# ④ 밝기 표
$PY $W/logs/bright_sets.py p10_s1 a17_h a17_g > $T/bright.txt 2>&1; cat $T/bright.txt | tail -8
for s in g h; do $PY $SD/a17_lstat.py $V/out/a17_$s/render_R2 --json $T/L_$s.json; done; $PY $SD/a17_lstat.py $V/out/p10_s1/render_R2 --json $T/L_p10.json
cp $V/out/a17_g/values.txt $T/values_a17_g.txt; cp $V/out/a17_g/dist_perobj.csv $T/dist_perobj_a17_g.csv; cp $O/tex_R2.json $T/tex_a17_h.json
(cd $W && tar cf $T/a17.tar prism_a17/*.txt prism_a17/*.json prism_a17/train200.txt) && (cd $V/out && tar rf $T/a17.tar a17_g/render_R2/*/0.png a17_h/render_R2/*/0.png a17_g/tex_R2.json a17_h/tex_R2.json) && (cd $T && tar rf a17.tar train_r1024/*/0.png gtchk)
echo "=== A17_DONE $(date +%H:%M:%S)"
