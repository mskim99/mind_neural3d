#!/bin/bash
# G-10 (12-07 총괄 인계, 사용자 확인 16:52): 얼린 생성기 + 토큰 보정 모듈, 정답 = 실내 뺀 겉면 GT 구조. G-9와 정답만 다름. GPU 3 (GPU 0은 P-9)
#  ⓪ g10_surface.py(닫기 2 · 바깥 flood fill · 껍데기 1칸) → encz → 16개 [원래 GT · 겉면 GT] 2단계 넣기(G-3 ㉮: gen --ss_z, "a {범주}", 조향 없음, seed 42) + ssdec 점유 + GPU 렌더
#     차(02958343) 실내 비율 평균 < 5 %면 멈춤 (인계 판정 표)
#  ① G-9와 같은 학습(--z 겉면) → tokapply → 16개 ss · GLB · GPU 렌더 (얼린 · G-9는 prism_g9 것을 다시 씀)
# 사용: nohup bash ~/neuro3d_work/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_g10_4090.sh > ~/neuro3d_work/jhj/MinD-3D++/logs/g10.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); GPU=3 source $SD/common.sh || exit 1
G=$W/prism_g10/band2; G9=$W/prism_g9; IN=$W/prism_t1/in; TK=$IN/tokens; PT=$IN/prompt_text.json; ST=$IN/steer.json; L=$PR/g3; DR=$W/data/fMRI-Shape; TGT=$W/data/shape_targets
TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; MOD="--tokmod 2 --tokmod_heads 8"; VX="--ann $DR/annotations/core_train_list.txt --trellis_repo $TR"
mkdir -p $G/logs; mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -z "$(others_on_gpu)" ] || { echo "GPU 3에 다른 사람 — 멈춤"; exit 1; }
echo "=== G-10 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | GPU 3"
# ⓪
[ "$1" = 1 ] || mgpy $PR/g10_surface.py --vox $TGT/voxels --ann $DR/annotations --out $G/tgt_surf | grep -aE "SURF|Error|Traceback"
mgpy $PR/v4_train.py encz --tgt $G/tgt_surf --out $G/zsurf --trellis_repo $TR 2>&1 | grep -aE "ENCZ_DONE|Error"
mgpy $PR/v4_train.py iouz --tgt $G/tgt_surf --out $G/zsurf --trellis_repo $TR --limit 64 2>&1 | grep -aE "IOUZ_DONE|Error"
for k in orig surf; do Z=$G9/../prism_v4/zgt; [ $k = surf ] && Z=$G/zsurf; mkdir -p $G/z16_$k
  for u in $(cut -f1 $L/g3_test16_cat.tsv); do cp -n $Z/$u.npy $G/z16_$k/; done
  mgpy $PR/trellis_tools.py ssdec --trellis_repo $TR --pred $G/z16_$k --out $G/gt16_$k 2>&1 | grep -aE "DONE|Error"
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --ss_z $G/z16_$k --slat_text $L/prompt_gt.json --text_model $TM --seed 42 --out $G/gtgen_$k 2>&1 | grep -aE "GEN_DONE|빈 형상|Error"; done
mgpy $PR/g9_glbsnap.py --dirs gtorig=$G/gtgen_orig,gtsurf=$G/gtgen_surf --names $L/g3_test16.txt --out $G/snap 2>&1 | tail -1
CAR=$(python3 -c "import json;d=json.load(open('$G/tgt_surf/surface_stats.json'))['per_obj'];r=[v['interior_ratio'] for v in d.values() if v['cat']=='02958343' and v['split']=='train'];print(sum(r)/len(r))")
echo "G10_0_DONE|차 실내 비율 $CAR|$(date +%H:%M:%S)"
python3 -c "import sys; sys.exit(0 if $CAR >= 0.05 else 1)" || { echo "차 실내 비율 5 % 미만 — 판정상 ① 안 함, 멈춤"; exit 0; }
[ "$1" = 1 ] || { echo "⓪ 끝 — 겉면 GT 2단계 렌더(차 0/8인지)를 눈으로 확인한 뒤 run_g10_4090.sh 1 로 ①"; exit 0; }   # 12-07 고침: 확인 없이 ①로 넘어가지 않게
# ①
DATA=$(for k in 1 2 3 5 6 7 8; do printf "%s," $G9/infer_train/sub-000${k}_keep; done)
[ -f $G/ft/ft_4000.pt ] || mgpy $PR/v4_train.py train --cond tok $MOD $VX --tgt $G/tgt_surf --data $DATA --z $G/zsurf --out $G/ft --steps 4000 --bs 4 --accum 2 --hold 0.1 --save 2000,4000 > $G/logs/train.log 2>&1
grep -aE "\[G-9\]|TRAIN_DONE|Error|Traceback" $G/logs/train.log | tail -3; [ -f $G/ft/ft_4000.pt ] || { echo "학습 실패 — 멈춤"; exit 1; }
mgpy $PR/v4_train.py tokapply $MOD $VX --ckpt $G/ft/ft_4000.pt --data $IN --out $G/tok_s1 2>&1 | grep -aE "TOKAPPLY_DONE|Error"
O=$G/a/g10; P=$G/tok_s1/tokens
mgpy $PR/trellis_tools.py ss --trellis_repo $TR --pred $P --names $L/g3_test16.txt --ss_noise cpu --bs 1 --seed 42 --out $O/ss 2>&1 | grep -aE "SS_DONE|Error"
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P --gen_names $L/g3_test16.txt --slat_text $PT --slat_steer $ST --text_model $TM --seed 42 --out $O/glb 2>&1 | grep -aE "GEN_DONE|Error"
mgpy $PR/g9_glbsnap.py --dirs g10=$O/glb --names $L/g3_test16.txt --out $G/snap 2>&1 | tail -1
echo "=== G10_1_DONE $(date '+%m-%d %H:%M:%S')"
