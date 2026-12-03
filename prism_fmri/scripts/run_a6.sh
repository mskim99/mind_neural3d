#!/bin/bash
# A-6 (12-03, 5090, 총괄 인계 · 사용자 확인 11:00): fMRI로 고른 학습 물체가 test 정답과 형태로 닮았나 — 학습 · 생성 없음
#  ① GT 구조 점유: prism_g1/zgt 1,403개 → 구조 디코더(trellis_tools ssdec) → prism_a6/gt/occ   [GPU 0, gpu_heavy.lock 안]
#  ② 지금 생성물 1단계 점유: 피험자 1 · 6 test 104, S-3 토큰, seed 42 · CPU noise · bs 1 (= gen 1단계와 같은 z), 미세조정 ft_A · 얼린 → prism_a6/gen/s<N>_{ft,frz}   [GPU, 잠금 안]
#  ③ 묘사값 읽기 a6_read.py (피험자 1 · 6)   [GPU, 잠금 안]   ④ 고르기 · 재기 a6_an.py   [CPU]
# 사용: nohup bash /home/oem/jhj/MinD-3D++/mind_neural3d/prism_fmri/scripts/run_a6.sh > /home/oem/jhj/MinD-3D++/logs/a6.log 2>&1 < /dev/null & disown
GPU=0 source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/common.sh" || exit 1
PY=$W/venv/bin/python; O=$W/prism_a6; I=$W/prism_a4/in; FT=$I/ft_A/ft_4000.pt; SUBS=${SUBS_A6:-1,6}; mkdir -p $O/out
lk() { flock $W/gpu_heavy.lock bash -c "cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python $PR/trellis_tools.py $*"; }
echo "=== A-6 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 피험자 $SUBS"
wait_gpu_free a6
[ $(ls $O/gt/occ 2>/dev/null | wc -l) -ge 1403 ] || lk ssdec --pred $W/prism_g1/zgt --bs 16 --out $O/gt 2>&1 | grep -aE "SS_DONE|Error|Traceback"
echo "GT 점유 $(ls $O/gt/occ | wc -l) | $(date +%H:%M:%S)"
for s in ${SUBS//,/ }; do for g in ft frz; do X=; [ $g = ft ] && X="--ss_ft $FT"
  [ $(ls $O/gen/s${s}_$g/occ 2>/dev/null | wc -l) -ge 104 ] || lk ss --pred $I/tokens/s$s --ss_noise cpu --bs 1 --seed 42 $X --out $O/gen/s${s}_$g 2>&1 | grep -aE "SS_DONE|형상 flow|Error|Traceback"
  echo "생성 점유 s${s}_$g $(ls $O/gen/s${s}_$g/occ | wc -l) | $(date +%H:%M:%S)"; done; done
cd $W/run
SL=$(echo $SUBS | sed 's/\([0-9]\)/sub-000\1/g')
[ -f $O/out/a6_desc.npz ] && [ -z "$A6_REREAD" ] || flock $W/gpu_heavy.lock $PY $PR/a6_read.py --repo $W/MinD-3D --data_root $DR --ckpt $W/prism_full/ausvp/model_final.pt \
  --v9 $W/prism_v9/v9_feat.npz --v9b $W/prism_v9/v9_feat2.npz --a1 $W/prism_a1/stim.npz --subs $SL --out $O/out
$PY $PR/a6_an.py --W $W --subs $SUBS --out $O/out
cd $W && tar cf $O/a6.tar prism_a6/out/a6_an.json prism_a6/out/a6_read.json $(ls prism_a6/out/a6_perobj_*.npz)
echo "=== A6_DONE $(date +%H:%M:%S)"
