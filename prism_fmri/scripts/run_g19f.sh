#!/bin/bash
# G-19f (12-09, 총괄 인계 · 사용자 확인 11:08): fMRI 예측 임베딩으로 1단계 가이던스, train 검증 104(test 안 씀), GPU 0
#  ① pred s 0.01 · 0.02 / ② cmean(예측 category 평균, 자기 뺌) s 0.01 · 0.02 / ③ 기준 s 0 — seed 42, 앞 60 % 스텝, 1단계만
#  → 가장 큰 연결 성분 정리(_lcc) → g19_score.py(4090과 같은 규칙) 정리 전 · 후
# 사용: nohup bash .../run_g19f.sh > /home/oem/jhj/MinD-3D++/logs/g19f.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; I=$W/prism_g19/in; O=$W/prism_g19f; mkdir -p $O/tg; ln -sfn $I/gt_vox $O/tg/voxels
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
TR=$MG/repo/third_party/TRELLIS
echo "=== G-19f 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h)"
[ -f $O/guide_pred.json ] || $PY $PR/g19f_prep.py --g19 $I --out $O 2>&1 | grep -v "^fold" | tail -14
wait_gpu_free g19f
gen() {  # $1 guide · $2 s · $3 out
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $I/tokens --gen_names $I/train104_uid.txt --ss_only 1 --seed 42 --ss_g3d $1 --ss_g3d_g $I/g.pt --ss_g3d_s $2 --ss_g3d_frac 0.6 --out $3 > $3.log 2>&1
  echo "GEN $(basename $3)|$(ls -d $3/*/ 2>/dev/null | wc -l) / 104|$(date +%H:%M:%S)"
}
gen $O/guide_pred.json 0 $O/base_s0
for s in 0.01 0.02; do gen $O/guide_pred.json $s $O/pred_s$s; gen $O/guide_cmean.json $s $O/cmean_s$s; done
$PY $PR/g19f_clean.py $O/base_s0 $O/pred_s0.01 $O/cmean_s0.01 $O/pred_s0.02 $O/cmean_s0.02
L=$I/train104_uid.txt
$PY $PR/g19_score.py $O/tg $L $O/score_raw.json base=$O/base_s0 pred001=$O/pred_s0.01 cmean001=$O/cmean_s0.01 pred002=$O/pred_s0.02 cmean002=$O/cmean_s0.02 2>&1 | grep -v Warn
$PY $PR/g19_score.py $O/tg $L $O/score_lcc.json base=$O/base_s0_lcc pred001=$O/pred_s0.01_lcc cmean001=$O/cmean_s0.01_lcc pred002=$O/pred_s0.02_lcc cmean002=$O/cmean_s0.02_lcc 2>&1 | grep -v Warn
echo "=== G19F_DONE $(date +%H:%M:%S)"
