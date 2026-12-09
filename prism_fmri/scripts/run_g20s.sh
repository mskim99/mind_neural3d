#!/bin/bash
# G-20s (12-09, 총괄 인계 · 사용자 확인 20:21): 1단계 형상 = G-20k 최종 점유 그대로(4090 test_occ_final), 2단계 외형만 seed 42(--app_seed 42: seed 42 생성과 같은 외형 난수)
#  외형 설정 = G-20k와 같음(prompt_text · runs_s3_b06_0.6: 세밀함 조향 밝기 성분 뺌 + 밝기 쌍 ① β 0.6). 재현 점검: 2개를 고른 seed로 다시 만들면 G-20k와 범위 같고 색 차 ~2
#  평가: 형상이 G-20k와 같아 G-20k의 yawsel 파일 그대로 → 8지표 · CLIP · 밝기. G-20c 평가 · G-20k-all 평가와 GPU 0을 나눠 씀
# 사용: nohup bash .../run_g20s.sh > /home/oem/jhj/MinD-3D++/logs/g20s.log 2>&1 < /dev/null &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh || exit 1
PY=$W/venv/bin/python; F=/home/oem/jhj/fair_eval; V=$F/fair_eval
export FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
freewait() { until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $1 ]; do sleep 30; done; }
G=$W/prism_g20k; T=$W/prism_g20s; S=$T/in/s3_b06; mkdir -p $S
YS_P10=$G/out/yawsel_s3_b06.json
source <(sed -n '/^ready()/p;/^evalset()/,/^  echo "=== SET_DONE/p' $SD/run_q2_a19_g14.sh)
echo "=== G-20s 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | yawsel $YS_P10"
cut -d/ -f2 $G/from4090/test104.txt > $T/names.txt 2>/dev/null || cp $G/from4090/test104.txt $T/names.txt
freewait 20000
mgpy $PR/trellis_tools.py gen --trellis_repo $MG/repo/third_party/TRELLIS --pred $W/prism_g19c/infer_test/sub-0001_keep/tokens --gen_names $T/names.txt --slat_text $G/from4090/prompt_text.json --steer_runs $G/from4090/runs_s3_b06_0.6.json --text_model microsoft/TRELLIS-text-base --seed 42 --occ_in $G/from4090/test_occ_final --app_seed 42 --out $T/raw > $T/gen.log 2>&1
ln -sfn $T/raw/s3_b06 $S/gen; (cd $S/gen && sha256sum */*.glb > $S/glb.sha256); echo "GEN|$(ls $S/gen/*/*.glb | wc -l) / 104|$(date +%H:%M:%S)"
evalset $T $S g20s_s3_b06 p10
$PY $W/logs/bright_sets.py a18_s3_b06 g20k_s3_b06 g20s_s3_b06 > $T/out/bright.txt 2>&1; cat $T/out/bright.txt
echo "=== G20S_DONE $(date +%H:%M:%S)"
