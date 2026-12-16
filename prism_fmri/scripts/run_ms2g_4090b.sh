#!/bin/bash
# MS-2 ① 생성 (12-11 총괄 인계, 사용자 확인 13:57): 피험자 1 A-18 s3_b06 설정에서 범주 결정만 합침 1위로 — 바뀐 물체 + 확인용 안 바뀐 3개만 생성, 나머지는 s3_b06 GLB 복사
# 사용: nohup bash run_ms2g_4090b.sh > prism_ms2g/logs/gen.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); source $SD/common.sh > /dev/null || exit 1
A=$W/prism_ms2g; P=$W/prism_p10; A18=$W/prism_a18; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; mkdir -p $A/logs $A/in $A/gen
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && taskset -c 5-9,15-19 nice -n 10 ionice -c2 -n7 python "$@"); }
$W/venv/bin/python $PR/ms2g_prep.py $W/prism_ms2/ms2.json $P/infer_test/sub-0001_keep/components.npz $A18/in/runs_s3_b06_0.6.json $P/in/prompt_text.json $A/in || exit 1
# 확인용: 안 바뀐 물체 3개(이름 순 앞 3개)도 다시 생성해 s3_b06과 같은지 본다
comm -23 <(ls $A18/gen/s3_b06 | grep -v sha256 | sort) <(sort $A/in/changed.txt) | head -3 > $A/in/recheck.txt
cat $A/in/changed.txt $A/in/recheck.txt > $A/in/gen_names.txt
pick() { while true; do for g in 0 3; do CUDA_VISIBLE_DEVICES=$g; [ -n "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] && continue
    f=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' '); [ "$f" -ge 20000 ] && { echo $g; return; }; done; sleep 60; done; }
g=$(pick); export CUDA_VISIBLE_DEVICES=$g
echo "=== MS-2 ① 생성 시작 $(date '+%m-%d %H:%M:%S') | GPU $g | $(wc -l < $A/in/gen_names.txt)개 (바뀜 $(wc -l < $A/in/changed.txt) + 확인 3) | 코드 $(cd $PR && git log -1 --format=%h)"
export GEN_LOCK=$A/gen_gpu$g.lock STEER_NORM_LOG=$A/logs/steer_gpu$g.jsonl
mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $P/infer_test/sub-0001_keep/tokens --gen_names $A/in/gen_names.txt --slat_text $A/in/prompt_text.json --steer_runs $A/in/runs_ms2f.json --text_model $TM --seed 42 --save_occ 1 --out $A/gen
# 확인 3개: s3_b06과 같은가 (occ · glb 해시)
mkdir -p $A/recheck; for u in $(cat $A/in/recheck.txt); do mv $A/gen/ms2f/$u $A/recheck/$u
  python3 -c "import numpy as np,sys; a=np.load(sys.argv[1]); b=np.load(sys.argv[2]); print('RECHECK', sys.argv[3][:8], 'occ 같음' if a.shape==b.shape and (a==b).all() else f'occ 다름 {(a!=b).sum()}/{a.size}')" $A/recheck/$u/occ.npy $A18/gen/s3_b06/$u/occ.npy $u
  cmp -s $A/recheck/$u/$u.glb $A18/gen/s3_b06/$u/$u.glb && echo "  glb 같음" || echo "  glb 바이트 다름"; done
# 세트 완성: 안 바뀐 물체는 s3_b06 복사
for u in $(ls $A18/gen/s3_b06 | grep -v sha256); do [ -d $A/gen/ms2f/$u ] || cp -r $A18/gen/s3_b06/$u $A/gen/ms2f/$u; done
(cd $A/gen/ms2f && sha256sum */*.glb > glb.sha256); echo "GLB $(ls $A/gen/ms2f/*/*.glb | wc -l)"
echo "=== MS2G_GEN_DONE $(date '+%m-%d %H:%M:%S')"
