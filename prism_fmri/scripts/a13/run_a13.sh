#!/bin/bash
# A13 (총괄 인계 12-16 · 12-18 갱신, 사용자 14:59 · GPU 1 허용 15:03 — GPU 1은 사용자가 GPU=1로 직접 실행): 피험자 1 test 104, train 그림을 2단계 조건으로
#  1단계 = 새 Base 피험자 1 점유 그대로(prism_a03/gen/base_s42/<uid>/occ.npy, --occ_in) + 같은 외형 잡음(--app_seed 42), 시드 42
#  (가) ga0 ~ 3 = 예측 범주 train 그림 무작위 4개 · (나) nb = Semantic 예측과 가장 가까운 train 그림 → TRELLIS-image-large 2단계(얼린 그대로, 조향 없음), 조건 = 프레임 0 공식 전처리(rembg) → DINOv2
#  (다) dc0 ~ 3 = 텍스트판 2단계 + 문장 "a {색} {c}"(색 = (가) j번 그림 전경 대표색) + 세밀함 쌍 조향 Base 그대로(prism_s3/s1/steer.json)
#  그 뒤 세트마다 밝기 후처리(설정 원장 0절, run_a15.sh base: 목표 154.5 · 최대 3회) + 8지표 + CLIP (방향 보정 = Base s42 yawsel). 비교 기준 = a12_Rnb(prism_a12/glbb3)
# 사용: GPU=1 nohup bash run_a13.sh > $W/prism_a13/logs/a13.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=${GPU:?GPU 필요}
A=$W/prism_a13; G=$A/gen; mkdir -p $G $A/logs $A/occ $A/pp
TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; PY=$W/venv/bin/python
TOK=$W/prism_p16/in/s1/test_tokens; B0=$W/prism_a03/gen/base_s42; YS=$W/prism_a03/yaw/base_s42/yawsel.json
export GEN_LOCK=$A/gen_gpu$GPU.lock
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
echo "=== A13 시작 $(ts) | GPU $GPU | 코드 $(cat $A/code/COMMIT) | 조향 $(md5sum < $W/prism_s3/s1/steer.json | cut -c1-8) | 문장 $(md5sum < $W/prism_s3/s1/prompt_text.json | cut -c1-8) | Base 점유 $(ls $B0/*/occ.npy | wc -l)"
wait_gpu_free a13
[ -f $A/picks.json ] || $PY $PR/a13_prep.py $W/data/shape_targets $A 2>&1 | grep -aE "test|A13_PREP|Error|Traceback"
for d in $B0/*/; do u=$(basename $d); ln -sf $d/occ.npy $A/occ/$u.npy; done
mgpy $PR/trellis_tools.py dino --frames $A/train_frames --view 0 --rembg 1 --out $A/dino 2>&1 | grep -aE "DINO_DONE|Error|Traceback" | tail -2
echo "DINO|$(ls $A/dino/*.npy | wc -l) / $(ls $A/train_frames | wc -l)|$(ts)"
$PY - $A <<'P'
import sys, json, os
A = sys.argv[1]; L = json.load(open(f'{A}/sp_list.json'))
for s, m in L.items():
    os.makedirs(f'{A}/sp_{s}', exist_ok=True)
    for u, t in m.items():
        d = f'{A}/sp_{s}/{u}.npy'
        if not os.path.exists(d): os.symlink(f'{A}/dino/{t}.npy', d)
print('SP', {s: len(m) for s, m in L.items()})
P
gen() {   # gen <세트> [추가]
  local n=$1; shift; local O=$G/$n
  for try in 1 2 3; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a13_$n
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --occ_in $A/occ --app_seed 42 --seed 42 --save_occ 1 "$@" --out $O > $A/logs/gen_$n.log 2>&1; done
  local same=0; for d in $O/*/; do u=$(basename $d); [ "$(md5sum < $d/occ.npy)" = "$(md5sum < $B0/$u/occ.npy)" ] && same=$((same + 1)); done
  echo "GEN|$n|$(ls $O/*/*.glb 2>/dev/null | wc -l) / 104|1단계 칸 Base와 같음 $same|$(grep -a -m1 -E 'Error|Traceback' $A/logs/gen_$n.log)|$(ts)"; }
for j in 0 1 2 3; do gen ga$j --slat_pred $A/sp_ga$j; done
gen nb --slat_pred $A/sp_nb
for j in 0 1 2 3; do gen dc$j --slat_text $A/prompt_col$j.json --slat_steer $W/prism_s3/s1/steer.json --text_model $TM; done
echo "=== A13_GEN_DONE $(ts)"
for n in ga0 ga1 ga2 ga3 nb dc0 dc1 dc2 dc3; do
  [ -f $A/pp/$n/LAST ] && grep -q EVAL $A/logs/pp_$n.log 2>/dev/null && { echo "SKIP|$n"; continue; }
  AD=$A/pp/$n NM=A13_$n GPU=$GPU bash $SD/a15/run_a15.sh base 1 $G/$n $YS > $A/logs/pp_$n.log 2>&1; grep -aE "^(IT\|3|EVAL)" $A/logs/pp_$n.log | tr '\n' ' '; echo "|$(ts)"; done
echo "=== A13_END $(ts)"
