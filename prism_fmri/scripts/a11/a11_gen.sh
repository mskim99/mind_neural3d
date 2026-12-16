#!/bin/bash
# A11 생성 · 평가 (12-16 총괄 인계, 사용자 확인 14:35): 피험자 1 test 104, 형상은 Base 그대로 (1단계 피험자 1 LoRA · 예측 범주 문장 · 텍스트판)
#  ⓐ a = Base (세밀함 쌍 + 밝기 β 0.6, steer_b06_s1.json)   ⓑ b = ⓐ + 텍스트판 외형 LoRA(--txt_ft)   ⓒ c = ⓑ에서 밝기 쌍 뺌(세밀함 쌍만)
#  시드 42 · 43 · 44 (ⓐ s42는 A06 b06_s42 GLB 재사용 — 같은 명령 · 같은 조향 json md5). 방향 보정 = 시드마다 Base yawsel(prism_a03/yaw/base_s<seed>, 형상 같음)
#  다양성: ⓐ · ⓑ를 형상 고정(--occ_in = b06_s42 점유) + 외형 시드 APPS(기본 1 2 3 4, --app_seed)로 104개씩 → 0번 뷰 렌더만
#  평가 = scripts/base/base_eval.sh (8지표 R2 + CLIP 범주, YS 줌) — 생성 체인이 GEN.done을 만들면 평가 체인이 하나씩
# 사용: FT=$W/prism_a11/ft/ft_best.pt nohup bash a11_gen.sh > $W/prism_a11/logs/gen.log 2>&1 < /dev/null & disown
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=$W/prism_a11; I=$W/prism_s3/s1; TOK=$W/prism_p16/in/s1/tokens; FT1=$W/prism_p16/in/s1/ft_best.pt; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base
ST=$W/prism_a06/in/steer_b06_s1.json; FT=${FT:?FT 필요}; G0=$W/prism_a06/gen/b06_s42
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_PY=$F/venv/bin/python FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender TORCH_HOME=$F/torch_home FE_WORKERS=${FE_WORKERS:-6}
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
mkdir -p $A/in $A/gen $A/eval $A/logs $A/qual
[ "$(md5sum < $ST | cut -c1-32)" = 2dd417ec135013c9ea3b0d18e6a45747 ] || { echo "조향 json md5 다름 — 멈춤"; exit 1; }
[ -f $FT ] || { echo "없음 $FT"; exit 1; }
$W/venv/bin/python - $ST $A/in/steer_fine_s1.json <<'P'
import sys, json
d = json.load(open(sys.argv[1])); o = {k: {**v, 'branches': [{kk: vv for kk, vv in b.items() if kk != 'ortho_to'} for b in v['branches'] if 'light-colored' not in b['plus']]} for k, v in d.items()}   # ortho_to는 지운 밝기 쌍(1번)을 가리켜서 뺌 (12-16 16:00 c_s42 첫 두 번 KeyError)
assert all(len(v['branches']) == 1 and 'fine surface' in v['branches'][0]['plus'] for v in o.values()); json.dump(o, open(sys.argv[2], 'w'), indent=0); print('세밀함 쌍만', len(o))
P
mkdir -p $A/in/occ_s42; for d in $G0/*/; do u=$(basename $d); ln -sf $d/occ.npy $A/in/occ_s42/$u.npy; done
echo "=== A11 생성 시작 $(ts) | 코드 $(cat $SD/../../COMMIT 2>/dev/null) | FT $FT ($(md5sum < $FT | cut -c1-8)) | 점유 $(ls $A/in/occ_s42 | wc -l)"
ln -sfn $G0 $A/gen/a_s42; touch $A/gen/a_s42.done   # ⓐ s42 = A06 GLB (폴더는 그대로, 링크만)
gen() {   # gen <이름> <seed> <조향> [추가 인자…]
  local n=$1 s=$2 stj=$3; shift 3; local O=$A/gen/$n
  for try in 1 2 3 4; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a11_$n
    mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $TOK --ss_ft $FT1 --slat_text $I/prompt_text.json --slat_steer $stj --text_model $TM --seed $s --save_occ 1 "$@" --out $O 2>&1 | grep -aE "미세조정|A11 텍스트판|GEN_DONE|빈 형상|Error|Traceback" | cut -c1-180 | head -4
  done
  local c=$(ls $O/*/*.glb 2>/dev/null | wc -l); echo "GEN|$n|$c / 104|$(ts)"; [ $c = 104 ] && touch $A/gen/$n.done; }
r0() {   # r0 <세트> <yawsel> : 방향 보정 → 정성 · 색용 0번 뷰 렌더 (A06 qual_r0와 같은 카메라 · 조명 · --metallic0)
  local e=$1
  $W/venv/bin/python $PR/yaw_apply.py --glb $A/gen/$e --sel $2 --out $A/qual/glb_$e > /dev/null; ls $A/qual/glb_$e/*/*.glb > $A/qual/list_$e.txt
  for try in 1 2 3; do [ $(ls $A/qual/r0_$e/*/0.png 2>/dev/null | wc -l) -ge 104 ] && break
    $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $A/qual/list_$e.txt --out_root $A/qual/r0_$e --res 1024 --light 8000 --camera_dist 1.5 --fov 56 --views 0:30 --metallic0 > $A/logs/r0_$e.log 2>&1; done
  echo "R0|$e|$(ls $A/qual/r0_$e/*/0.png | wc -l) / 104|$(ts)"; }
evalq() {   # 평가 체인: 세트마다 GEN.done 기다림 → base_eval.sh (YS = Base 그 시드 yawsel)
  for e in $SETS; do s=${e##*_s}; until [ -e $A/gen/$e.done ]; do sleep 60; done
    [ -f $A/eval/$e/clip/DONE ] && continue
    GLB=$A/gen/$e TOK=$TOK NAME=a11_$e OUT=$A/eval/$e YS=$W/prism_a03/yaw/base_s$s/yawsel.json bash $SD/base/base_eval.sh > $A/logs/eval_$e.log 2>&1
    mkdir -p $A/eval/$e/clip; touch $A/eval/$e/clip/DONE; echo "EVAL|$e|$(grep -aE '10way|^CD' $A/logs/eval_$e.log | tr -s ' ' | tr '\n' ' ' | cut -c1-120)|$(ts)"
    r0 $e $W/prism_a03/yaw/base_s$s/yawsel.json; done
  for e in $DIV; do until [ -e $A/gen/$e.done ]; do sleep 60; done   # 다양성: 방향 보정(Base s42) → 0번 뷰 렌더만
    r0 $e $W/prism_a03/yaw/base_s42/yawsel.json; done
  echo "=== A11 평가 끝 $(ts)"; }
APPS=${APPS:-1 2 3 4}
SETS="a_s42 b_s42 c_s42 a_s43 b_s43 c_s43 a_s44 b_s44 c_s44"; DIV=""; for k in $APPS; do DIV="$DIV a_app$k b_app$k"; done
evalq > $A/logs/evalq.log 2>&1 &
gen b_s42 42 $ST --txt_ft $FT; gen c_s42 42 $A/in/steer_fine_s1.json --txt_ft $FT
for s in 43 44; do gen a_s$s $s $ST; gen b_s$s $s $ST --txt_ft $FT; gen c_s$s $s $A/in/steer_fine_s1.json --txt_ft $FT; done
for k in $APPS; do gen a_app$k 42 $ST --occ_in $A/in/occ_s42 --app_seed $k; gen b_app$k 42 $ST --txt_ft $FT --occ_in $A/in/occ_s42 --app_seed $k; done
echo "=== A11 생성 끝 $(ts)"; wait; cat $A/logs/evalq.log | grep -aE "^(EVAL|R0)"
echo "=== A11_GEN_DONE $(ts)"
