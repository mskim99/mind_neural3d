#!/bin/bash
# A28 (총괄 인계 12-21, 사용자 지시 15:48): 공유 부분(Temporal Stem · SV Encoder · Transformer Decoder)까지 피험자 1 데이터로만 학습, Perceptive 없음
#  ① 인코더: S-3 체크포인트(prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final.pt)의 args를 그대로 읽어 씀
#     바꾸는 것: subs = sub-0001 · Perceptive 끔(bank 0 · film 0 · lam_subj 0) · out_dir · resume 끔. 나머지(20,000 step · bs 14 · lr 1e-4 · warmup 500 · 시드 1 · 손실 가중 …) 그대로
#     (P-10의 Perceptive 5,000 step 단계는 하지 않음 — Perceptive 없음)
#  ② 확인: 피험자 1 test 104 토큰 1 − cos · 범주 정확도 — 새 인코더 · P-10 같은 스크립트(a28_enc_check.py)
#  ③ 조건 토큰(g33_feat.py) train 1,300 · test 104 + 성분(infer_prism.py) → 예측 범주 문장(text_prompts.py)
#  ④ LoRA = G-33 ③과 같은 인자(정답 z_off, 학습 1,169 · 검증 130, Q · V r 64, lr 1e-4, 4 × 누적 2, 4,000 step, 시드 1, EMA 0.999, 조건 버림 0.1)
#  ⑤ 생성 test 104 · 시드 42: 새 토큰 + 새 LoRA, 외형 = 예측 범주 문장 + A14 FiLM(3446003e, s_A 8, 피질 값 a_cx1_true.json), 조향 없음
#  12-21 20:38 사용자: Appearance 머리 입력 = ViT 다음 토큰(app_in vit, 기울기는 머리에만) · 생성 a = 그 머리 출력(train 평균 · sd → test 평균 0 · sd 1, a28_app.py), 피질 값 안 씀
#  ⑥ yawsel(A21과 같은 절차: 원 GLB 12방위 512² 렌더 + 새 test 토큰) → 밝기 후처리 · 8지표(run_a15.sh base) → 무늬 양 상관(a19_ana --r2)
SD=$(cd "$(dirname "$0")/.." && pwd); source $SD/common.sh > /dev/null || exit 1
export CUDA_VISIBLE_DEVICES=0
A=${A28_DIR:-$W/prism_a28}; NM=${A28_NM:-A28_s1only}; STEPS=${A28_STEPS:-}; STOP=${A28_STOP:-0}; mkdir -p $A/logs $A/enc $A/tok $A/check $A/gen $A/yaw
TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base; PY=$W/venv/bin/python; DR=$W/data/fMRI-Shape; TGT=$W/data/shape_targets
S3CK=$W/prism_full/aup_app_v384_noshapehead_semblock_nopatch_bank/model_final.pt; P10=$W/ckpt4090/p10/model_final_5090.pt
FILM=$W/prism_a14/s1/rd_true_l1/film_best.pt; AXC=$W/prism_a14/s3/a_cx1_true.json; AX=$A/a_ridge.json   # 12-21 21:11: 생성 a = ViT 다음 토큰 릿지 판독 (A31과 같은 방식) · 머리 출력은 확인용(a_head.json)
CPU="taskset -c 6-11,18-23 nice -n 10 ionice -c2 -n7"
F=/home/oem/jhj/fair_eval; export FE=$F/fair_eval FE_BLENDER=$W/tools/blender-4.2.3-linux-x64/blender
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && $CPU python "$@"); }
ts() { date '+%m-%d %H:%M:%S'; }
[ "$(md5sum < $FILM | cut -c1-8)" = 3446003e ] || { echo "FiLM md5 다름 — 멈춤"; exit 1; }
echo "=== A28 시작 $(ts) | 코드 $(cat $A/code/COMMIT)"
# ① 인코더
if [ ! -f $A/enc/model_final.pt ]; then
  $PY - $S3CK $A/enc $PR/train_prism.py "$STEPS" "$STOP" > $A/enc/args.txt 2> $A/enc/args_dropped.txt <<'P'
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); d = dict(ck['args'] if isinstance(ck['args'], dict) else vars(ck['args']))
d.update(subs='sub-0001', bank=0, film=0, lam_subj=0.0, out_dir=sys.argv[2], resume=False)
assert d['app_in'] == 'v' and d['lam_app'] == 1.0; d['app_in'] = 'vit'   # 12-21 20:38 사용자
if sys.argv[4]: assert d['max_step'] == 20000; d['max_step'] = int(sys.argv[4])   # 12-21 20:34 사용자: 7명 모델과 같은 바퀴 수 (2,857 step)
if int(sys.argv[5]): d['stop_step'] = int(sys.argv[5])   # 12-21 20:35 사용자: 스케줄은 20,000 기준 그대로, 7,000 step에서 멈춤
# 지금 train_prism.py에서 없어진 옵션(12-16 git 정리)은 S-3에서 모두 꺼져 있던 것만 빼도록 확인
src = open(sys.argv[3]).read(); i = src.index('a = p.parse_args()'); g = {'__file__': sys.argv[3], '__name__': 'x'}
sys.argv = ['x', '--repo=x', '--data_root=x', '--tgt=x', '--out_dir=x']; exec(src[:i], g); known = {x.dest for x in g['p']._actions}
SUB_OPT = {'share_on', 'share_temp', 'share_warm', 'pair_k', 'tc_lr', 'enc_lr'}   # 각자 스위치(lam_share · paired · lam_tc · enc_unfreeze)가 0일 때만 쓰이는 값
out, drop = [], []
for k, v in d.items():
    if k not in known:
        assert k in SUB_OPT or v in (0, 0.0, '', False, None), f'꺼져 있지 않은 옵션이 없어짐: {k}={v}'
        drop.append(f'{k}={v}'); continue
    if isinstance(v, bool): out += [f'--{k}'] if v else []
    else: out.append(f'--{k}={v}')
for k in ('lam_share', 'paired', 'lam_tc', 'enc_unfreeze'): assert not d.get(k), k
print('\n'.join(out)); print('뺀 옵션 (S-3에서 꺼져 있던 것):', ' '.join(drop), file=sys.stderr)
P
  [ -s $A/enc/args.txt ] || { echo "인자 만들기 실패 — $(cat $A/enc/args_dropped.txt | tail -2)"; exit 1; }
  echo "DROP|$(cat $A/enc/args_dropped.txt)"
  echo "ARGS|$(tr '\n' ' ' < $A/enc/args.txt)"
  wait_gpu_free a28_enc
  (cd $W/run && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 && $CPU $PY $PR/train_prism.py $(cat $A/enc/args.txt) > $A/logs/enc.log 2>&1)
  [ -f $A/enc/model_final.pt ] || { echo "인코더 학습 실패 $(ts) — $(grep -a -m2 -E 'Error|Traceback' $A/logs/enc.log)"; exit 1; }
fi
echo "ENC|끝 $(ts) | $(grep -a '^\[val\]' $A/logs/enc.log | tail -1 | cut -c1-200)"
# ② 확인
for c in new p10; do ck=$A/enc/model_final.pt; [ $c = p10 ] && ck=$P10
  [ -f $A/check/$c.json ] || (cd $W/MinD-3D && $CPU $PY $PR/a28_enc_check.py $ck $DR $W/MinD-3D $TGT sub-0001 $A/check/$c.json 2>&1 | grep -aE "A28_ENC|Error|Traceback"); done
# ③ 토큰 · 성분 · 문장
[ $(ls $A/tok/test/tokens 2>/dev/null | wc -l) = 104 ] && [ $(ls $A/tok/train/tokens 2>/dev/null | wc -l) = 1300 ] || \
  (cd $W/MinD-3D && $CPU $PY $PR/g33_feat.py $A/enc/model_final.pt $DR $W/MinD-3D sub-0001 $A/tok/train $A/tok/test 2>&1 | grep -aE "G33_FEAT|Error|Traceback")
[ -f $A/tok/comp/sub-0001_keep/components.npz ] || (cd $W/MinD-3D && $CPU $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $A/enc/model_final.pt --out $A/tok/comp --subs sub-0001 --split test --save_tokens 0 2>&1 | grep -aE "Error|Traceback|저장|done" | tail -2)
[ -f $A/tok/comp_train/sub-0001_keep/components.npz ] || (cd $W/MinD-3D && $CPU $PY $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $A/enc/model_final.pt --out $A/tok/comp_train --subs sub-0001 --split train --save_tokens 0 2>&1 | grep -aE "Error|Traceback" | tail -2)
$CPU $PY $PR/a28_app.py $W $A/tok/comp_train/sub-0001_keep/components.npz $A/tok/comp/sub-0001_keep/components.npz $DR/annotations/core_test_list.txt $AXC $A/a_head.json $A/check/app.json || { echo "머리 a 실패"; exit 1; }
[ -f $AX ] || (cd $W/MinD-3D && $CPU $PY $PR/a28_ridge.py --repo $W/MinD-3D --data_root $DR --ckpt $A/enc/model_final.pt --prism $PR --app_npz $W/prism_a9/app_target_global.npz --out $A 2>&1 | grep -aE "A28_RIDGE|Error|Traceback")
[ -f $AX ] || { echo "릿지 a 없음"; exit 1; }; true || { echo "a 파일 실패"; exit 1; }
$CPU $PY $PR/text_prompts.py --comp $A/tok/comp/sub-0001_keep/components.npz --out $A/tok/prompt_text.json
echo "TOK|train $(ls $A/tok/train/tokens | wc -l) · test $(ls $A/tok/test/tokens | wc -l) | $(ts)"
# ④ LoRA — A28_WAIT_LOG가 있으면 그 판의 생성이 끝난 뒤 시작 (GPU 0 하나에 LoRA 둘 · LoRA + 생성이 겹치지 않게)
if [ -n "${A28_WAIT_LOG:-}" ] && [ ! -f $A/ft/ft_best.pt ]; then echo "WAIT|${A28_WAIT_LOG}의 GEN 기다림 $(ts)"; until grep -aq '^GEN|' $A28_WAIT_LOG; do sleep 120; done; echo "WAIT|끝 $(ts)"; fi
if [ ! -f $A/ft/ft_best.pt ]; then wait_gpu_free a28_lora
  mgpy $PR/v4_train.py train --cond tok --lora_r 64 --lora_alpha 64 --data $A/tok/train --z $W/prism_g33/z_off --train_list $W/prism_g28/lists/train_uids.txt --val_list $W/prism_g28/lists/val_uids.txt \
    --bs 4 --accum 2 --lr 1e-4 --lr_new 1e-4 --tok_noise 0 --p_uncond 0.1 --seed 1 --ema 0.999 --trellis_repo $TR \
    --steps 4000 --val_every 500 --save_best 1 --save "" --out $A/ft > $A/logs/lora.log 2>&1
  [ -f $A/ft/ft_best.pt ] || { echo "LoRA 실패 $(ts)"; exit 1; }
fi
echo "LORA|끝 $(ts) | 검증 최저 $(cat $A/ft/best.json 2>/dev/null)"
# ⑤ 생성
O=$A/gen/s1only_42
for try in 1 2 3; do [ $(ls $O/*/*.glb 2>/dev/null | wc -l) = 104 ] && break; wait_gpu_free a28_gen
  mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $A/tok/test/tokens --slat_text $A/tok/prompt_text.json --text_model $TM --seed 42 --ss_ft $A/ft/ft_best.pt \
    --a14_film $FILM --a14_a $AX --a14_sA 8 --out $O > $A/logs/gen.log 2>&1; done
echo "GEN|$(ls $O/*/*.glb 2>/dev/null | wc -l) / 104|$(ts)"
# ⑥ yawsel · 밝기 후처리 · 평가
Y=$A/yaw; ls $O/*/*.glb > $Y/list.txt
for try in 1 2; do [ $(ls $Y/render/*/11.png 2>/dev/null | wc -l) -ge 104 ] && break
  $CPU $FE_BLENDER -b -t 6 -P $FE/scripts/render.py -- --list $Y/list.txt --out_root $Y/render --res 512 --light 8000 --camera_dist 1.5 --fov 56 \
    --views $(seq -s, 0 30 330 | sed 's/\([0-9]*\)/\1:30/g') --metallic0 > $A/logs/yawrender.log 2>&1; done
[ -f $Y/yawsel.json ] || { wait_gpu_free a28_yaw; mgpy $PR/trellis_tools.py yawsel --trellis_repo $TR --frames $Y/render --pred $A/tok/test/tokens --out $Y --nview 12 2>&1 | grep -aE "YAWSEL_DONE|Error|없음"; }
[ -f $Y/yawsel.json ] || { echo "yawsel 없음 — 멈춤"; exit 1; }
AD=$A/pp NM=$NM bash $SD/a15/run_a15.sh base 1 $O $Y/yawsel.json 2>&1 | grep -aE "^(===|IT|EVAL)"
$PY $SD/../a19_ana.py --G $A/gen --app_npz $W/prism_a9/app_target_global.npz --frames $W/data/shape_targets/frames --test_list $DR/annotations/core_test_list.txt \
  --subs 1 --seeds 42 --r2 "full_s1_42=$NM,noP_s1_42=A19_noP_s1,noS_s1_42=A14S3_a14_s1,base_s1_42=a12_Rnb" --out $A/ana_r2.json 2>&1 | grep -aE "^\[Δr|DONE|Error"
echo "=== A28_END $(ts)"
