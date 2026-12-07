#!/bin/bash
# G-12 ③ ~ ⑤ (학습 뒤): 1번 test 104 추론(6뷰 토큰 [6, 1374, 1024]) → 진단(정답 6뷰와 토큰 손실, P-9 프레임 0판과 같은 식) → 생성(형상 = 예측 6뷰 다중 이미지 stochastic, 외형 = E-2와 같은 문장 · 조향 · seed 42)
#  생성은 GPU 0 · 3에 반씩, GPU마다 다른 잠금. 1단계 점유 저장 + TRELLIS 렌더 0 · 45 → IoU(E-2와 같은 식) → 다섯 물체 GPU 렌더 [E-2 · G-12] → sha256
# 사용: nohup bash run_g12_post_4090.sh > $W/logs/g12_post.log 2>&1 &
SD=$(cd "$(dirname "$0")" && pwd); GPU=0 source $SD/common.sh || exit 1
G=$W/prism_g12; E=$W/prism_e2; CK=$G/run/model_final.pt; DR=$W/data/fMRI-Shape; TR=$MG/repo/third_party/TRELLIS; TM=microsoft/TRELLIS-text-base
mgpy() { (cd $MG && source $MG/mg_guard.sh > /dev/null && export HF_HUB_OFFLINE=1 && python "$@"); }
[ -f $CK ] || { echo "체크포인트 없음 — 멈춤"; exit 1; }
for g in 0 3; do [ -z "$(CUDA_VISIBLE_DEVICES=$g others_on_gpu)" ] || { echo "GPU $g에 다른 사람 — 멈춤"; exit 1; }; done
echo "=== G-12 추론 · 생성 시작 $(date '+%m-%d %H:%M:%S') | 코드 $(cd $PR && git log -1 --format=%h) | 디스크 $(df -h $W | tail -1 | awk '{print $4}')"
I=$G/infer_test/sub-0001_keep
[ $(ls $I/tokens 2>/dev/null | wc -l) -ge 104 ] || (cd $W/MinD-3D && $W/venv/bin/python $PR/infer_prism.py --repo $W/MinD-3D --data_root $DR --ckpt $CK --subs sub-0001 --split test --perceptive keep --out $G/infer_test) 2>&1 | grep -aE "범주 정확도|Error"
$W/venv/bin/python - $I $W/prism_g10b/infer_test/sub-0001_keep $G/dv $W/data/shape_targets/dino $G/diag.json <<'PY'
import sys, os, json, numpy as np, torch
I, P9, DV, D0, O = sys.argv[1:]; U = sorted(f[:-4] for f in os.listdir(f'{I}/tokens'))
def L(p, t):
    p, t = torch.from_numpy(p).float(), torch.from_numpy(t).float()
    return float(((p - t) ** 2).mean()), float((1 - torch.nn.functional.cosine_similarity(p, t, dim=-1)).mean())
R = {}
for u in U:
    p6 = np.load(f'{I}/tokens/{u}.npy'); t6 = np.stack([np.load(f'{DV}/v{k}/{u}.npy') for k in range(2, 8)]); p0 = np.load(f'{P9}/tokens/{u}.npy'); t0 = np.load(f'{D0}/{u}.npy')
    R[u] = {'g12_6v': L(p6, t6), 'g12_view': [L(p6[j], t6[j]) for j in range(6)], 'p9_f0': L(p0, t0), 'p9_vs_6v': L(np.repeat(p0[None], 6, 0), t6)}
m = lambda k: np.mean([R[u][k] for u in U], 0)
S = {'n': len(U), 'shape': list(p6.shape), 'G-12 예측 6뷰 vs 정답 6뷰 (MSE, 1−cos)': m('g12_6v').tolist(), 'P-9 예측 프레임 0 vs 정답 프레임 0': m('p9_f0').tolist(),
     'P-9 예측 프레임 0 vs 정답 6뷰 (같은 토큰 6번)': m('p9_vs_6v').tolist(), 'G-12 뷰별 (MSE, 1−cos)': m('g12_view').tolist()}
json.dump({'summary': S, 'per_obj': R}, open(O, 'w'), indent=1, ensure_ascii=False); print('DIAG', json.dumps(S, ensure_ascii=False))
PY
ls $I/tokens | sed 's/\.npy$//' > $G/all.txt; split -n l/2 -d $G/all.txt $G/half_
for g in 0 3; do h=$G/half_0$([ $g = 0 ] && echo 0 || echo 1)
  (export CUDA_VISIBLE_DEVICES=$g GEN_LOCK=$G/gen_gpu$g.lock; mgpy $PR/trellis_tools.py gen --trellis_repo $TR --pred $I/tokens --gen_names $h --slat_text $E/in/prompt_text.json --slat_steer $E/in/steer.json --text_model $TM --seed 42 --save_occ 1 --snap 0,45 --out $G/gen > $G/logs/gen_gpu$g.log 2>&1) &
done; wait
grep -ahE "GEN_DONE|Error|Traceback" $G/logs/gen_gpu*.log | sort | uniq -c; echo "GEN|$(ls $G/gen/*/*.glb | wc -l)|$(date '+%H:%M:%S')"
mgpy $E/iou_occ.py $G/iou.json "e2=$E/ss/occ/{u}.npy" "g12=$G/gen/{u}/occ.npy" 2>&1 | grep -aE "^e2|^g12|Error"
cut -f1 $W/prism_g11/fig5.txt > $G/fig5_uid.txt
mgpy $PR/g9_glbsnap.py --dirs e2=$E/gen,g12=$G/gen --names $G/fig5_uid.txt --out $G/snap 2>&1 | tail -1
(cd $G/gen && sha256sum */*.glb > $G/glb.sha256); echo "=== G12_POST_DONE $(date '+%m-%d %H:%M:%S') | GLB $(wc -l < $G/glb.sha256)"
