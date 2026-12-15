#!/bin/bash
# 12-15: 학습이 끝나면 검증 최저 가중치를 in/에 두고 생성 대기열 일꾼을 띄움. GPU 0 = A05 어댑터 두 개 끝 뒤, GPU 3 = A03 외형 LoRA 끝 뒤
W=~/neuro3d_work/jhj/MinD-3D++; A3=$W/prism_a03; A5=$W/prism_a05; mkdir -p $A5/in $A3/in
if [ "$GPU" = 0 ]; then
  until grep -q '^=== 끝' $A5/logs/train.log 2>/dev/null; do sleep 60; done
  cp $A5/app_lr1e-6/adapter_best.pt $A5/in/ad_app.pt; cp $A5/sh_lr1e-6/adapter_best.pt $A5/in/ad_sh.pt
  echo "A05 어댑터 준비 $(date '+%m-%d %H:%M:%S') app $(cat $A5/app_lr1e-6/best.json) $(md5sum $A5/in/ad_app.pt | cut -c1-8) · sh $(cat $A5/sh_lr1e-6/best.json) $(md5sum $A5/in/ad_sh.pt | cut -c1-8)"
else
  until [ -f $A3/ft2/app_lr1e-5/ft_4000.pt ] && grep -q '^=== 끝' $A3/logs/ft2_app.log 2>/dev/null; do sleep 60; done
  cp $A3/ft2/app_lr1e-5/ft_best.pt $A3/in/ft_app.pt
  echo "A03 외형 LoRA 준비 $(date '+%m-%d %H:%M:%S') $(cat $A3/ft2/app_lr1e-5/best.json) $(md5sum $A3/in/ft_app.pt | cut -c1-8)"
fi
GPU=$GPU bash $W/mind_neural3d/prism_fmri/scripts/run_gen_queue_4090.sh
