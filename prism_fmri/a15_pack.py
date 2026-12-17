# 5090에서: 피험자별 stim · gt · old · new R2 0번 뷰를 test 키로 모음 → prism_a15/qual_sub/s<k>
import os, sys, shutil
FE = "/home/oem/jhj/fair_eval/fair_eval"; W = "/home/oem/jhj/MinD-3D++"
keys = [l.strip().split("/")[1] for l in open(f"{FE}/core_test_list.txt") if l.strip()]
old = lambda s: {"1": "a03_base_s42", "7": "g33_s7_lora", "8": "g33_s8_lora"}.get(s, f"A15_b0_s{s}")
new = lambda s: "a12_Rnb" if s == "1" else f"A15_nb_s{s}"
for s in sys.argv[1].split(","):
    O = f"{W}/prism_a15/qual_sub/s{s}"; src = {"stim": f"{W}/data/shape_targets/frames", "gt": f"{FE}/gt_render/R2", "old": f"{FE}/out/{old(s)}/render_R2", "new": f"{FE}/out/{new(s)}/render_R2"}; miss = 0
    for d, r in src.items():
        os.makedirs(f"{O}/{d}", exist_ok=True); L = os.listdir(r)
        for k in keys:
            c = [x for x in L if x.startswith(k[:30])]
            if c: shutil.copy(f"{r}/{c[0]}/0.png", f"{O}/{d}/{k}.png")
            else: miss += 1
    shutil.copy(f"{FE}/core_test_list.txt", f"{O}/test_list.txt"); print(s, "miss", miss)
