# -*- coding: utf-8 -*-
# E-1 (12-01, 사용자 확인 14:51): 평가 정답 이미지 후보 (B) = 자극 영상 프레임 — test 104 × 6뷰
#  camera_pose.zip 확인: 영상 192프레임 = 방위 1.875° 간격 한 바퀴, 거리 1.5, 고도 30° → 프레임 0 · 32 · 64 · 96 · 128 · 160 = 방위 0 · 60 · … · 300° (평가 R2 6뷰와 같은 카메라)
#  영상 1024² · 흰 배경 → 그대로 PNG(RGB) <out>/<uid>/<k>.png (k = 0..5, 프레임 32k) — 평가 GT(gt_render/R2/<uid>/<k>.png)와 같은 이름 · 크기
import os, sys, zipfile, tempfile, cv2
SH = r'C:\Users\jinsw712\Desktop\Files\EEG\DataSet\MinD-3D++\fMRI-Shape'; OUT = sys.argv[1]
TE = [l.strip() for l in open(os.path.join(SH, 'annotations', 'core_test_list.txt')) if l.strip()]; z = zipfile.ZipFile(os.path.join(SH, 'stimuli.zip')); FR = [32 * k for k in range(6)]; n = 0
for k in TE:
    u = k.split('/')[-1]; od = os.path.join(OUT, u); os.makedirs(od, exist_ok=True)
    t = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False); t.write(z.read(f'stimuli/{k}.mp4')); t.close()
    c = cv2.VideoCapture(t.name); i = 0
    while i <= FR[-1]:
        ok, f = c.read()
        if not ok: break
        if i in FR: ok2, buf = cv2.imencode('.png', f); buf.tofile(os.path.join(od, f'{FR.index(i)}.png')); n += 1
        i += 1
    c.release(); os.remove(t.name)
print('E1_FRAMES', n, '/', 6 * len(TE))
