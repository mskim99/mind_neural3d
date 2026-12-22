# -*- coding: utf-8 -*-
# A43 150뷰 렌더 (5090): a03_render.py와 같은 카메라 · 시드(crc32(uid)) · 설정, 같은 Blender 스크립트(md5 50842ee8)
# 사용: python a43_render.py --uids <목록> --mesh <폴더: <syn>/<uid>/models/model_normalized.obj> --out <폴더> --ann core_train_list.txt --jobs 3
import os, sys, json, time, zlib, glob, argparse, subprocess, threading, queue
import numpy as np
p = argparse.ArgumentParser()
for k in ('uids', 'mesh', 'out', 'ann', 'blender', 'script'): p.add_argument('--' + k, required=True)
p.add_argument('--jobs', type=int, default=1); a = p.parse_args(); NV = 150
assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'GPU 0만'
SYN = {l.strip().split('/')[1]: l.strip().split('/')[0] for l in open(a.ann) if l.strip()}
def rad_inv(n):
    b, f = 0.0, 0.5
    while n: b += f * (n & 1); n >>= 1; f *= 0.5
    return b
def ham(i, n, off):
    u, v = i / n, rad_inv(i); u, v = (u + off[0]) % 1, (v + off[1]) % 1
    return [v * 2 * np.pi, np.arccos(1 - 2 * u) - np.pi / 2]
def views(uid):
    rng = np.random.default_rng(zlib.crc32(uid.encode())); off = (rng.random(), rng.random())
    return [{'yaw': ham(i, NV, off)[0], 'pitch': ham(i, NV, off)[1], 'radius': 2, 'fov': 40 / 180 * np.pi} for i in range(NV)]
def done(u): d = f'{a.out}/{u}'; return os.path.exists(f'{d}/transforms.json') and len(glob.glob(f'{d}/*.png')) == NV
CL = os.path.dirname(os.path.abspath(a.out)) + '/claim'; os.makedirs(CL, exist_ok=True)
U = [l.strip() for l in open(a.uids) if l.strip()]; Q = queue.Queue(); [Q.put(u) for u in U if not done(u)]; n0 = Q.qsize(); t0 = time.time(); K = [0]
print(f'=== A43 렌더 시작 {time.strftime("%H:%M:%S")} | {len(U)}개 중 남은 {n0} · 동시 {a.jobs}', flush=True)
def work():
    while True:
        try: u = Q.get_nowait()
        except queue.Empty: return
        if done(u): continue
        try: os.close(os.open(f'{CL}/{u}', os.O_CREAT | os.O_EXCL))   # 먼저 잡은 쪽만 렌더 (여러 개를 따로 띄울 때 · 다른 곳에 넘긴 물체는 미리 만들어 둠)
        except FileExistsError: print(f'SKIP|{u}|다른 쪽이 맡음', flush=True); continue
        t = time.time(); obj = f'{a.mesh}/{SYN[u]}/{u}/models/model_normalized.obj'
        r = subprocess.run([a.blender, '-b', '-P', a.script, '--', '--views', json.dumps(views(u)), '--object', obj, '--resolution', '512', '--output_folder', f'{a.out}/{u}', '--engine', 'CYCLES', '--save_mesh'], capture_output=True, text=True, errors='replace')
        K[0] += 1; el = time.time() - t0; ok = done(u)
        if not ok: os.remove(f'{CL}/{u}')
        if ok: open(f'{a.out}/{u}/OK', 'w').close()   # 다 된 물체 표시 (로컬 렌더와 같은 약속)
        print(f'{"R" if ok else "FAIL"}|{K[0]}/{n0}|{u}|{time.time() - t:.0f}s|평균 {el / K[0]:.1f}s/개|끝 {time.strftime("%m-%d %H:%M", time.localtime(time.time() + el / K[0] * (n0 - K[0])))}' + ('' if ok else '|' + (r.stdout[-300:] + r.stderr[-300:]).replace('\n', ' ')), flush=True)
T = [threading.Thread(target=work) for _ in range(a.jobs)]; [t.start() for t in T]; [t.join() for t in T]
print(f'=== A43_RENDER_DONE {time.strftime("%H:%M:%S")} | {time.time() - t0:.0f}s', flush=True)
