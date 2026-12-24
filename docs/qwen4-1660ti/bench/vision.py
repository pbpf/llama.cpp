"""Local image-input launcher. Run after text comparisons, never concurrently."""
import argparse
import gzip
from urllib.request import Request
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import signal
import socket
import subprocess
import threading
import time
from urllib.error import HTTPError

import ab
from benchmark import OPENER

ROOT = ab.D
BINARY = ROOT / 'build-fusion/bin/llama-server'
PROJ = Path(ab.MODEL).with_name('mmproj-F16.gguf')
NAME = 'Qwen4-35B-A3B-think'
PORT = 18081
PAPER = ROOT / 'stock/tools/mtmd/tests/test-1-positive.png'
SCENE = ROOT / 'stock/ui/apps/chat/tests/stories/fixtures/assets/1.jpg'


def verify_ui():
    req = Request(f'http://127.0.0.1:{PORT}/', headers={'Accept-Encoding':'gzip'})
    with OPENER.open(req,timeout=8) as http:
        data = http.read()
        if http.headers.get('Content-Encoding') == 'gzip':
            data = gzip.decompress(data)
        ui = [http.status,http.headers.get_content_type()]
        if ui!=[200,'text/html'] or b'<html' not in data.lower():
            raise RuntimeError('Invalid UI document')
        return ui


def query(label, image, prompt):
    pieces = []
    rec = {'case': label, 'prompt': prompt}
    if image:
        contents = image.read_bytes()
        mime = 'image/png' if image.suffix == '.png' else 'image/jpeg'
        url = 'data:' + mime + ';base64,' + base64.b64encode(contents).decode('ascii')
        pieces.append({'type': 'image_url', 'image_url': {'url': url}})
        rec.update(file=str(image.relative_to(ROOT)), sha256=hashlib.sha256(contents).hexdigest())
    pieces.append({'type': 'text', 'text': prompt})
    payload = dict(model=NAME, messages=[dict(role='user', content=pieces)],
                   temperature=0, seed=42, cache_prompt=False, max_tokens=768, stream=False)
    start = time.monotonic()
    try:
        response = ab.request(PORT, 'v1/chat/completions', payload, timeout=240)
    except HTTPError as ex:
        ab.log('HTTP error', ex.code, ex.read(512))
        raise
    choice = response['choices'][0]
    # Retain the final answer only.
    answer = (choice['message'].get('content') or '').split('</think>')[-1].strip()
    rec.update(seconds=round(time.monotonic()-start,3), answer=answer,
               finish=choice['finish_reason'], timings=response['timings'])
    ab.log(label, rec['seconds'], rec['finish'], answer[:250])
    return rec


def check():
    data = []
    data.append(query('ocr', PAPER, '请只抄录这篇报道的英文标题和作者全名，不用翻译，不要抄正文。'))
    data.append(query('scene', SCENE, '请用一句中文描述照片中的前景和远处的景色。'))
    data.append(query('text', None, '请计算 37 加 46 的结果，只返回阿拉伯数字。'))
    title = re.sub('[^a-z ]', '', ' '.join(data[0]['answer'].lower().split()))
    data[0]['pass'] = ('a powdery surface is closely explored' in title and 'john noble wilford' in title)
    data[1]['pass'] = all(any(w in data[1]['answer'] for w in group)
                          for group in [('岩','石','崖'), ('水','河','湖','峡湾','海','江'), ('山','岭','峰')])
    data[2]['pass'] = data[2]['answer'].strip('。 .') == '83'
    return data


def run(test):
    env = ab.clean_environment()
    candidate, *options = (ROOT/'candidate.txt').read_text().strip().split(':')
    if candidate != 'F':
        raise RuntimeError('Selected build is not the fusion profile')
    for opt in options:
        k,v = opt.split('=',1)
        if not k.startswith(('LLAMA_MOE_', 'GGML_', 'QWEN4_')) or not v.isdecimal():
            raise ValueError(k)
        env[k] = v
    env['PORT'] = str(PORT)
    files = [BINARY, Path(ab.MODEL), Path(ab.MODEL.replace('00001-of-00002','00002-of-00002')), PROJ]
    for path in files+([PAPER,SCENE] if test else []):
        if not path.is_file():
            raise FileNotFoundError(path)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', PORT))
    cmd = ['/bin/bash', str(ROOT/'bench/serve-vision.sh'), str(BINARY), ab.MODEL, str(PROJ)]
    stamp = time.strftime('%Y%m%d-%H%M%S')
    key = 'vision-' + stamp
    logfile = ab.LOG / (key+'.server.log')
    gpu_path = ab.LOG / (key+'.gpu.csv')
    result = dict(tag=key, model=NAME, projector=str(PROJ), bytes=PROJ.stat().st_size)
    stop = threading.Event()
    abort = threading.Event()
    proc = watcher = monitor = None
    ab.log('将暂时卸载空闲模型，收到 8081 加载请求或按 Ctrl+C 后退出。日志', logfile)
    with ab.exclusive(), logfile.open('x') as out, gpu_path.open('x') as samples:
        try:
            start = time.monotonic()
            if test:
                monitor = subprocess.Popen([ab.SMI,'--query-gpu=memory.used,temperature.gpu',
                                    '--format=csv,noheader,nounits','-lms','200'], stdout=samples)
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=out, stderr=out, start_new_session=True)
            watcher = threading.Thread(target=ab.watch, args=(proc, stop, abort), daemon=True)
            watcher.start()
            ab.wait_ready(proc, PORT)
            result['load_seconds'] = round(time.monotonic()-start,3)
            result['libs'] = ab.verify_libraries(proc, BINARY)
            result['cmd'] = Path(f'/proc/{proc.pid}/cmdline').read_bytes().decode().split('\0')[:-1]
            props = ab.request(PORT,'props', timeout=8)
            result['modalities'] = props['modalities']
            result['ctx'] = ab.request(PORT,'slots', timeout=8)[0]['n_ctx']
            if not props['modalities']['vision'] or result['ctx'] != 131072:
                raise RuntimeError('Unexpected modalities or context')
            result['ui'] = verify_ui()
            ab.log('图文模型已就绪', f'http://127.0.0.1:{PORT}/', ab.gpu())
            if test:
                result['checks'] = check()
                result['libs'] = ab.verify_libraries(proc, BINARY)
            else:
                while proc.poll() is None:
                    time.sleep(.4)
                if not abort.is_set():
                    raise RuntimeError(f'UI exited unexpectedly, see {logfile}')
        finally:
            stop.set()
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if watcher:
                watcher.join(timeout=4)
            if monitor:
                monitor.terminate()
                monitor.wait(timeout=5)
                samples.flush()
                result['peak_mib'] = max([int(row.split(',')[0]) for row in gpu_path.read_text().splitlines()
                                          if row.split(',')[0].isdigit()] or [0])
                (ab.LOG/(key+'.json')).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    if test:
        (ROOT/'vision.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
        ab.log('显存峰值 MiB',result['peak_mib'],'检查结果',[(r['case'],r['pass']) for r in result['checks']])
        if not all(r['pass'] for r in result['checks']):
            raise SystemExit('Review the checks in vision.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='独立图文界面，仅在 8081 空闲时临时借用 GPU，退出时恢复模型。')
    parser.add_argument('--test',action='store_true',help='运行报纸、风景和纯文本三项自检后退出')
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    for sig in (signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,ab.interrupt)
    try:
        run(parser.parse_args().test)
    except KeyboardInterrupt:
        ab.log('已退出独立界面')
