from pathlib import Path
import sys,subprocess,os,json,threading,time
sys.path.insert(0,'../tg-vram-study')
import benchmark as b
folder=Path('../llama.cpp-qwen4-1660ti/docs/qwen4-1660ti')
assert b.production_is_idle() and b.gpu_memory('/usr/local/bin/nvidia-smi') < 110
port=b.port_number()
env=b.clean_environment()
env['PORT']=str(port)
stop=threading.Event()
with open('public-command.log','w') as f:
    server=subprocess.Popen(['bash',str(folder/'serve.sh'),'/opt/llama/bin/llama-server',b.MODEL],env=env,stdout=f,stderr=subprocess.STDOUT)
    try:
        threading.Thread(target=b.watch_production,args=(server,stop),daemon=True).start()
        b.wait_ready(server,port)
        rt=json.load(open('../tg-vram-study/poll1-new2.runtime.json'))
        actual=Path(f'/proc/{server.pid}/environ').read_text().split('\x00')
        for k,v in rt['env'].items():
            if k.startswith(('GGML','LLAMA_')):assert k+'='+v in actual,k
        print('Ready, matched tuning environment',flush=True)
        subprocess.run(['/usr/bin/python3','-B',str(folder/'long_prompt.py')],check=True,env=env)
    finally:
        stop.set()
        server.terminate()
        try:server.wait(timeout=20)
        except subprocess.TimeoutExpired:server.kill();server.wait()
