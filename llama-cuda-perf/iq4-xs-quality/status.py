from pathlib import Path
import json,time,datetime,sys,collections
from blind import pairs, read
def status():
    print(datetime.datetime.now().isoformat(timespec='seconds'),Path('running.txt').read_text().strip())
    for f in ['qk','iq']:
        data=read(f)
        if not data:continue
        print(f,len(data),collections.Counter((r['mode'],r['finish'],r['reason_chars']>0) for r in data.values()), 'empty', sum(not r['content'] for r in data.values()))
    print('paired',sum(1 for _ in pairs()))
    if list(Path('.').glob('*.after')):print(Path('run.log').read_text().splitlines()[-4:])
if __name__=='__main__':
    end=time.monotonic()+float(sys.argv[1] if len(sys.argv)>1 else 0)
    while time.monotonic()<end:
        if list(Path('.').glob('*.after')):break
        if len(sys.argv)>2 and sum(1 for _ in pairs())>=int(sys.argv[2]):break
        time.sleep(min(3,max(0,end-time.monotonic())))
    status()
