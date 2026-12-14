from pathlib import Path
import sys
from analyze import data

candidate=sys.argv[1]
cache=int(sys.argv[2])
threads=int(sys.argv[3]) if len(sys.argv)>3 else 6
worker={6:'six',7:'seven',8:''}[threads]
available=list(data())
seen={row['label'] for row in available}
run=[f'final{worker}{i}-{cache}-32-{candidate}' for i in range(1,6)]
ctrl=[f'finalsix{i}-1280-32-guard' for i in range(1,4)]
order=[run[0],ctrl[0],run[1],run[2],ctrl[1],run[3],ctrl[2],run[4]]
order.append(f'fixed{worker}1-{cache}-32-{candidate}')
assert all(x not in seen and not Path(x+'.monitor').exists() for x in order)
assert Path(candidate,'lib/libllama.so.1.1.1').is_file()
Path('confirm-plan.txt').write_text('\n'.join(order)+'\n')
