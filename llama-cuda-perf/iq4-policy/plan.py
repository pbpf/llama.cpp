from pathlib import Path
import sys
workers={'6':'six','7':'seven','8':'','9':'nine','10':'ten','11':'eleven','12':'twelve'}
w=workers[sys.argv[1]]
plan=[f'final{w}1-1280-32-guard','final1-896-32-base',f'final{w}2-1280-32-guard',f'final{w}3-1280-32-guard','final1-1280-32-base',f'final{w}4-1280-32-guard','final2-896-32-base',f'final{w}5-1280-32-guard','fixed1-896-32-base',f'fixed{w}1-1280-32-guard']
assert all(not Path(n+'.monitor').exists() for n in plan)
Path('validation.txt').write_text('\n'.join(plan)+'\n')
