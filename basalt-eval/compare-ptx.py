from pathlib import Path
import re,collections
for cc in [75,120]:
    src=Path(f'dense_tc-sm{cc}.ptx').read_text()
    bodies=re.findall(r'^(?:\.visible )?\.entry\s+([^ (]+).*?^\{(.*?)^\}',src,re.S|re.M)
    assert len(bodies)==src.count('.entry ') and len(bodies)>0
    clean=[' '.join(re.sub(r'//[^\n]*','',v).split()) for k,v in bodies]
    print('SM',cc,'entries',len(bodies),'trap-only',clean.count('trap; ret;'),'return-only',clean.count('ret;'),'MMA ops',src.count('mma.sync.'))
