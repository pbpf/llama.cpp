# Additional check on list inputs after reviewing the two implementations.
from pathlib import Path
import sys,resource,signal
sys.path.insert(0,str(Path(__file__).resolve().parent))
from blind import pairs
from code_checks import load_function
resource.setrlimit(resource.RLIMIT_FSIZE,(0,0))
resource.setrlimit(resource.RLIMIT_AS,(256*1024**2,)*2)
signal.alarm(3)
for j,t,a,b in pairs():
    if t['case']!='interval-code':continue
    for letter,ans in zip('AB',[a,b]):
        f=load_function(ans['content'],'merge_half_open')
        arg=[[3,4],[1,3]]
        res=f(arg)
        print(j,letter,'list inputs',arg,'output',res,'tuples',res==[(1,3),(3,4)])
