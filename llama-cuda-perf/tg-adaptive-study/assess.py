from pathlib import Path
from score import *
def segment(label):
    candidate=int('-B' in label)
    mode='1 0 0 0 0 0 0\n' if candidate else '0 0 0 0 0 0 0\n'
    with open(label+'.input','rb') as f:
        heads=[]
        while head:=f.read(16):
            r=struct.unpack('4i',head)
            f.seek(4*r[-1],1)
            if r[1]>=0:heads.append(r)
    result=subprocess.run(['./replay',label+'.input','check'],input=mode,text=True,capture_output=True,check=True)
    decisions=[tuple(map(int,line.split())) for line in result.stderr.splitlines()]
    assert len(decisions)==len(heads)==4*40*191
    for j in range(4):
        q=decisions[j*40*191:(j+1)*40*191]
        assert all(x[0]==j and x[1]==i%40 for i,x in enumerate(q))
        hit=st.mean(x[2] for x in q)*12.5
        by_m=[sum(x[4] for x in q if 8-x[2]==m)/max(1,sum(1 for x in q if 8-x[2]==m)) for m in range(9)]
        print(label,cases[j],round(hit,2),[round(x,2) for x in by_m])
if __name__=='__main__':
    for l in sys.argv[1:]:segment(l)
