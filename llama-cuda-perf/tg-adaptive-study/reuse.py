"""Measure what the position in the eight returned expert IDs predicts."""
import sys,struct,collections
def measure(filename):
    rows=collections.defaultdict(list)
    with open(filename,'rb') as f:
        while data:=f.read(16):
            fresh,tag,layer,count=struct.unpack('<4i',data)
            ids=struct.unpack(f'<{count}i',f.read(4*count))
            if tag>=0:rows[tag,layer].append(ids)
    for horizon in [1,4,16]:
        freq=[0]*8
        for data in rows.values():
            assert len(data)==191
            for start,row in enumerate(data[:-horizon]):
                targets=data[start+horizon]
                for pos,e in enumerate(row):freq[pos]+=e in targets
        print(filename,'lag',horizon,*(round(100*s/(191-horizon)/len(rows),1) for s in freq))
if __name__=='__main__':
    for f in sys.argv[1:]:measure(f)
