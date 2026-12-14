"""Select one real Qwen4 tensor for each Q8_0 matrix shape used by the kernel."""
from collections import defaultdict
from pathlib import Path
import struct
from sys import stdout

model = Path("/opt/llama/models")
files = sorted(model.glob("Qwen4-35B-A3B-UD-Q4_K_M-*-of-*.gguf"))
scalars = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
shapes = defaultdict(list)
for path in files:
    with path.open('rb') as f:
        assert f.read(4) == b"GGUF"
        def u32():
            return struct.unpack("<I", f.read(4))[0]
        def u64():
            return struct.unpack("<Q", f.read(8))[0]
        def string():
            return f.read(u64()).decode()
        def skip(typ):
            if typ == 8:
                f.seek(u64(), 1)
            elif typ == 9:
                element, n = u32(), u64()
                if element in scalars:
                    f.seek(scalars[element]*n, 1)
                else:
                    for _ in range(n):
                        skip(element)
            else:
                f.seek(scalars[typ], 1)
        assert u32() == 3
        tensors, metadata = u64(), u64()
        alignment = 32
        for _ in range(metadata):
            name, typ = string(), u32()
            if name == "general.alignment":
                alignment = u32()
            else:
                skip(typ)
        records = []
        for _ in range(tensors):
            name = string()
            dims = [u64() for _ in range(u32())]
            typ, off = u32(), u64()
            if typ == 8 and len(dims)==2 and dims[1]>=256:
                records.append((name,dims,off))
        data = (f.tell()+alignment-1)//alignment*alignment
    for name,dims,off in records:
        shapes[tuple(dims)].append((name,path,data+off))

for (width,rows), examples in sorted(shapes.items(), key=lambda item: -item[0][0]*item[0][1]):
    name,path,offset = examples[0]
    print(width,rows,offset,path,name,len(examples),sep="\t",file=stdout)
