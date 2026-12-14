from pathlib import Path
import os
import shutil
import subprocess
import sys

here=Path(__file__).resolve().parent
os.chdir(here)
cpu_name, cuda_name=sys.argv[1:]
dest=Path(cpu_name+cuda_name)
assert not dest.exists()
shutil.copytree(cpu_name,dest,symlinks=True)
shutil.copy2(Path(cuda_name,'lib/libggml-cuda.so.1.2.0'),dest/'lib/libggml-cuda.so.1.2.0')
patch=dest.with_suffix('.patch')
patch.write_bytes(Path(cpu_name+'.patch').read_bytes() + Path('obj',cuda_name,'cuda.patch').read_bytes())
subprocess.run(['git','-C','../llama.cpp-qwen4-1660ti','apply','--check',str(patch.resolve())],check=True)
