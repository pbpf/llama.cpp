"""Compile one upstream Qwen4 kernel for the local target, apart from the supported build."""
import shlex,subprocess,sys
from pathlib import Path
kernel=sys.argv[1] if len(sys.argv)>1 else 'dense_tc'
target=f'CMakeFiles/model_qwen4exp_kernels.dir/src/models/qwen4exp/kernels/{kernel}.cu.o'
line=subprocess.check_output(['ninja','-C','cpu-diag','-t','commands',target],text=True).splitlines()[-1]
cmd=shlex.split(line)
cmd=cmd[:cmd.index('-MD')]+cmd[cmd.index('-x'):]
cmd=[arg.replace('compute_120','compute_75').replace('sm_120','sm_75').replace('BASALT_CUDA_CC=120','BASALT_CUDA_CC=75') for arg in cmd]
cmd[-1]=kernel+'-sm75.o'
assert cmd[0]=='/usr/local/cuda-13.0/bin/nvcc' and cmd[-2]=='-o'
print(shlex.join(cmd),flush=True)
sys.exit(subprocess.call(cmd))
