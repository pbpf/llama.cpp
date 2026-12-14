import re
from sparse import *

def config():
    name='mmq-config-pascal-dp4a.cuh'
    s=contents(name)
    # Preserve 64 output rows and prompt tile width. Four warps each handle
    # more output accumulators while cutting the number of threads per CTA.
    pattern=r'(CASE\(GGML_TYPE_(?:IQ4_XS|Q4_0), )256, 2, 64,(\s+(?:8|16|24|32),)'
    s,n=re.subn(pattern,r'\g<1>128, 4, 64,\2',s)
    assert n==14,n
    return {name:s}

if __name__=='__main__':
    units=['mmq.cu']+[f'template-instances/mmq-instance-{typ}.cu' for typ in ['iq4_xs','q4_0']]
    cuda('qsa4cta','qsa4',config(),units)
