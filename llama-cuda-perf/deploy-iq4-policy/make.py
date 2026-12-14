from pathlib import Path
import os,shutil
os.umask(0o077)
s=Path('../deploy-iq4-xs/deploy.py').read_text()
s=s[:s.index('def weights(')]+'''def weights(variant):
    return sorted((opt/'lib/llama.cpp/models').glob('Qwen4-35B-A3B-UD-IQ4_XS-0000?-of-00002.gguf'))
'''+s[s.index('def config_ok('):s.index('def main(action):')]
s=s.replace('90-qwen4-iq4-xs.conf','95-iq4-guard.conf').replace('    check(all(environ.get(k)==v','    if drop.exists():opts["GGML_CPU_SINGLE_TOKEN_EXPERT_THREADS"]="6"\n    check(all(environ.get(k)==v')
s=s.replace("    if variant=='new':expect['--reasoning']='on'","    expect['--reasoning']='on'\n    if variant=='new':expect.update({'--threads':'6','--moe-cache-mib':'1280'})")
s=s.replace("    elif drop.exists():","    elif drop.exists():")
Path('service.py').write_text(s)
