from pathlib import Path
import sys,os,json,subprocess,time,configparser,io
os.chdir(Path(__file__).resolve().parent)
import benchmark as b
alias=b.ALIAS
def presets(port):
    r=b.request(port,'v1/models',timeout=5)['data']
    result={}
    for m in r:
        cfg=configparser.ConfigParser(interpolation=None)
        cfg.read_string(m['status']['preset'])
        result[m['id']]=dict(cfg[m['id']])
    return result
