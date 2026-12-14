import json,re
from blind import pairs
def unique(pairs):
    d=dict(pairs)
    if len(d)!=len(pairs):raise ValueError('Repeated JSON key')
    return d
def same(a,b):
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],v) for k,v in b.items())
    if isinstance(a,list):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b
def check(item,r):
    n=item['case']
    ans=r['content'].replace('\r\n','\n')
    if n in ('json-sum','long-records'):
        try:x=json.loads(ans,object_pairs_hook=unique)
        except ValueError:return 'invalid JSON'
        return 'ok' if same(x,item['reference']) else 'mismatch'
    if n=='table-constraint':return 'ok' if ans==item['reference'] else 'mismatch'
    if n=='missing-evidence':
        rows=ans.splitlines()
        return 'ok' if len(rows)==3 and all(row.startswith(k) for k,row in zip(['流量','温度','因果'],rows)) else 'mismatch'
    return None
if __name__=='__main__':
    for i,t,a,b in pairs():
        if check(t,a):print(i,check(t,a),check(t,b))
