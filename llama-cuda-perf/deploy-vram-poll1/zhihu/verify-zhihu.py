from pathlib import Path
from bs4 import BeautifulSoup
from urllib.parse import urlparse,parse_qs,unquote
import sys,json,re,unicodedata
expected=json.loads(Path('spec.json').read_text())
src=json.loads(Path(sys.argv[1]).read_text())
doc=BeautifulSoup(src['html'],'html.parser')
def norm(text):
    return re.sub('[\\s\u200b\u200c\u200d\ufeff\u00ad]+','',unicodedata.normalize('NFKC',text).replace('⁄','/'))
def real(url):
    obj=urlparse(url)
    if obj.netloc=='link.zhihu.com':return parse_qs(obj.query).get('target',[''])[0]
    return url
links=[real(a['href']) for a in doc.find_all('a',href=True)]
missing_links=[u for u in expected['links'] if u not in links]
print('title',src['title']==expected['title'],'headings',len(doc.find_all(['h2','h3'])),'tables',len(doc.find_all('table')),'pre',len(doc.select('pre[data-block=true]')),'links',len(links),'missing',len(missing_links))
print('images',[(urlparse(i.get('src','')).netloc,i.get('alt','')[:12],i.get('width','')) for i in doc.find_all('img')][:6])
target=norm(doc.get_text(''))
ptr=0
failed=[]
for k,(tag,s) in enumerate(expected['blocks']):
    if expected['marker'] in s: continue
    t=norm(s)
    index=target.find(t,ptr)
    if index<0:
        failed.append((k,tag,s[:28]))
    else:ptr=index+len(t)
print('blocks missing or out of order',len(failed),failed[:12])
print('marker',expected['marker'] in target,'relative image',expected['gif'] in target)
if missing_links:print('missing urls',missing_links)
print('caption', '原速播放24.2秒' in target)
