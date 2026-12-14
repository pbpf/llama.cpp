from pathlib import Path
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
import re,json,hashlib
base=Path(__file__).resolve().parents[3]
file=base/'qwen4-35B-A3B in 1660ti using llama.cpp 调优.md'
photo=base/'qwen4-1660ti-8081.gif'
s=file.read_text()
title,body=s.split('\n',1)
assert title=='# '+file.stem
body=body.strip()+'\n'
ref=r'!\[[^\]]*\]\(\./'+re.escape(photo.name)+r'\)'
assert len(re.findall(ref,body))==1 and photo.read_bytes()[:6]==b'GIF89a'
marker='QWEN4GIFPLACEHOLDER1660TI'
body=re.sub(ref,marker,body)
Path('article.md').write_text(body)
render=MarkdownIt('commonmark',{'html':False}).enable('table')
html=render.render(body)
tree=BeautifulSoup(html,'html.parser')
assert len(tree.find_all('table'))==2
assert len(tree.find_all('h2'))==6
records={'title':file.stem,'gif':photo.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'marker':marker,'links':[a['href'] for a in tree.find_all('a')],'subtitles':[n.get_text() for n in tree.find_all('h2')],'blocks':[], 'code':[t.get_text() for t in tree.find_all('pre')]}
for node in tree.find_all(recursive=False):
  if node.name=='table':
    for tr in node.find_all('tr'):records['blocks'].append([tr.name,tr.get_text('',strip=True)])
  else:records['blocks'].append([node.name,node.get_text().strip()])
Path('spec.json').write_text(json.dumps(records,ensure_ascii=False,indent=1))
Path('article.html').write_text(html)
print({k:len(records[k]) for k in ('blocks','code','subtitles','links')})
print([len(t.find_all('tr')) for t in tree.find_all('table')],len(body),'characters')
print([line for line in body.splitlines() if line.startswith('```')])
