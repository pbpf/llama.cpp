import struct,sys
def n(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def st():return f.read(n('Q')).decode()
tp={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
def val(t):
 if t==8:return st()
 if t==9:
  kind=n('I');sz=n('Q')
  if kind in tp:f.seek(sz*struct.calcsize('<'+tp[kind]),1)
  else:
   for _ in range(sz):val(kind)
  return '<array of %i>'%sz
 return n(tp[t])
for p in sys.argv[1:]:
 with open(p,'rb') as f:
  assert f.read(4)==b'GGUF' and n('I')==3
  nt,nk=n('Q'),n('Q')
  for _ in range(nk):
   k=st();v=val(n('I'))
   if k.startswith('clip.') or k in ('general.name','general.architecture','qwen4exp.embedding_length','qwen4exp.ple.image_token_id','general.file_type') or 'image' in k:print(k,str(v)[:100])
  for _ in range(nt):
   k=st();s=tuple(n('Q')for i in range(n('I')));t=n('I');off=n('Q')
   if k.startswith('mm.'):print(k,s,t)
