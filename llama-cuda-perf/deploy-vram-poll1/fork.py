import subprocess, os, urllib.request as u, urllib.error as err, json
os.environ.update(https_proxy='http://127.0.0.1:3128', GIT_TERMINAL_PROMPT='0',GIT_ASKPASS='/bin/false')
def request(path,token,data=None):
    req=u.Request('https://api.github.com/'+path,data=None if data is None else json.dumps(data).encode(),headers={'Accept':'application/vnd.github+json','Authorization':'Bearer '+token, 'Content-Type':'application/json'})
    try:
        with u.urlopen(req,timeout=18) as r:
            return r.status,json.load(r)
    except err.HTTPError as e: return e.code,{}
cp=subprocess.run(['git','credential','fill'],input='protocol=https\nhost=github.com\n\n',capture_output=True,text=True,timeout=15)
helper=next((line.split('=',1)[-1] for line in cp.stdout.splitlines() if line.startswith('password=')),'')
for k,token in [('GitHub',os.getenv('GITHUB_PERSONAL_ACCESS_TOKEN','').strip()),('Git credential helper',helper)]:
    if not token:
        print(k,'unavailable')
        continue
    status,who=request('user',token); print(k,status,who.get('login',''))
    if who.get('login')!='pbpf': continue
    status,repo=request('repos/pbpf/llama.cpp',token)
    if status==404:
        status,repo=request('repos/ggml-org/llama.cpp/forks',token,{'default_branch_only':True})
    print(status,repo.get('full_name'),repo.get('fork'),repo.get('parent',{}).get('full_name'))
    if status in (200,202):break
