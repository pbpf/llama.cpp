from pathlib import Path
import subprocess,hashlib
def patch(a,b,reps):
    x=Path(a).read_text()
    for i,j in reps:
        assert x.count(i)==1,i
        x=x.replace(i,j)
    Path(b).write_text(x)
patch('suite.py','team-suite.py',[('observe-io.py','observe-team.py'),('method.sha256','teams.sha256')])
patch('observe-io.py','observe-team.py',[('test.sh','test-team.sh')])
patch('test.sh','test-team.sh',[('bash run.sh','bash run-team.sh')])
patch('run.sh','run-team.sh',[('bash bench.sh','bash bench-team.sh')])
patch('bench.sh','bench-team.sh',[('env -i ','''case "${label%%-*}" in
 six*|finalsix*|fixedsix*|probesix*) team=6 ;;
 seven*|finalseven*|fixedseven*|probeseven*) team=7 ;;
 nine*|finalnine*|fixednine*|probenine*) team=9 ;;
 ten*|finalten*|fixedten*|probeten*) team=10 ;;
 eleven*|finaleleven*|fixedeleven*|probeeleven*) team=11 ;;
 twelve*|finaltwelve*|fixedtwelve*|probetwelve*) team=12 ;;
 *) team=8 ;;
esac
env -i '''),('benchmark.py','bench-team.py'),('--expert-threads 8','--expert-threads "$team"')])
patch('benchmark.py','bench-team.py',[('    base = BASE.copy()', '''    base = BASE.copy()
    assert args.expert_threads in range(6,13)
    base[base.index("--threads")+1]=str(args.expert_threads)'''),('            re_env=reference["env"].copy()', '''            re_env=reference["env"].copy()
            re_env["GGML_CPU_SINGLE_TOKEN_EXPERT_THREADS"]=str(args.expert_threads)'''),('            chk[0]=str(binary)','''            chk[0]=str(binary)
            chk[chk.index("--threads")+1]=str(args.expert_threads)''')])
patch('start.sh','teams.sh',[('suite.py','team-suite.py')])
with open('teams.sha256','w') as out:
    for name in ['method.sha256',*[r.split()[-1] for r in Path('method.sha256').read_text().splitlines()],'observe-team.py','team-suite.py','run-team.sh','test-team.sh','bench-team.sh','bench-team.py','teams.sh']:
        print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,file=out)
