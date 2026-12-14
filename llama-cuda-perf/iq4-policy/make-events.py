from pathlib import Path
import hashlib
def change(a,b,reps):
    s=Path(a).read_text()
    for x,y in reps:
        assert s.count(x)==1,x
        s=s.replace(x,y)
    Path(b).write_text(s)
change('team-suite.py','event-suite.py',[('teams.sha256','event.sha256'),('observe-team.py','observe-event.py')])
change('observe-team.py','observe-event.py',[('test-team.sh','test-event.sh')])
change('test-team.sh','test-event.sh',[('run-team.sh','run-event.sh')])
change('run-team.sh','run-event.sh',[('bench-team.sh','bench-event.sh')])
change('bench-team.sh','bench-event.sh',[('bench-team.py','bench-event.py')])
change('bench-team.py','bench-event.py',[
    ('    environment = clean_environment()', '''    environment = clean_environment()
    if args.label.endswith('-event'):
        environment["GGML_CUDA_MOE_EVENT_WAIT"]="1"'''),
    ('            re_env=reference["env"].copy()', '''            re_env=reference["env"].copy()
            if args.label.endswith('-event'):
                re_env["GGML_CUDA_MOE_EVENT_WAIT"]="1"''')])
change('teams.sh','events.sh',[('team-suite.py','event-suite.py')])
with open('event.sha256','w') as out:
    for name in ['teams.sha256',*[r.split()[-1] for r in Path('teams.sha256').read_text().splitlines()],'observe-event.py','event-suite.py','run-event.sh','test-event.sh','bench-event.sh','bench-event.py','events.sh']:
        print(hashlib.sha256(Path(name).read_bytes()).hexdigest(),name,file=out)
