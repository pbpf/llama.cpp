from pathlib import Path
import subprocess
for kind in ('separate','series'):
    test=['5 2 0 16 0.825 2.4 1']
    ref=Path('../tg-adaptive-study')
    output=subprocess.run([ref/'sim-rank',kind+'.bin','check'],input=test[0]+'\n',text=True,capture_output=True,check=True)
    actual=Path(kind+'.audit').read_text().splitlines()
    simulation=output.stderr.splitlines()
    assert len(actual)==len(simulation)*2==2*191*4*40
    assert actual[len(simulation):]==simulation
    print(kind, len(simulation),'ranked layer decisions equal to independent simulator')
