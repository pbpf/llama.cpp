import time,json,subprocess
from pathlib import Path
end=time.monotonic()+230
while time.monotonic()<end:
    if list(Path('.').glob('*.after')):break
    text=Path('benchmarks.jsonl').read_text()
    if text.endswith('\n') and text.count('\n')==36:
        subprocess.run(['python3','-B','choose.py'],check=True)
        # The runner checks for a next group after terminating the last private server.
        tmp=Path('.upcoming')
        tmp.write_bytes(Path('confirm.txt').read_bytes())
        assert not Path('next.txt').exists()
        tmp.rename('next.txt')
        break
    time.sleep(.1 if 'screen-1216-32-a' in text else 1)
