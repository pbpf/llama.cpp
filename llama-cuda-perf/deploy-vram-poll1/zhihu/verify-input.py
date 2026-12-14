import json
from pathlib import Path
s=json.loads(Path("spec.json").read_text())
Path('test-source.json').write_text(json.dumps(dict(title=s['title'],html=Path('article.html').read_text())))
