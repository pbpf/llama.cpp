from pathlib import Path
import tempfile,shutil
import switch as s
assert s.ini.read_bytes()==s.preset(s.new)
assert s.drop.read_bytes()==(s.backup/s.drop.name).read_bytes()
assert (s.backup/'switch.py').read_bytes()==Path('switch.py').read_bytes()
assert (s.backup/'rollback.sh').read_bytes()==Path('rollback.sh').read_bytes()
assert s.info(s.second)==tuple(map(int,(s.backup/'before.stat').read_text().splitlines()[2].split()[1:]))
assert (s.backup/'models'/s.name).is_file() and not (s.backup/'models'/s.name).is_symlink()
assert (s.backup/'models'/s.second.name).resolve()==s.second
for cmd in s.names:
    assert (s.root/'bin'/cmd).resolve()==s.new/'bin'/cmd
    assert (s.backup/'bin'/cmd).resolve()==s.old/'bin'/cmd
print('Release and backup entrypoints verified. Shard 2 metadata unchanged.')
with tempfile.TemporaryDirectory() as t:
    private=Path(t)
    s.root=private
    s.ini=private/'model.ini'
    s.drop=private/s.drop.name
    (private/'bin').mkdir()
    shutil.copyfile(s.backup/'model.ini.installed',s.ini)
    shutil.copyfile(s.backup/s.drop.name,s.drop)
    s.links(s.new)
    s.check_files()
    s.links(s.old)
    s.apply_preset(s.old)
    s.config(False)
    assert s.ini.read_bytes()==(s.backup/'model.ini').read_bytes()
    assert not s.drop.exists()
    assert all((s.root/'bin'/cmd).resolve()==s.old/'bin'/cmd for cmd in s.names)
    s.apply_preset(s.new)
    assert s.ini.read_bytes()==(s.backup/'model.ini.installed').read_bytes()
    s.ini.write_bytes(s.ini.read_bytes()+b'\n')
    try:s.apply_preset(s.old)
    except RuntimeError:pass
    else:raise AssertionError('modified preset should be protected')
    print('Offline restore test passed for entrypoints, preset and adaptive override. Modified preset protected.')
