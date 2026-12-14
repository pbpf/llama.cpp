import gi
gi.require_version('Atspi','2.0')
from gi.repository import Atspi as A
A.init()
A.set_timeout(1200,2000)
def children(e):
    for i in range(e.get_child_count()):
        x=e.get_child_at_index(i)
        if x: yield x
def wins():
    for a in children(A.get_desktop(0)):
        if a.get_name() in ('Chromium','Firefox','firefox','Firefox ESR'):
            yield from children(a)
def zh(e):
    name=(e.get_name() or '').lower()
    return '知乎' in name or 'zhihu' in name
def scan(e,depth=18):
    if depth<0:return
    yield e
    if e.get_role_name() in ('document web','page tab','document frame','menu item'):return
    for c in children(e):
        yield from scan(c,depth-1)
if __name__=='__main__':
    for i,w in enumerate(wins()):
        print(i,w.get_role_name(),(w.get_name() or '')[:50] if zh(w) else 'unrelated')
        for x in scan(w):
            if zh(x) and x.get_role_name() in ('document web','page tab','document frame','entry'):
                print(x.get_role_name(),x.get_name()[:36])
