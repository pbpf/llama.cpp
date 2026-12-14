from analyze import *
rows=list(data())
for r in rows:
    if 'qsa' in r['variant'] and not r['phase'].startswith('fixed'):
        print('{label:<27} PP {pp:.2f} TG {tg:.2f} peak {MiB} identical {same}/4'.format(**r))
