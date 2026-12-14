import sqlite3
from pathlib import Path
from analyze import table

def metrics(path):
    with sqlite3.connect(path) as db:
        for phase in ('PP','TG'):
            begin,end=db.execute('SELECT start,end FROM NVTX_EVENTS WHERE text=?',(phase+' long16384',)).fetchone()
            copies={int(kind):(count,volume/1e9,ms/1e6) for kind,count,volume,ms in db.execute(
                'SELECT copyKind,COUNT(*),SUM(bytes),SUM(end-start) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE start>=? AND start<? GROUP BY copyKind',
                (begin,end))}
            result=dict(profile=path.stem,phase=phase,wall_ms=(end-begin)/1e6)
            for name,sel in [('h2d',1),('d2h',2),('d2d',8)]:
                count,volume,ms=copies.get(sel,(0,0,0))
                result.update({name+'_calls':count,name+'_GB':volume,name+'_ms':ms})
            for name,like in [('mmq','%mul_mat_q<%'),('attention','%flash_attn_ext_f16<%'),('gdn','%gated_delta_net_cuda%')]:
                value,=db.execute('''SELECT SUM(k.end-k.start) FROM CUPTI_ACTIVITY_KIND_KERNEL k
                  JOIN StringIds s ON k.demangledName=s.id WHERE k.start>=? AND k.start<? AND s.value LIKE ?''',
                  (begin,end,like)).fetchone()
                result[name+'_ms']=(value or 0)/1e6
            yield result

if __name__=='__main__':
    rows=[]
    for path in sorted(Path('.').glob('profile-*.sqlite')):
        if path.with_suffix('.summary.txt').is_file():
            rows.extend(metrics(path))
    table('timeline.tsv',rows)
    for row in rows:
        print('{profile} {phase} wall {wall_ms:.1f} ms, H2D {h2d_GB:.1f} GB and {h2d_ms:.1f} ms, MMQ {mmq_ms:.1f} ms, FA {attention_ms:.1f} ms'.format(**row))
