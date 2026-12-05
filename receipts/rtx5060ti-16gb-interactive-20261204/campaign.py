"""Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai). Internal run."""
import json,subprocess,pathlib,itertools,statistics
root=pathlib.Path('logs')
engine='/data/control/basalt'
def run(tag,ctx,new,spec,slots,workers=4,swap=0,profile='on',fixture='prose',c=1):
    p=root/(tag+'.json')
    if not (root/(tag+'.root.end')).exists():
        r=subprocess.run(['bash','run.sh',*map(str,[tag,ctx,new,spec,slots,workers,swap,profile,fixture,engine,c])])
        if not (root/(tag+'.root.end')).exists(): raise RuntimeError(tag)
    assert (root/(tag+'.vault.before')).read_bytes()==(root/(tag+'.vault.after')).read_bytes()
    assert min(map(int,(root/(tag+'.root')).read_text().split()))>=16000000000
    if not p.stat().st_size: return None
    d=json.loads(p.read_text())
    gpu=[l.split(',') for l in (root/(tag+'.gpu')).read_text().splitlines()]
    if min(int(r[1]) for r in gpu)<768: return None
    print(tag,d['decode_tps'],flush=True)
    return d['decode_tps']
def main():
    chosen={}
    for ctx,c,spec in itertools.product((8192,32768),(1,4),(0,8)):
        good=[]
        if spec==0 and c==1:
            ladder=[6500,7000,7200]
        elif c==1:
            ladder=[6000,6400,6700]
        elif spec==0:
            ladder=[5700,6400,6800]
        else:
            ladder=[5000,5600,6200]
        for slots in ladder:
            v=run(f'screen-{ctx}-c{c}-s{spec}-e{slots}',ctx,64,spec,slots,8,c=c)
            if v:good.append((v,slots))
            else: break
        if not good:
            for slots in [4400,3200,1800]:
                v=run(f'fallback-{ctx}-c{c}-s{spec}-e{slots}',ctx,64,spec,slots,8,c=c)
                if v:good.append((v,slots));break
        if good: chosen[ctx,c,spec]=max(good)[1]
        pathlib.Path('selected.json').write_text(json.dumps({str(k):v for k,v in chosen.items()}))
    for ctx in (8192,32768):
        slots=chosen.get((ctx,1,8),5700)
        for w,sw,p,k in [(4,0,'on',8),(6,0,'on',8),(8,0,'off',8),(8,8,'on',8),(8,0,'on',4)]:
            run(f'knob-{ctx}-{slots}-{w}-{sw}-{p}-{k}',ctx,64,k,slots,w,sw,p)
    for rep in (1,2):
        for (ctx,c,spec),slots in chosen.items():
            for f in ('code','technical-prose','structured'):
                run(f'cold-{ctx}-c{c}-s{spec}-{f}-r{rep}',ctx,400,spec,slots,8,fixture=f,c=c)
    for spec in (0,8):
        for slots in (5700,5200,4600):
            if run(f'long-131072-s{spec}-e{slots}',131072,400,spec,slots,8,fixture='code'): break
if __name__=='__main__':main()
