"""Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import ast,collections,json,pathlib
from campaign import run
sel={ast.literal_eval(k):v for k,v in json.loads(pathlib.Path('selected.json').read_text()).items()}
for ctx in (8192,32768):
    slots=sel.get((ctx,1,0))
    if not slots:continue
    for w,sw,p in ((4,0,'on'),(6,0,'on'),(8,0,'on'),(8,0,'off'),(8,8,'on')):
        run(f'plain-knob-{ctx}-{slots}-{w}-{sw}-{p}',ctx,64,0,slots,w,sw,p)
for spec in (0,8):
    for slots in (6000,6400,6700,7000):
        v=run(f'capacity-131072-{slots}-{spec}',131072,32,spec,slots,8)
        if not v:break

def complete(path):
    if not path.exists() or not path.stat().st_size:return False
    d=json.loads(path.read_text())
    ids=d['output_ids']
    streams=ids if isinstance(ids[0],list) else [ids]
    return all(len(x)==400 for x in streams)
for spec in (0,8):
    slots=next((e for e in (5700,5200,4600) if pathlib.Path(f'logs/long-131072-s{spec}-e{e}.json').exists() and pathlib.Path(f'logs/long-131072-s{spec}-e{e}.json').stat().st_size),None)
    if not slots:slots=4400
    original=pathlib.Path(f'logs/long-131072-s{spec}-e{slots}.json')
    fixture='code' if complete(original) else 'extended-code'
    for rep in ((2,) if complete(original) else (1,2)):
        run(f'long-repeat-131072-s{spec}-e{slots}-{fixture}-r{rep}',131072,400,spec,slots,8,fixture=fixture)
for ctx in (8192,32768):
    for c in (1,4):
        for f,extended in [('technical-prose','extended-prose'),('structured','extended-structured'),('code','extended-code')]:
            cells=[(spec,rep) for spec in (0,8) for rep in (1,2) if (ctx,c,spec) in sel]
            full=True
            for spec,rep in cells:
                label=f'{ctx}-c{c}-s{spec}-{f}-r{rep}'
                orig=pathlib.Path(f'logs/cold-{label}.json')
                if not orig.exists() or not orig.stat().st_size or json.loads(orig.read_text()).get('prompt_protocol')!='single-user-turn-v1':
                    run('clean-'+label,ctx,400,spec,sel[ctx,c,spec],8,fixture=f,c=c)
                    orig=pathlib.Path(f'logs/clean-{label}.json')
                full=full and complete(orig)
            if not full:
                for spec,rep in cells:
                    run(f'clean-{ctx}-c{c}-s{spec}-{extended}-r{rep}',ctx,400,spec,sel[ctx,c,spec],8,fixture=extended,c=c)
