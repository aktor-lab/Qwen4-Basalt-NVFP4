"""Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import json,pathlib,subprocess,ast
base=pathlib.Path('logs')
ref='/data/control/basalt'
def run(tag,engine,c,spec,slots,new=32,fixture='prose'):
    if not (base/(tag+'.root.end')).exists():
        subprocess.run(['bash','run.sh',tag,'8192',str(new),str(spec),str(slots),'8','0','on',fixture,engine,str(c)])
    assert (base/(tag+'.vault.before')).read_bytes()==(base/(tag+'.vault.after')).read_bytes()
    assert min(map(int,(base/(tag+'.root')).read_text().split()))>=16000000000
    p=base/(tag+'.json')
    if not p.exists() or not p.stat().st_size:return None
    d=json.loads(p.read_text());return d['decode_tps']
def main():
    chosen={ast.literal_eval(k):v for k,v in json.loads(pathlib.Path('selected.json').read_text()).items()}
    parity=json.loads(pathlib.Path('gates.json').read_text());result={}
    for binary in sorted(pathlib.Path('bin').glob('*')):
        sha=binary.name
        if not binary.is_file() or len(sha)!=12:continue
        engine='/work/bin/'+sha;checks={}
        for spec in (0,8):
            for c,slots in [(1,128),(1,chosen.get((8192,1,spec))),(4,chosen.get((8192,4,spec)))]:
                if not slots:continue
                k=f'c{c}-e{slots}-s{spec}'
                a=run('fast-ref-'+k,ref,c,spec,slots);b=run('fast-'+sha+'-'+k,engine,c,spec,slots)
                checks[k]=dict(control=a,candidate=b,pass_speed=bool(a and b and b>=0.98*a))
        paritykeys=[f'e{e}-s{s}' for s in (0,8) for e in (128,7000 if s==0 else 6700)]
        qualify=all(parity.get(p+'-'+k,{}).get('pass384',False) for p in (sha,'ref') for k in paritykeys) and all(v['pass_speed'] for v in checks.values()) and len(checks)==6
        result[sha]=dict(checks=checks,qualified=qualify)
        pathlib.Path('speed-gates.json').write_text(json.dumps(result,indent=2))
        if qualify:
            for c in (1,4):
                for spec in (0,8):
                    slots=chosen[8192,c,spec]
                    for fixture in ('code','technical-prose','structured'):
                        for ix,arm in enumerate([ref,engine,engine,ref]):
                            run(f'abba-{sha}-{c}-{spec}-{fixture}-{ix}',arm,c,spec,slots,400,fixture)
if __name__=='__main__':main()
