"""Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import itertools,json,pathlib,subprocess
logs=pathlib.Path('logs')
ref='/data/control/basalt'
def probe(tag,engine,slots,spec,det=0,swaps=0):
    out=logs/(tag+'.json')
    if not (logs/(tag+'.root.end')).exists():
        subprocess.run(['bash','gate-run.sh',tag,engine,str(slots),str(spec),str(det),'8',str(swaps)],check=False)
    assert min(map(int,(logs/(tag+'.root')).read_text().split()))>=16000000000
    assert (logs/(tag+'.vault.before')).read_bytes()==(logs/(tag+'.vault.after')).read_bytes()
    if not out.exists() or not out.stat().st_size: return []
    return json.loads(out.read_text())['output_ids']
def compare(a,b):
    if not a or not b:return {'verdict':'incomplete'}
    lengths=[list(map(len,x)) for x in [a,b]]
    first=[next((i for i,(l,r) in enumerate(zip(x,y)) if l!=r),min(len(x),len(y)) if len(x)!=len(y) else None) for x,y in zip(a,b)]
    return dict(pass384=lengths==[[128]*3]*2 and first==[None]*3,lengths=lengths,first_difference=first)
def main():
    report={}
    for spec in (0,8):
        for slots in (128,7000 if not spec else 6700):
            key=f'e{slots}-s{spec}'
            a=probe('id-ref-a-'+key,ref,slots,spec)
            b=probe('id-ref-b-'+key,ref,slots,spec)
            report['ref-'+key]=compare(a,b)
            if slots>128 and spec==0:
               report['adapt-'+key]=compare(a,probe('id-adapt-'+key,ref,slots,spec,swaps=8))
            for binary in sorted(pathlib.Path('bin').glob('*')):
                sha=binary.name
                if not binary.is_file() or len(sha)!=12:continue
                t=probe(f'id-{sha}-{key}','/work/bin/'+sha,slots,spec)
                report[sha+'-'+key]=compare(a,t)
                if sha.startswith('0fd2eba9'):
                    x=probe('id-det-a-'+key,'/work/bin/'+sha,slots,spec,det=1)
                    y=probe('id-det-b-'+key,'/work/bin/'+sha,slots,spec,det=1)
                    report['det-repeat-'+key]=compare(x,y)
            pathlib.Path('gates.json').write_text(json.dumps(report,indent=2))
    import ast
    chosen={ast.literal_eval(k):v for k,v in json.loads(pathlib.Path('selected.json').read_text()).items()}
    for spec,slots in sorted({(spec,v) for (ctx,c,spec),v in chosen.items() if c==1}):
        key=f'e{slots}-s{spec}'
        if 'ref-'+key in report:continue
        a=probe('id-ref-a-'+key,ref,slots,spec)
        b=probe('id-ref-b-'+key,ref,slots,spec)
        report['ref-'+key]=compare(a,b)
    pathlib.Path('gates.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
