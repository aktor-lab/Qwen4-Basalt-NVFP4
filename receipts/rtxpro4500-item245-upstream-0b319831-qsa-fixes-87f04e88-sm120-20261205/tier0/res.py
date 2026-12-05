import re,sys,json
def parse(p):
    d={};fn=None
    for l in open(p):
        m=re.match(r'\s*Function (\S+):',l)
        if m: fn=m.group(1); continue
        m=re.search(r'REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)',l)
        if m and fn: d[fn]=tuple(map(int,m.groups())); fn=None
    return d
a=parse(sys.argv[1]); b=parse(sys.argv[2])
def summ(d): return dict(kernels=len(d),max_reg=max(v[0] for v in d.values()),stack_nonzero=sum(v[1]>0 for v in d.values()),max_stack=max(v[1] for v in d.values()),local_nonzero=sum(v[3]>0 for v in d.values()),max_static_smem=max(v[2] for v in d.values()),smem_over=sum(v[2]>101376 for v in d.values()))
diff=[(k,a.get(k),b.get(k)) for k in set(a)|set(b) if a.get(k)!=b.get(k)]
print(json.dumps(dict(A=summ(a),B=summ(b),n_diff=len(diff),diff=diff[:20]),indent=0))
def norm(d):
    o={}
    for k,v in d.items():
        n=re.sub(r'_GLOBAL__N__[0-9a-f]+_\d+_\w+?_cu_[0-9a-f]+','ANON',k)
        o.setdefault(n,[]).append(v)
    return {k:sorted(v) for k,v in o.items()}
na,nb=norm(a),norm(b)
only_a=[k for k in na if k not in nb]; only_b=[k for k in nb if k not in na]
ch=[(k,na[k],nb[k]) for k in na if k in nb and na[k]!=nb[k]]
print("only_A",len(only_a),"only_B",len(only_b),"changed",len(ch))
for k,x,y in ch: print("CH",k[:110],x,"->",y)
for k in only_b: print("NEW",k[:120],nb[k])
for k in only_a: print("GONE",k[:120],na[k])
