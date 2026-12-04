"""Basalt NVFP4. Lasse (Maxrio9) and Niklas Lenz (Nipale-ai, @niklaslenz_ai)."""
import sys,time,pathlib,subprocess,json,hashlib
tag,ctx,new,spec,slots,workers,swaps,profile,fixture,engine=sys.argv[1:11]
streams=int(sys.argv[11]) if len(sys.argv)>11 else 1
base=pathlib.Path('/data')
fixtures=base/'source/data/bench'
suffix_path=pathlib.Path('/work')/(fixture+'.ids') if fixture in ('technical-prose','code','structured','extended-prose','extended-code','extended-structured') else fixtures/(fixture+'.ids')
suffix=suffix_path.read_text().replace(',',' ').split()
filler=(fixtures/'prefill.ids').read_text().replace(',',' ').split()
clean=tag.startswith(('cold-','clean-','long-','abba-'))
if clean:
    filler=pathlib.Path('padding.ids').read_text().strip().split(',')
    sep=pathlib.Path('separator.ids').read_text().strip().split(',')
    assert suffix[:3]==['248045','846','198'] and suffix.count('248045')==2
else:sep=[]
n=int(ctx)-len(suffix)-len(sep)
def make_ids(stream):
    pos=(257*stream)%len(filler)
    rotated=filler[pos:]+filler[:pos]
    body=(rotated*(n//len(filler)+1))[:n]
    result=suffix[:3]+body+sep+suffix[3:] if clean else body+suffix
    assert len(result)==int(ctx) and all(t.isdecimal() for t in result)
    if clean: assert result.count('248045')==2
    return result
ids=make_ids(0)
protocol='single-user-turn-v1' if clean else 'native-prefill-fixture'
args=[engine,'--serve','--gpu','0','--model','/data/models/Qwen4-35B-A3B-NVFP4.basalt','--spec',spec,'--kv','int8','--max-running',str(streams),'--max-context',str(int(ctx)+max(512,int(new))),'--ple-io','direct','--ram-reserve-mib','6144','--prompt-cache','0','--mmap-experts','--kv-resident','0','--vram-reserve-mib','1024','--checkpoint-pool-mib','0','--expert-cache',slots,'--pool-workers',workers,'--adapt-swaps',swaps,'--prefill-cpu-share','0']
if profile=='on': args+=['--expert-profile','/data/profile.bin']
with open('logs/'+tag+'.engine','w') as err:
    proc=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,bufsize=1)
    for line in proc.stdout:
        if line.startswith('READY'): break
    else: raise RuntimeError('missing READY')
    if tag.startswith('fast-'):
        import signal
        signal.alarm(30)
    if streams>1:
        import threading
        prompts=[]
        for i in range(streams):
            prompts.append(','.join(make_ids(i)))
        def submit():
            for i,prompt in enumerate(prompts):
                more=' more=1' if i+1<streams else ''
                proc.stdin.write(f'BGEN {i} {new} temperature=0{more} {prompt}\n')
                proc.stdin.flush()
        submit_time=time.monotonic()
        writer=threading.Thread(target=submit,daemon=True);writer.start()
        outputs=[[] for _ in prompts];timings=[[] for _ in prompts]
        admissions=[];dones={};admitted=[]; overlap=False
        for line in proc.stdout:
            fields=line.split()
            if not fields: continue
            if fields[0] in ('ERR','BWAIT','BPREEMPT'): 
                proc.kill(); raise RuntimeError(line)
            if fields[0]=='DONE': admissions.append(line.strip())
            if fields[0]=='BADM': admitted.append(int(fields[1]))
            if fields[0]=='T': slot=len(admissions); ids_out=fields[1:]
            elif fields[0]=='BT': slot=int(fields[1]);ids_out=fields[2:]
            else: ids_out=[]
            if ids_out:
                outputs[slot].extend(map(int,ids_out));timings[slot].extend([time.monotonic()]*len(ids_out))
                if len(admitted)==streams and not dones: overlap=True
            if fields[0]=='BDONE': dones[int(fields[1])]=line.strip()
            if len(dones)==streams: break
        if tag.startswith('fast-'): signal.alarm(0)
        assert overlap and len(admissions)==streams and all(int(row.split()[2])==int(ctx) for row in admissions),admissions
        assert all(len(o)==int(dones[i].split()[2]) and (len(o)==int(new) or (len(o)>1 and dones[i].split()[3]=='stop')) for i,o in enumerate(outputs)),list(map(len,outputs))
        rates=[(len(t)-1)/(t[-1]-t[0]) for t in timings]
        print(json.dumps(dict(authors=['Lasse (Maxrio9)','Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],args=args,prompt_protocol=protocol,fixture=fixture,input_tokens=int(ctx),output_ids=outputs,ttft_s=[t[0]-submit_time for t in timings],prompt_sha256=[hashlib.sha256(p.encode()).hexdigest() for p in prompts],admissions=admissions,done=dones,stream_decode_tps=rates,decode_tps=sum(rates))),flush=True)
        proc.stdin.write('QUIT\n');proc.stdin.flush()
        sys.exit(0)
    start=time.monotonic()
    prompt=','.join(ids)
    proc.stdin.write('GEN '+new+' temperature=0 '+prompt+'\n');proc.stdin.flush()
    times=[];out=[]
    for line in proc.stdout:
        if line.startswith('T '): times.append(time.monotonic());out.append(int(line.split()[1]))
        if line.startswith('ERR'): raise RuntimeError(line)
        if line.startswith('DONE'): break
    if tag.startswith('fast-'): signal.alarm(0)
    assert line.startswith('DONE') and len(out)==int(line.split()[1]) and (len(out)==int(new) or (len(out)>1 and line.split()[5]=='stop')) and int(line.split()[2])==len(ids), (line,len(out))
    print(json.dumps(dict(authors=['Lasse (Maxrio9)','Niklas Lenz (Nipale-ai, @niklaslenz_ai)'],args=args,prompt_protocol=protocol,fixture=fixture,input_tokens=len(ids),prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),output_ids=out,done=line.strip(),ttft_s=times[0]-start,decode_tps=(len(out)-1)/(times[-1]-times[0]))),flush=True)
    proc.stdin.write('QUIT\n');proc.stdin.flush()
