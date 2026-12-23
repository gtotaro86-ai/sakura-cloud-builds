import json,re,struct,time,urllib.request,concurrent.futures as cf
import numpy as np
S={'BF16':2,'F16':2,'F32':4,'I64':8,'F8_E4M3':1,'U8':1,'I32':4}
def get(repo,name,a=None,n=None):
    for k in range(6):
        try:
            h={'User-Agent':'ngram-check'}
            if n: h['Range']=f'bytes={a}-{a+n-1}'
            with urllib.request.urlopen(urllib.request.Request(f'https://huggingface.co/{repo}/resolve/main/{name}',headers=h),timeout=90) as r:
                if n and r.status!=206: raise OSError('no range')
                return r.read()
        except OSError as e:
            if k==5: raise
            time.sleep(2*2**k)
def cat(repo):
    m=json.loads(get(repo,'model.safetensors.index.json'))['weight_map']
    def head(f):
        n=struct.unpack('<Q',get(repo,f,0,8))[0]; return f,(json.loads(get(repo,f,8,n)),8+n)
    with cf.ThreadPoolExecutor(12) as p: H=dict(p.map(head,sorted(set(m.values()))))
    return {t:(f,H[f][0][t],H[f][1]) for t,f in m.items()}
def rd(repo,c,off,n): f,i,b=c; return get(repo,f,b+i['data_offsets'][0]+off,n)
def num(b,d):
    if d=='BF16': return (np.frombuffer(b,'<u2').astype(np.uint32)<<16).view(np.float32)
    return np.frombuffer(b,{'F16':'<f2','F32':'<f4'}.get(d,'u1')).astype(np.float32)
def cmp(A,B,ca,cb,names,k,label):
    eq=tot=0;rel=[];job=[]
    for t in names:
        i=ca[t][1]; size=i['data_offsets'][1]-i['data_offsets'][0]; n=min(262144,size)
        for q in range(k): job.append((t,int((size-n)*(q+.5)/k)//8*8,n))
    def one(j):
        t,o,n=j; x,y=rd(A,ca[t],o,n),rd(B,cb[t],o,n); d=ca[t][1]['dtype']
        e=x==y; r=0.
        if not e and d in('BF16','F16','F32'): u,v=num(x,d),num(y,d); r=float(np.linalg.norm(u-v)/np.linalg.norm(v))
        return e,r,n
    with cf.ThreadPoolExecutor(16) as p: R=list(p.map(one,job))
    print(f'RESULT {label}: {len(names)} Tensoren, {len(R)} Stichproben, {sum(r[2] for r in R)/1e6:.0f} MB, bytegleich {sum(r[0] for r in R)}/{len(R)}, mittlere rel. Abweichung {np.mean([r[1] for r in R]):.5f}, max {max(r[1] for r in R):.5f}',flush=True)
for A,B in(('inclusionAI/Agent-Venus-35BA3B','Qwen/Qwen4-35B-A3B'),('inclusionAI/Agent-Venus-125BA6B','Qwen/Qwen3.8-Flash-Next')):
    try:
        ca,cb=cat(A),cat(B); print('RESULT ===',A,'gegen',B,len(ca),len(cb))
        g=lambda c:sorted(t for t in c if '.ngram_embedding.' in t)
        for r,c in((A,ca),(B,cb)):
            N=g(c); print('RESULT',r,'Tabelle:',len(N),'Tensoren',{(c[t][1]['dtype'],tuple(c[t][1]['shape'])) for t in N if 'shard_' in t},f"{sum(c[t][1]['data_offsets'][1]-c[t][1]['data_offsets'][0] for t in N)/1e9:.1f} GB")
        def same(ts): return [t for t in ts if t in cb and ca[t][1]['dtype']==cb[t][1]['dtype'] and ca[t][1]['shape']==cb[t][1]['shape']]
        n=same(g(ca)); print('RESULT direkt vergleichbar',len(n),'von',len(g(ca)))
        if n: cmp(A,B,ca,cb,n,6,'N-Gram-Tabelle')
        c=same([t for t in ca if 'ple_embedding.' in t and 'ngram_embedding.' not in t]);
        if c: cmp(A,B,ca,cb,c,1,'Hash-Konstanten')
        p=same([t for t in ca if '.ple.' in t]);
        if p: cmp(A,B,ca,cb,p,2,'PLE-Schicht')
        x=same([t for t in ca if re.search(r'mlp\.experts\.(down_proj|gate_up_proj)$',t)]);
        if x: cmp(A,B,ca,cb,x,2,'Experten (Kontrolle)')
        e=same([t for t in ca if t.endswith('embed_tokens.weight')]);
        if e: cmp(A,B,ca,cb,e,8,'Token-Embedding')
    except Exception as e: print('RESULT FEHLER',A,repr(e)[:300],flush=True)
