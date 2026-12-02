"""BoardgameQA Main-depth2 pilot:2 models x15conditions x30questions=900 calls.
Nested label-balanced120/300training pools;3 demonstrations;valid30,10/class.
Original natural-language proofs; test reserved. UNREVIEWED candidates. Standard library only.
"""
import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import time
import urllib.request
from pathlib import Path

MODELS = ['qwen2.5:1.5b-instruct', 'qwen3:4b-instruct']
EMBED = 'all-minilm:22m'
OPTIONS = dict(temperature=0, seed=42, num_ctx=16384, num_predict=1536)
CONDITIONS = ['zero','fixed3_label','fixed3_explanation'] + [f'{m}_p{n}_{s}' for n in (120,300) for m in ('bm25','vector','rrf') for s in ('label','explanation')]
SEED = 2026111402
LABELS = ['proved','disproved','unknown']
INSTRUCTION = ('Given the boardgame facts, rules, rule preferences and question, classify the target. '
    'proved: the target follows. disproved: its negation follows. unknown: neither can be established. '
    'Resolve conflicts using the stated rule preferences; a higher-priority rule only matters when applicable. '
    'For the final question output exactly one line: #### proved OR #### disproved OR #### unknown. '
    'Do not explain the final question. Examples may contain reference proofs.')
POLICY = ('Accept an exact final standalone #### proved/disproved/unknown marker if all exact standalone '
    'label markers agree. Otherwise, a complete single-line bare canonical label is accepted only if '
    'there are no exact answer markers. No label inferred from proof prose or yes/no. '
    'Missing/conflicting answer labels are unresolved and incorrect. '
    'Strict compliance requires the whole output to be exactly one #### label line.')

def selection_key(condition):return condition.rsplit('_',1)[0]

def js(x): return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
def sha(x): return hashlib.sha256(x.encode('utf-8')).hexdigest()
def fh(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(x): return ' '.join(x.split()).casefold()
def text(r): return r['goal'].strip()  # Same short target statement for BM25/vector; never proof or label.

def save(p,x):
    tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        f.write(json.dumps(x,ensure_ascii=False,indent=2));f.flush();os.fsync(f.fileno())
    tmp.replace(p)

def api(endpoint,data=None):
    req=urllib.request.Request('http://localhost:11434/api/'+endpoint,
        data=None if data is None else js(data).encode(),headers={'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(req,timeout=600) as r: return json.load(r)
    except Exception as e: raise RuntimeError(f'Ollama {endpoint}: {e}') from e

def original_parse(output):
    lines=[x.strip() for x in output.strip().split('\n') if x.strip()]
    pattern=r'#### (proved|disproved|unknown)'
    labels=[re.fullmatch(pattern,x).group(1) for x in lines if re.fullmatch(pattern,x)]
    if not labels or len(set(labels))!=1 or not re.fullmatch(pattern,lines[-1]):return None,False
    return labels[0],len(lines)==1

def parse(output):
    pred,strict=original_parse(output)
    if pred is not None:return pred,strict
    # Never override conflicting markers with prose or a last bare label.
    if re.search(r'(?m)^\s*#### (proved|disproved|unknown)\s*$',output):return None,False
    return (output.strip(),False) if output.strip() in LABELS else (None,False)

def records(root):
    rows={};hashes={};counts={}
    for split in ('train','valid','test'):
        p=root/f'{split}.json';hashes[split]=dict(file_name=p.name,sha256=fh(p))
        raw=json.loads(p.read_text(encoding='utf-8'))
        if not isinstance(raw,list):raise ValueError('Expected list in '+str(p))
        counts[split]=len(raw);out=[]
        for i,r in enumerate(raw):
            for key in ('facts','rules','preferences','example','goal'):
                if not isinstance(r.get(key),str):raise ValueError(f'{split}/{i}: invalid {key}')
            if not r['example'].strip() or not r['goal'].strip():raise ValueError('Empty input')
            context_hash=sha(js([norm(r[k]) for k in ('facts','rules','preferences')]))
            item=dict(id=f'{split}_{i}',source_row=i,source_split=split,question=r['example'],
                      goal=r['goal'],context_hash=context_hash,question_hash=sha(norm(r['example'])))
            if split!='test':
                if r.get('label') not in LABELS:raise ValueError(f'{split}/{i}: unexpected label')
                item.update(answer=r['label'],solution=r.get('proof') or '',raw_record=r)
            out.append(item)
        rows[split]=out
    return rows,hashes,counts

def balanced(rows,per_label,salt,seen=None):
    seen=set() if seen is None else set(seen);chosen=[]
    groups={lab:sorted([r for r in rows if r['answer']==lab],key=lambda r:sha(f'{SEED}|{salt}|{r["id"]}')) for lab in LABELS}
    for round_index in range(per_label):
        for lab in LABELS:
            while groups[lab] and groups[lab][0]['context_hash'] in seen:groups[lab].pop(0)
            if not groups[lab]:raise ValueError(f'Insufficient unique eligible {lab} contexts; need {per_label}/class. Inspect preview length/overlap counts.')
            r=groups[lab].pop(0);seen.add(r['context_hash']);chosen.append(r)
    return chosen

def prepare(root):
    raw,hashes,counts=records(root)
    held_contexts={r['context_hash'] for sp in ('valid','test') for r in raw[sp]}
    held_questions={r['question_hash'] for sp in ('valid','test') for r in raw[sp]}
    test_contexts={r['context_hash'] for r in raw['test']}
    test_questions={r['question_hash'] for r in raw['test']}
    candidates=[r for r in raw['train'] if r['context_hash'] not in held_contexts and r['question_hash'] not in held_questions]
    # UTF8-byte upper bound keeps full3 proofs+query within16K context without truncation.
    tr=[r for r in candidates if isinstance(r['solution'],str) and r['solution'].strip()
        and len((question(r)+'\nProof: '+r['solution']).encode())<=3500 and len(r['goal'].encode())<=400]
    dv=[r for r in raw['valid'] if r['context_hash'] not in test_contexts and r['question_hash'] not in test_questions
        and len(question(r).encode())<=2200 and len(r['goal'].encode())<=400]
    inventory=dict(train=dict(collections.Counter(r['answer'] for r in tr)),valid=dict(collections.Counter(r['answer'] for r in dv)))
    print('Eligible label counts:',inventory,flush=True)
    small=balanced(tr,40,'pool120');large=balanced(tr,60,'pool300_extra',{r['context_hash'] for r in small})
    pool=small+large;cases=balanced(dv,10,'valid30')
    rng=random.Random(SEED)
    fixed=sorted(rng.choice([r['id'] for r in small if r['answer']==lab]) for lab in LABELS)
    if len({r['context_hash'] for r in pool+cases})!=330:raise ValueError('Context leakage')
    return dict(source_sha256=hashes,source_counts=counts,eligible_counts=dict(train=len(tr),valid=len(dv)),
        eligible_by_label=inventory,pool=pool,cases=cases,fixed3=fixed,pool120_ids=[r['id'] for r in small],
        pool_quality='Automatically filtered original synthetic proofs, UNREVIEWED; no independent content verification',
        scope='Exploratory Main-depth2 valid30,10/class,one question/context;label-balanced nested120/300train pools;length-filtered subset;test reserved.',
        screening='Whitespace/case-normalized exact facts/rules/preferences context and example exclusion;not semantic near-duplicate detection.',
        context_policy='num_ctx16384 both models;full proof+example block<=3500UTF8 bytes,query<=2200;no shortening of proofs')

def bm25(pool,query):
    tok=lambda s:re.findall(r'[a-z0-9]+',s.lower())
    docs=[collections.Counter(tok(text(r))) for r in pool];N=len(docs)
    lengths=[sum(d.values()) for d in docs];avg=sum(lengths)/N
    df=collections.Counter(t for d in docs for t in d)
    scores=[]
    for r,d,L in zip(pool,docs,lengths):
        sc=0.0
        for t in set(tok(query)):
            f=d[t]
            if f: sc+=math.log(1+(N-df[t]+.5)/(df[t]+.5))*f*2.5/(f+1.5*(.25+.75*L/avg))
        scores.append((r['id'],sc))
    return [i for i,s in sorted(scores,key=lambda t:(-t[1],t[0]))]

def embeddings(data,out,digest):
    rows=data['pool']+data['cases'];texts=[text(r) for r in rows]
    spec=dict(model=EMBED,digest=digest,text_sha256=sha(js(texts)),options={'num_gpu':0},truncate=False)
    p=out/'embeddings.json'
    if p.exists():
        cache=json.loads(p.read_text(encoding='utf-8'))
        if cache.get('spec')!=spec: raise ValueError('Embedding cache differs; preserve and investigate')
        vectors=cache['vectors']
    else:
        vectors=[]
        for i in range(0,len(texts),16):
            res=api('embed',dict(model=EMBED,input=texts[i:i+16],truncate=False,options={'num_gpu':0},keep_alive='5m'))
            vs=res.get('embeddings',[])
            if len(vs)!=len(texts[i:i+16]): raise ValueError('Incomplete embedding batch')
            vectors.extend(vs);print(f'Embeddings [{len(vectors)}/{len(texts)}]',flush=True)
        save(p,dict(spec=spec,vectors=vectors))
    if len(vectors)!=len(rows) or len({len(v) for v in vectors})!=1: raise ValueError('Embedding dimensions/count differ')
    normalized=[]
    for v in vectors:
        if not v or any(not isinstance(x,(int,float)) or not math.isfinite(x) for x in v): raise ValueError('Invalid embedding')
        length=math.sqrt(sum(x*x for x in v))
        if length==0: raise ValueError('Zero embedding')
        normalized.append([x/length for x in v])
    return normalized,fh(p)

def selections(data,vectors):
    pool=data['pool'];pv=vectors[:len(pool)];selected={}
    for q,v in zip(data['cases'],vectors[len(pool):]):
        entry={'fixed3':data['fixed3']}
        for n in (120,300):
            candidates=pool[:n];bm=bm25(candidates,text(q))
            vr=[pid for pid,s in sorted([(r['id'],sum(a*b for a,b in zip(v,w))) for r,w in zip(candidates,pv[:n])],key=lambda x:(-x[1],x[0]))]
            br={pid:i+1 for i,pid in enumerate(bm)};ve={pid:i+1 for i,pid in enumerate(vr)}
            rr=sorted(br,key=lambda pid:(-(1/(60+br[pid])+1/(60+ve[pid])),pid))
            for method,rank in [('bm25',bm),('vector',vr),('rrf',rr)]:entry[f'{method}_p{n}']=sorted(rank[:3])
        selected[q['id']]=entry
    return selected

def question(r):return r['question'].strip()

def messages(q,condition,sel,pool):
    ms=[dict(role='system',content=INSTRUCTION)]
    if condition!='zero':
        for pid in sel[q['id']][selection_key(condition)]:
            r=pool[pid];answer='#### '+r['answer']
            if condition.endswith('explanation'): answer='Proof: '+r['solution'].strip()+'\n'+answer
            ms.extend([dict(role='user',content=question(r)),dict(role='assistant',content=answer)])
    ms.append(dict(role='user',content=question(q)))
    # ASCII byte bound is conservative for input tokens, with space left for templates/output.
    if sum(len(m['content'].encode()) for m in ms)>14000: raise ValueError('Prompt exceeds conservative input budget')
    return ms

def paired(rows,model,a,b,cases):
    pairs=[(rows.get((model,a,q['id'])),rows.get((model,b,q['id']))) for q in cases]
    pairs=[(x,y) for x,y in pairs if x and y and x['successful'] and y['successful']]
    diffs=[int(y['correct'])-int(x['correct']) for x,y in pairs];n=len(diffs)
    result=dict(n=n,improved=diffs.count(1),harmed=diffs.count(-1))
    if n:
        rng=random.Random(SEED+1);boots=sorted(sum(rng.choices(diffs,k=n))*100/n for _ in range(2000))
        result.update(difference_pp=sum(diffs)*100/n,paired_bootstrap_95ci_pp=[boots[49],boots[1949]])
    return result

def summarize(rows,data):
    report=dict(scope=data['scope'],pool_quality=data['pool_quality'],scoring_policy=POLICY,pool_sizes=[120,300],shots=3,scoring_frozen_before_this_run=True,context_policy=data['context_policy'],models={})
    for model in MODELS:
        stats={}
        for c in CONDITIONS:
            rr=[r for (m,cc,_),r in rows.items() if m==model and cc==c and r['successful']]
            n=len(rr);correct=sum(r['correct'] for r in rr)
            stats[c]=dict(by_label={lab:dict(successful=sum(r['gold']==lab for r in rr),correct=sum(r['gold']==lab and r['correct'] for r in rr)) for lab in LABELS},planned=30,successful=n,pending_or_failed=30-n,correct=correct,accuracy=correct/n if n else None,
                strict_marker_correct=sum(original_parse(r['response']['message']['content'])[0]==r['gold'] for r in rr),
                format_errors=sum(not r['strict_format'] for r in rr),unresolved_answers=sum(r['prediction'] is None for r in rr),
                output_limit_reached=sum(r['response'].get('done_reason')=='length' for r in rr),
                context_near_limit=sum(r['response'].get('prompt_eval_count',0)>=15500 for r in rr))
        pairs=[('zero',c) for c in CONDITIONS if c!='zero']+[(k+'_label',k+'_explanation') for k in ['fixed3']+[f'{m}_p{n}' for n in (120,300) for m in ('bm25','vector','rrf')]]+[(f'{m}_p120_{suffix}',f'{m}_p300_{suffix}') for m in ('bm25','vector','rrf') for suffix in ('label','explanation')]
        report['models'][model]=dict(conditions=stats,paired={a+'->'+b:paired(rows,model,a,b,data['cases']) for a,b in pairs})
    report['cross_model']={}
    for c in CONDITIONS:
        pp=[(rows.get((MODELS[0],c,q['id'])),rows.get((MODELS[1],c,q['id']))) for q in data['cases']]
        pp=[(a,b) for a,b in pp if a and b and a['successful'] and b['successful']]
        report['cross_model'][c]=dict(n=len(pp),improved=sum(not a['correct'] and b['correct'] for a,b in pp),harmed=sum(a['correct'] and not b['correct'] for a,b in pp))
    report['limitations']=['Exploratory valid30,10/class;not stable ranking/final test. Main-depth2 only;length-filtered subset.','Original synthetic reference proofs,unreviewed;not independent human explanations or a quality-approved knowledge base.',
        'Retrieval uses symbolic target goal only,not facts/rules/proof/label;answer model receives full natural-language example. Proof appears only in training demonstrations.','One fixed group,one example per class,chosen from120pool;unchanged. Each pool balanced40/100perclass. Pool composition/BM25 statistics change too.',
        'Different Qwen generations and sizes are confounded.','2000 paired question bootstrap samples, uncorrected multiple comparisons.']
    return report

def append(p,r):
    with p.open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=True,sort_keys=True,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())

def load_results(path,plan_sha,expected,digests):
    rows={}
    if not path.exists(): return rows
    lines=path.read_text(encoding='utf-8').split('\n')
    for lineno,line in enumerate(lines,1):
        if line=='' and lineno==len(lines):continue
        try:r=json.loads(line)
        except json.JSONDecodeError: raise ValueError(f'Results line {lineno} incomplete; preserve file, do not silently discard')
        key=(r['model'],r['condition'],r['id'])
        if key not in expected or r['plan_sha256']!=plan_sha or r['model_digest']!=digests[r['model']]: raise ValueError('Result plan/model mismatch')
        q,ms,ids=expected[key]
        if r['gold']!=q['answer'] or r['messages']!=ms or r['selected_ids']!=ids: raise ValueError('Result prompt/answer mismatch')
        if rows.get(key,{}).get('successful'): raise ValueError('Duplicate completed result')
        if r['successful']:
            pred,strict=parse(r['response']['message']['content'])
            if (pred,strict,pred==r['gold'])!=(r['prediction'],r['strict_format'],r['correct']): raise ValueError('Result scoring mismatch')
        rows[key]=r
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=Path(r'E:\test\BoardgameQA\BoardgameQA\BoardgameQA-Main-depth2'))
    ap.add_argument('--out',type=Path,default=Path(r'E:\test\boardgameqa_main_depth2_poolsize_two_models_dev30_v1'))
    ap.add_argument('--preview',action='store_true');args=ap.parse_args()
    data=prepare(args.source)
    print('Source:',data['source_counts'],'Eligible:',data['eligible_counts'],flush=True)
    print('Plan: nested120/300 UNREVIEWED training pools,30 validation questions,10/class,2 models x15 conditions=900 requests.',flush=True)
    print('Fixed example IDs:',data['fixed3'],'Retrieval:target goal only;solving:full example;proof only in training demonstrations;context16384.',flush=True)
    if args.preview:
        print('Offline preview passed. No API calls, writes or database changes.');return
    args.out.mkdir(parents=True,exist_ok=True);lock=args.out/'run.lock'
    try: fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError: raise ValueError('Runner already active or stale run.lock. After hard crash, stop old runner before removing only run.lock.')
    os.close(fd)
    try:
        dp=args.out/'prepared.json'
        if dp.exists():
            if json.loads(dp.read_text(encoding='utf-8'))!=data: raise ValueError('Source/prepared sample changed')
        else: save(dp,data)
        tags={r['name']:r['digest'] for r in api('tags')['models']}
        missing=[m for m in MODELS+[EMBED] if m not in tags]
        if missing: raise ValueError('Missing model(s); install first: '+', '.join('ollama pull '+m for m in missing))
        pre=dict(script_sha256=fh(__file__),data_sha256=sha(js(data)),digests={m:tags[m] for m in MODELS+[EMBED]},
                 options=OPTIONS,instruction=INSTRUCTION,parser=POLICY,seed=SEED)
        pp=args.out/'protocol.json'
        if pp.exists():
            if json.loads(pp.read_text(encoding='utf-8'))!=pre: raise ValueError('Frozen model/script/protocol changed; preserve prior files')
        else: save(pp,pre)
        vectors,cache_sha=embeddings(data,args.out,tags[EMBED]);sel=selections(data,vectors)
        pool={r['id']:r for r in data['pool']};expected={}
        for model in MODELS:
            for q in data['cases']:
                for c in CONDITIONS:
                    ids=[] if c=='zero' else sel[q['id']][selection_key(c)]
                    expected[model,c,q['id']]=(q,messages(q,c,sel,pool),ids)
        spec=dict(protocol=pre,embedding_cache_sha256=cache_sha,selections=sel,bm25=dict(k1=1.5,b=.75),rrf_k=60,
            display_order='pair ID lexicographic ascending, paired label/explanation identical',retrieval_field='symbolic target goal only,no facts/rules/proof/label')
        plan=args.out/'plan.json'
        if plan.exists():
            if json.loads(plan.read_text(encoding='utf-8'))!=spec: raise ValueError('Frozen retrieval plan differs')
        else:
            if (args.out/'results.jsonl').exists(): raise ValueError('Results without plan')
            save(plan,spec)
        plan_sha=sha(js(spec));path=args.out/'results.jsonl';rows=load_results(path,plan_sha,expected,tags)
        print(f'Resume: {sum(r["successful"] for r in rows.values())}/900 successful',flush=True)
        active=None
        try:
            for model in MODELS:
                if all(rows.get(k,{}).get('successful') for k in expected if k[0]==model): continue
                api('generate',dict(model=EMBED,keep_alive=0))
                other=MODELS[1] if model==MODELS[0] else MODELS[0]
                api('generate',dict(model=other,keep_alive=0))
                active=model;print('Running sequentially:',model,flush=True)
                consecutive_errors=0
                for i,q in enumerate(data['cases']):
                    for c in CONDITIONS[i%15:]+CONDITIONS[:i%15]:
                        key=(model,c,q['id'])
                        if rows.get(key,{}).get('successful'):continue
                        _,ms,ids=expected[key];start=time.time()
                        r=dict(model=model,model_digest=tags[model],condition=c,id=q['id'],question_hash=q['question_hash'],
                            gold=q['answer'],messages=ms,selected_ids=ids,plan_sha256=plan_sha)
                        try:
                            res=api('chat',dict(model=model,messages=ms,options=OPTIONS,stream=False,keep_alive='10m'))
                            if res.get('done') is not True: raise ValueError('Incomplete model response')
                            pred,strict=parse(res['message']['content'])
                            r.update(successful=True,response=res,prediction=pred,strict_format=strict,correct=pred==r['gold']);consecutive_errors=0
                        except Exception as e:r.update(successful=False,error=str(e));consecutive_errors+=1
                        r['elapsed_seconds']=round(time.time()-start,3);append(path,r);rows[key]=r
                        done=sum(x['successful'] for x in rows.values());mdone=sum(x['successful'] for (m,_,_),x in rows.items() if m==model)
                        cdone=sum(x['successful'] for (m,cc,_),x in rows.items() if m==model and cc==c)
                        print(f'[{done}/900] {model} [{mdone}/450] {c} [{cdone}/30] correct={r.get("correct")} time={r["elapsed_seconds"]}s'+(' ERROR='+r['error'] if not r['successful'] else ''),flush=True)
                        if consecutive_errors>=3:raise RuntimeError('Three consecutive request errors; saved results. Resolve API problem and rerun.')
                        if r['successful'] and r['response'].get('prompt_eval_count',0)>=15500: raise RuntimeError('Context near limit; saved diagnostic response. Inspect before continuing.')
        except KeyboardInterrupt: print('Interrupted. Saved completed records; rerun same command to resume.',flush=True)
        finally:
            if active:
                try: api('generate',dict(model=active,keep_alive=0))
                except Exception: pass
            summary=summarize(rows,data);save(args.out/'summary.json',summary)
            print('Summary: '+js(summary),flush=True);print('Results:',path,flush=True)
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
