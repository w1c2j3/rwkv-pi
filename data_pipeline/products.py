"""Two export products: frozen questions, or questions plus reviewed teacher training rows.

No model requests occur here. Collection adapters consume the frozen question set and
return independently reviewed, canonically packed runs. Models never share a train file.
"""
from pathlib import Path
import collections,hashlib,json,os,re,shutil,tempfile
from urllib.parse import urlsplit
from pipeline.datakit import require_data_root

def _check(cond,msg=''):
    if not cond:raise AssertionError(msg or 'Validation failed')
def digest(raw):return hashlib.sha256(raw).hexdigest()
def encoded(value):return (json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n').encode()
def read(path):return json.loads(Path(path).read_text())
def write(path,value):
    path=Path(path);data=encoded(value)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.'+path.name+'.',suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as f:f.write(data)
        os.replace(tmp,path)
    except Exception:
        try:os.unlink(tmp)
        except OSError:pass
        raise
def question_identity(bundle):
    t=bundle['task']
    return digest(encoded({'task':t,'followups':bundle.get('followups',[])}))
def profile_identity(profile):
    # Keys and credential locations do not enter dataset metadata or identity.
    fields=('provider','model','baseUrl','api','thinking','contextWindow','maxTokens','samplingParams','compat','systemPromptProfile','appendSystemPrompt','promptSuffix','protocol','adapterRevision','runtimeRevision','studentProfile','historyMode','editMode','epochBudgetTokens','epochKeepRecentPairs','epochMaxResultTokens')
    selected={k:profile[k]for k in fields if k in profile}
    for field in ('provider','model','baseUrl','api','thinking','protocol'):_check(selected.get(field),field)
    url=urlsplit(selected['baseUrl']);_check(url.scheme in ('https','http') and url.hostname and not (url.username or url.password or url.query or url.fragment),'Endpoint must not contain credentials')
    _check(selected['protocol']=='canonical XML+JSON','Explicit protocol migration required')
    return digest(encoded(selected)),selected
def fresh(out):
    out=require_data_root(Path(out));out.mkdir(parents=True,exist_ok=False);return out

def export_questions(sources,out):
    selected={}
    for source in sources:
        for p in sorted(Path(source).glob('*.json')):
            raw=p.read_bytes();b=json.loads(raw);t=b['task'];qid=t['id']
            _check(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,199}',qid),'Unsafe question ID')
            _check(t['schemaVersion']==1 and t.get('source') and t.get('tools'),'Invalid task metadata')
            _check(t['split']=='train' and t.get('files') and t.get('checks') and t.get('prompt'),'Incomplete train question')
            identity=question_identity(b)
            if qid in selected:
                _check(selected[qid][2]==identity,'Conflicting revisions require an explicit source selection')
                continue
            selected[qid]=(raw,b,identity)
    _check(selected,'No question bundles')
    out=fresh(out);(out/'bundles').mkdir()
    rows=[]
    for qid,(raw,b,identity) in sorted(selected.items()):
        rel='bundles/'+qid+'.json';(out/rel).write_bytes(raw)
        rows.append({'id':qid,'path':rel,'bundleSha256':digest(raw),'questionSha256':identity,'family':b['task']['family'],'domain':b['task'].get('domain',b.get('review',{}).get('domain')),'questionReview':b.get('review',{}).get('semanticReview','unspecified')})
    manifest={'schemaVersion':1,'mode':'questions','questionSetId':digest(encoded([(r['id'],r['questionSha256'])for r in rows])),'questionCount':len(rows),'trajectoryCount':0,'trainingRows':0,'questions':rows}
    write(out/'manifest.json',manifest);return manifest

def load_questions(root):
    root=Path(root);m=read(root/'manifest.json');_check(m['mode']=='questions','Expected questions manifest')
    for r in m['questions']:
        raw=(root/r['path']).read_bytes()
        _check(digest(raw)==r['bundleSha256'] and question_identity(json.loads(raw))==r['questionSha256'],'Question snapshot changed')
    _check(m['questionSetId']==digest(encoded([(r['id'],r['questionSha256'])for r in m['questions']])),'Question set digest mismatch')
    return m

def plan_trajectories(questions,profiles,out):
    q=load_questions(questions);plans=[];seen=set()
    for profile in profiles:
        key,spec=profile_identity(profile);_check(key not in seen,'Duplicate teacher profile');seen.add(key)
        plans.append({'profileId':key,'teacher':spec,'jobs':[{'questionId':r['id'],'questionSha256':r['questionSha256'],'jobId':digest(encoded([r['questionSha256'],key])),'state':'pending'}for r in q['questions']]})
    _check(plans,'No teacher profiles planned')
    out=fresh(out)
    result={'schemaVersion':1,'mode':'trajectories','state':'planned','questionsRoot':str(Path(questions).resolve()),'questionSetId':q['questionSetId'],'questionCount':q['questionCount'],'teachers':plans,'trainingRows':0,'authorizedToStart':False}
    write(out/'plan.json',result);return result

def export_training(questions,entries,out):
    """entries: profile + run + review + packedDataset per completed attempt.

    Packed files must come from the existing native XML renderer/tokenizer exporter.
    This function selects exact source rows; it never invents or edits a teacher answer.
    """
    qm=load_questions(questions);qmap={r['id']:r for r in qm['questions']};prepared=[];identities=set()
    for entry in entries:
        profile=read(entry['profile']);pk,ps=profile_identity(profile)
        raw=Path(entry['run']).read_bytes();run=json.loads(raw);review=read(entry['review']);qid=run['task']['id'];q=qmap[qid]
        bundle=read(Path(questions)/q['path']);expected=question_identity({**bundle,'task':run['task']})
        _check(expected==q['questionSha256'],'Run used another question revision')
        _check(run.get('teacherProfileId')==pk and run.get('questionSha256')==q['questionSha256'],'Collection profile identity missing or changed')
        _check(run['model']=={'provider':ps['provider'],'id':ps['model']},'Teacher mismatch')
        is_sec_audit=bundle['task'].get('domain')=='security-audit-orchestration'
        _check(run['role']=='teacher' and run['status']=='passed' and all(c['passed']for c in run.get('checks',[])),'Run not verified passed')
        if is_sec_audit:
            _check(run.get('auditVerification',{}).get('passed') is True,'Passed security audit verification required')
        else:
            _check(run.get('checks'),'Checks required')
        generation=run.get('generation',{})
        for k,gk in [('thinking','thinkingLevel'),('contextWindow','contextWindow'),('maxTokens','maxTokens')]:
            if k in ps:_check(generation.get(gk)==ps[k],'Generation profile mismatch: '+k)
        for field in ('appendSystemPrompt','promptSuffix','historyMode'):
            if field in ps:_check(run.get(field)==ps[field],'Prompt profile mismatch: '+field)
        if run.get('dagger'):
            supervised_steps=[s for s in run.get('steps',[]) if s.get('supervised') is not False and not s.get('excludedFromTraining')]
            _check(supervised_steps,'DAgger run missing supervised teacher steps')
            _check(all(s.get('actor')=='teacher' and (s.get('response') or {}).get('provider')==ps['provider'] and (s.get('response') or {}).get('model')==ps['model'] for s in supervised_steps),'Mixed teacher messages in DAgger supervised steps')
        else:
            assistants=[m for m in run['messages']if m['role']=='assistant']
            _check(assistants and all(m.get('provider')==ps['provider'] and m.get('model')==ps['model']for m in assistants),'Mixed teacher messages')
        if bundle.get('followups'):
            turns=run.get('conversation',{}).get('turns',[])
            expected_prompts=[bundle['task']['prompt']]+[(t if isinstance(t,str) else t['prompt'])for t in bundle['followups']]
            _check(run.get('conversation',{}).get('allTurnsCompleted') and [t['userPrompt']for t in turns]==expected_prompts,'Follow-up mismatch')
        if bundle['task'].get('domain') in ('agent-orchestration','security-audit-orchestration'):
            _check(run.get('collectionMode')=='real-teacher-rwkv-delegation-v1' and run.get('delegationAcceptance',{}).get('passed'),'Real RWKV delegation required')
        _check(review.get('verdict')=='pass' and review.get('reviewer') and review.get('notes'),'Review must pass with reviewer and notes')
        _check(review.get('runSha256')==digest(raw) and review.get('questionSha256')==q['questionSha256'] and review.get('profileId')==pk,'Stale review')
        _check(type(review.get('effectiveToolCalls'))is int and review['effectiveToolCalls']>=20,'Insufficient effectiveToolCalls')
        _check(all(review.get(k)is True for k in ['semanticPassed','wirePassed','scopePassed','noPadding']),'Incomplete trajectory review')
        packed=Path(entry['packedDataset']);pm=read(packed/'manifest.json')
        _check(pm['format']=='rwkv-lightning-segments-eos-target-v2' and pm['requiredTrainingCapability']=='segment-end-target-v1','Unsupported packed dataset format')
        _check(pm.get('toolFormat')=='xml' and pm.get('promptVersion')=='rwkv-pi-xml-continuation-v3','Unsupported packed toolFormat/promptVersion')
        _check(any(s['runId']==run['runId'] and s['sha256']==digest(raw)for s in pm['sources']),'Packed source mismatch')
        data=(packed/'train.jsonl').read_bytes();_check(digest(data)==pm['files']['train.jsonl'],'Packed train.jsonl hash mismatch')
        lines=data.splitlines(keepends=True);rows=[r for r in pm['rows']if r['split']=='train'];_check(len(lines)==len(rows),'Packed row count mismatch')
        chosen=[(r,l)for r,l in zip(rows,lines)if r['runId']==run['runId']];_check(chosen,'Run missing from packed dataset')
        for _,line in chosen:
            segments=json.loads(line)['segments'];_check(segments and any(s.get('train')for s in segments),'Packed row has no trained segments')
            _check(all(s.get('end_target')is not None for s in segments if s.get('train')),'Missing end_target on trained segment')
            for idx,s in enumerate(segments):
                if idx < len(segments) - 1:
                    _check('<EOD>' not in s.get('text',''),'Embedded <EOD> in non-final packed segment')
                if s.get('end_target') == 0 and idx + 1 < len(segments):
                    _check(not segments[idx + 1].get('train'),'end_target=0 must not be followed by a trained segment')
        _check(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,199}',run['runId']),'Unsafe run ID')
        key=(pk,run['runId']);_check(key not in identities,'Duplicate run');identities.add(key)
        prepared.append((pk,ps,q,run,raw,review,chosen,pm))
    _check(prepared,'No reviewed training rows')
    by_pk={}
    for pk in sorted({x[0]for x in prepared}):
        items=[x for x in prepared if x[0]==pk]
        # Tokenizer and engine identity cannot silently change within one training file.
        signatures={tuple(x[7][k]for k in ['engineRevision','vocabSha256','promptVersion','requiredTrainingCapability'])for x in items}
        _check(len(signatures)==1,'Incompatible packed dataset signatures within one teacher profile')
        by_pk[pk]=items
    out=fresh(out);shutil.copytree(questions,out/'questions')
    result={'schemaVersion':1,'mode':'trajectories','state':'reviewed_training_export','questionSetId':qm['questionSetId'],'questionCount':len({x[2]['id']for x in prepared}),'trajectoryCount':len(prepared),'trainingRows':0,'teachers':[]}
    for pk,items in by_pk.items():
        folder=out/'teachers'/pk[:16];folder.mkdir(parents=True);(folder/'runs').mkdir();(folder/'reviews').mkdir()
        index=[]
        with (folder/'train.jsonl').open('wb')as stream:
            for _,ps,q,run,raw,review,chosen,pm in items:
                (folder/'runs'/f"{run['runId']}.json").write_bytes(raw);write(folder/'reviews'/f"{run['runId']}.json",review)
                for row,line in chosen:stream.write(line if line.endswith(b'\n') else line+b'\n');index.append({**row,'questionId':q['id'],'questionSha256':q['questionSha256'],'profileId':pk,'sourceRunSha256':digest(raw)})
        teacher={'profileId':pk,'teacher':items[0][1],'questionCount':len({x[2]['id']for x in items}),'trajectoryCount':len(items),'trainingRows':len(index),'counts':{'train':len(index),'validation':0,'test':0},'engineRevision':items[0][7]['engineRevision'],'vocabSha256':items[0][7]['vocabSha256'],'promptVersion':items[0][7]['promptVersion'],'requiredTrainingCapability':items[0][7]['requiredTrainingCapability'],'toolFormat':'xml','sources':[{'runId':x[3]['runId'],'sha256':digest(x[4])}for x in items],'format':'rwkv-lightning-segments-eos-target-v2','protocol':'canonical XML+JSON','rows':index,'files':{'train.jsonl':digest((folder/'train.jsonl').read_bytes())}}
        teacher.update(schemaVersion=2,tokenizerProof=items[0][7].get('tokenizerProof'),maxTokens=max(r.get('tokens',0)for r in index),requiredCtx=max(r.get('tokens',0)for r in index),verification='Exact rows selected from reviewed native packs; teacher profiles remain separate')
        for split in ['validation','test']:
            (folder/(split+'.jsonl')).write_bytes(b'');teacher['files'][split+'.jsonl']=digest(b'')
        write(folder/'manifest.json',teacher);result['teachers'].append({'path':str(folder.relative_to(out)),**{k:teacher[k]for k in ['profileId','teacher','questionCount','trajectoryCount','trainingRows']}});result['trainingRows']+=len(index)
    write(out/'manifest.json',result);return result

def compare_attempts(attempts):
    """Compare only identical question revisions. Attempts retain their own model/config."""
    groups=collections.defaultdict(list)
    for row in attempts:groups[(row['questionId'],row['questionSha256'])].append(row)
    return {'questionVersions':len(groups),'questions':[{'questionId':qid,'questionSha256':qh,'attempts':rows}for (qid,qh),rows in sorted(groups.items())]}
