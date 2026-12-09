"""Resume the IndicTTS Hindi/English word-audio pilot. Run modes in separate processes."""
import argparse, csv, hashlib, json, math, os, random, shutil, unicodedata, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import regex

SOURCES = {'hi': 'SPRINGLab/IndicTTS-Hindi', 'en': 'SPRINGLab/IndicTTS-English'}
ISO = {'hi': 'hin', 'en': 'eng'}
PARSER = argparse.ArgumentParser()
PARSER.add_argument('mode', choices=['collect','align','finalize','package'])
PARSER.add_argument('--root', type=Path, default=Path('/content/word_audio_research'))
PARSER.add_argument('--target', type=int, default=1000, help='total training utterances per language')
PARSER.add_argument('--archive', type=Path, default=Path('/content/word_dictionary_v1.zip'))

def words(text):
    return regex.findall(r"\p{L}[\p{L}\p{M}]*(?:'[\p{L}\p{M}]+)*", unicodedata.normalize('NFC', str(text)).lower().replace('’', "'"))

def read_csv(p):
    with p.open(encoding='utf-8', newline='') as f: return list(csv.DictReader(f))

def atomic_json(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(p)

def write_csv(p, rows, fields=None):
    if fields is None: fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = p.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); writer.writeheader(); writer.writerows(rows)
    tmp.replace(p)

def read_states(path):
    return [json.loads(p.read_text(encoding='utf-8')) for p in sorted(path.glob('*.json'))]

def load_pilot(root):
    m=read_csv(root/'utterances.csv'); c=read_csv(root/'word_chunks.csv')
    # Only base pilot. The failed legacy expansion used _exp_ IDs; do not double count them.
    m=[r for r in m if '_exp_' not in r['utterance_id'] and '_v1_' not in r['utterance_id']]
    ids={r['utterance_id'] for r in m if r['split']=='train'}
    c=[r for r in c if r['utterance_id'] in ids]
    for lang in SOURCES:
        tr=[r for r in m if r['language']==lang and r['split']=='train']
        te=[r for r in m if r['language']==lang and r['split']=='test']
        if len(tr)!=250 or len(te)!=50: raise RuntimeError(f'Expected pilot 250 train/50 test for {lang}; got {len(tr)}/{len(te)}. Restore original checkpoint first.')
        if any(not (root/r['audio_path']).is_file() for r in tr+te): raise RuntimeError(f'Missing pilot utterance audio for {lang}')
    if any(not (root/r['audio_path']).is_file() for r in c): raise RuntimeError('Missing pilot word clips; restore checkpoint first.')
    return m,c

def collect(root, target):
    import io
    import soundfile as sf
    from datasets import load_dataset, Audio
    from huggingface_hub import get_token
    pilot,_=load_pilot(root)
    state=root/'v1_state'/'collected'
    state.mkdir(parents=True,exist_ok=True)
    for lang, repo in SOURCES.items():
        base=[r for r in pilot if r['language']==lang]
        prev=sorted([r for r in read_states(state) if r['language']==lang],key=lambda r:int(r['train_order']))
        seen={' '.join(words(r['normalized_text'])) for r in base+prev}
        count=250+len(prev)
        if count>=target: print(lang, 'already collected',count,flush=True); continue
        revision=base[0]['revision']
        if not revision: raise RuntimeError('Original revision missing')
        # No shuffle buffer: avoid storing multiple audio rows in RAM. Stable stream order.
        ds=load_dataset(repo, split='train', streaming=True, revision=revision, token=get_token())
        ds=ds.cast_column('audio', Audio(decode=False))
        errors=0
        for source_idx,row in enumerate(ds):
            text=str(row['text']).strip(); tokens=words(text); norm=' '.join(tokens)
            if not tokens or norm in seen or regex.search(r'\p{N}',text): continue
            try:
                a=row['audio']; source=io.BytesIO(a['bytes']) if a['bytes'] is not None else a['path']
                wave,sr=sf.read(source,dtype='float32')
                if wave.ndim>1: wave=wave.mean(axis=1)
                duration=len(wave)/sr
                if not .5<=duration<=20: continue
                uid=f'{lang}_v1_'+hashlib.sha256(norm.encode('utf-8')).hexdigest()[:20]
                path=root/'utterances'/lang/f'{uid}.flac'; path.parent.mkdir(parents=True,exist_ok=True)
                sf.write(path,wave,sr)
                # Gender is not a verified speaker identity.
                record=dict(utterance_id=uid,language=lang,dataset=repo,revision=revision,text=text,normalized_text=norm,
                    audio_path=str(path.relative_to(root)),sample_rate=int(sr),duration=duration,speaker_metadata=row.get('gender'),
                    speaker_id=None,word_count=len(tokens),split='train',source_stream_index=source_idx,
                    source_audio_path=a.get('path'),train_order=count+1)
                atomic_json(state/f'{uid}.json',record)
                seen.add(norm); count+=1
                if count%50==0: print(lang, 'collected',count,'/',target,flush=True)
                if count>=target: break
            except (ValueError, OSError, RuntimeError) as exc:
                errors+=1
                if errors<=3: print('Skipped audio:',str(exc)[:200],flush=True)
        print(lang,'collection total',count,'decode/write errors',errors,flush=True)
        if count<target: print('WARNING: target not reached',flush=True)
        del ds

def align(root, target):
    import torch, soundfile as sf
    from ctc_forced_aligner import load_audio,load_alignment_model,generate_emissions,preprocess_text,get_alignments,get_spans,postprocess_results
    load_pilot(root)
    if not torch.cuda.is_available(): raise RuntimeError('Connect a GPU first.')
    state=root/'v1_state'/'aligned'; state.mkdir(parents=True,exist_ok=True)
    pending=[r for r in read_states(root/'v1_state'/'collected') if int(r['train_order'])<=target and not (state/f"{r['utterance_id']}.json").exists()]
    pending.sort(key=lambda r:(r['language'],int(r['train_order'])))
    if not pending: print('Nothing new to align.'); return
    model,tokenizer=load_alignment_model('cuda',dtype=torch.float16); model.eval()
    print('GPU:',torch.cuda.get_device_name(0),'pending:',len(pending),flush=True)
    for idx,r in enumerate(pending,1):
        uid=r['utterance_id']; lang=r['language']; records=[]; error=None
        try:
            path=root/r['audio_path']; wave,sr=sf.read(path,dtype='float32')
            audio=load_audio(str(path),model.dtype,model.device)
            with torch.inference_mode():
                emissions,stride=generate_emissions(model,audio,batch_size=1)
                tokens,starred=preprocess_text(r['normalized_text'],romanize=True,language=ISO[lang],split_size='word',star_frequency='edges')
                segments,scores,blank=get_alignments(emissions,tokens,tokenizer)
                spans=get_spans(tokens,segments,blank)
                timestamps=postprocess_results(starred,spans,stride,scores)
            for j,s in enumerate(timestamps):
                start=max(0.,float(s['start'])); end=min(float(r['duration']),float(s['end'])); score=float(s['score'])
                if not .06<=end-start<=3. or not math.isfinite(score): continue
                label=words(s['text'])
                if len(label)!=1: continue
                clip=wave[int(start*sr):int(end*sr)]
                if not len(clip): continue
                cp=root/'chunks'/lang/f'{uid}_{j:03d}.flac'; cp.parent.mkdir(parents=True,exist_ok=True)
                sf.write(cp,clip,sr)
                records.append(dict(word=label[0],language=lang,utterance_id=uid,dataset=r['dataset'],speaker_metadata=r.get('speaker_metadata'),
                    audio_path=str(cp.relative_to(root)),start=start,end=end,duration=end-start,alignment_score=score))
            del audio,emissions,segments,scores,spans,timestamps,wave
        except Exception as exc:
            error=f'{type(exc).__name__}: {exc}'[:500]; records=[]
            print(uid,error,flush=True)
            if isinstance(exc,torch.cuda.OutOfMemoryError):
                # Do not mark OOM done: allow resumption.
                raise
        atomic_json(state/f'{uid}.json',{'utterance_id':uid,'chunks':records,'error':error})
        if idx%25==0 or idx==len(pending): print('Aligned',idx,'/',len(pending),flush=True)

def finalize(root,target):
    import soundfile as sf
    pilot,old=load_pilot(root)
    new=[r for r in read_states(root/'v1_state'/'collected') if int(r['train_order'])<=target]
    states={s['utterance_id']:s for s in read_states(root/'v1_state'/'aligned')}
    # Keep collected-but-not-aligned records visible in the manifest and yield denominator.
    manifest=pilot+new
    training=[r for r in manifest if r['split']=='train']
    order={}
    for lang in SOURCES:
        for i,r in enumerate([r for r in pilot if r['language']==lang and r['split']=='train'],1): order[r['utterance_id']]=i
    order.update({r['utterance_id']:int(r['train_order']) for r in new})
    for r in manifest:
        r['train_order']=order.get(r['utterance_id'],'')
        r.setdefault('speaker_id','')
    by_uid=defaultdict(list)
    for r in old: by_uid[r['utterance_id']].append(r)
    for r in new:
        for c in states.get(r['utterance_id'],{}).get('chunks',[]): by_uid[r['utterance_id']].append(c)
    valid=[]; audit=[]; pilot_ids={r['utterance_id'] for r in pilot}
    for r in training:
        uid=r['utterance_id']; expected=words(r['normalized_text']); pos=0; prev_end=0.; kept=[]; bad=0
        rows=sorted(by_uid[uid],key=lambda c:float(c['start']))
        for c in rows:
            try:
                label=words(c['word']); start=float(c['start']); end=float(c['end']); score=float(c['alignment_score'])
                if len(label)!=1 or not all(map(math.isfinite,[start,end,score])) or not (.06-1e-6<=end-start<=3.+1e-6) or start<0 or end>float(r['duration'])+1e-5 or start<prev_end-0.001: raise ValueError('invalid bounds/label')
                path=root/c['audio_path']; info=sf.info(path)
                if info.frames<=0 or abs(info.duration-(end-start))>max(.01,2/info.samplerate): raise ValueError('duration mismatch')
                # Match a subsequence of the transcript, allowing missing tokens but not invented labels.
                next_pos=expected.index(label[0],pos)
                pos=next_pos+1; prev_end=end
                kept.append(dict(c,word=label[0],start=start,end=end,duration=end-start,alignment_score=score,
                    sample_rate=info.samplerate,frames=info.frames,word_index=next_pos,train_order=order[uid],
                    revision=r['revision'],speaker_id=r.get('speaker_id') or '',quality_status='structural_pass'))
            except (ValueError,RuntimeError,OSError,KeyError,TypeError): bad+=1
        valid.extend(kept)
        status='pilot' if uid in pilot_ids else ('not_aligned' if uid not in states else ('alignment_error' if states[uid]['error'] else 'aligned'))
        audit.append(dict(language=r['language'],utterance_id=uid,train_order=order[uid],expected_words=len(expected),raw_chunks=len(rows),valid_chunks=len(kept),rejected_chunks=bad,
            exact_sequence_match=[x['word'] for x in kept]==expected,status=status))
    out=root/'dictionary_v1'; out.mkdir(exist_ok=True)
    write_csv(out/'utterances.csv',manifest); write_csv(out/'word_chunks.csv',valid); write_csv(out/'alignment_validation.csv',audit)
    lookup={lang:defaultdict(list) for lang in SOURCES}
    for c in valid:
        lookup[c['language']][c['word']].append(dict(audio=c['audio_path'],duration=c['duration'],sample_rate=c['sample_rate'],alignment_score=c['alignment_score'],utterance_id=c['utterance_id'],speaker_id=c['speaker_id'],source=c['dataset'],word_index=c['word_index']))
    for lang in SOURCES:
        for candidates in lookup[lang].values(): candidates.sort(key=lambda x:x['alignment_score'],reverse=True)
    atomic_json(out/'word_audio_lookup.json',lookup)
    results=[]; missing=[]; rng=random.Random(42); listening=[]
    for lang in SOURCES:
        tr=[r for r in training if r['language']==lang]; te=[r for r in manifest if r['language']==lang and r['split']=='test']
        if {' '.join(words(r['normalized_text'])) for r in tr}&{' '.join(words(r['normalized_text'])) for r in te}: raise RuntimeError('Train/test text leakage')
        sentences=[words(r['normalized_text']) for r in te]; tokens=[w for s in sentences for w in s]; types=set(tokens)
        actual=len(tr); langvalid=[c for c in valid if c['language']==lang]; langaudit=[a for a in audit if a['language']==lang]
        for n in sorted(set([n for n in [250,500,1000] if n<=actual]+[actual])):
            subset=[c for c in langvalid if c['train_order']<=n]; vocab={c['word'] for c in subset}; a=[r for r in langaudit if r['train_order']<=n]
            results.append(dict(language=lang,training_utterances=n,attempted_utterances=sum(r['status']!='not_aligned' for r in a),valid_chunks=len(subset),vocabulary=len(vocab),alignment_yield_pct=100*len(subset)/sum(r['expected_words'] for r in a),token_coverage_pct=100*sum(w in vocab for w in tokens)/len(tokens),type_coverage_pct=100*len(types&vocab)/len(types),sentence_coverage_pct=100*sum(all(w in vocab for w in s) for s in sentences)/len(sentences),test_utterances=len(te)))
        for w,n in Counter(w for w in tokens if w not in lookup[lang]).most_common(): missing.append(dict(language=lang,word=w,count=n))
        # Random audit of old and new clips, not a calibrated accuracy estimate.
        for stage,pool in [('pilot',[c for c in langvalid if c['train_order']<=250]),('expansion',[c for c in langvalid if c['train_order']>250])]:
            for c in rng.sample(pool,min(10,len(pool))): listening.append(dict(language=lang,stage=stage,word=c['word'],audio_path=c['audio_path'],alignment_score=c['alignment_score'],label='',notes=''))
    write_csv(out/'coverage_curve.csv',results); write_csv(out/'missing_words.csv',missing,fields=['language','word','count'])
    if not (out/'listening_audit.csv').exists(): write_csv(out/'listening_audit.csv',listening)
    (out/'README.md').write_text('''# Hindi–English word audio dictionary v1\n\nAudio paths are relative to the parent word_audio_research directory. `word_audio_lookup.json` maps language → normalized word → candidate audio records. `word_chunks.csv` preserves utterance, source revision, original timestamps, sample rate and raw alignment score. `utterances.csv` includes fixed test transcripts (50 per language) and training corpus.\n\nPilot: 250 training utterances per language, previously buffered-shuffled. Expansion: deterministic sequential stream from the same pinned source revisions, excluding pilot/test transcripts, repeated normalized transcripts, digits, and recordings outside 0.5–20 seconds. Thus coverage estimates are for this convenience sample, not population estimates. No speaker identity has been inferred from gender.\n\nStructural checks do not establish acoustic accuracy. Raw alignment scores are not calibrated probabilities; score ordering is only a retrieval heuristic. The listening audit is manual; unfilled labels mean not evaluated. No Rasa or external test corpus is included. Original IndicTTS license applies; do not redistribute audio until permitted.\n''',encoding='utf-8')
    for r in results: print(r,flush=True)
    print('Final dictionary:',out,flush=True)

def package(root,archive):
    out=root/'dictionary_v1'
    if not (out/'word_audio_lookup.json').exists(): raise RuntimeError('Run finalize first')
    files=set(p for p in out.rglob('*') if p.is_file())
    for name in ['utterances.csv','word_chunks.csv']:
        for r in read_csv(out/name):
            p=root/r['audio_path']
            if not p.is_file(): raise RuntimeError(f'Missing {p}')
            files.add(p)
    # Preserve all referenced raw pilot and expansion audio for resumability.
    for name in ['utterances.csv','word_chunks.csv']:
        for r in read_csv(root/name):
            p=root/r['audio_path']
            if p.is_file(): files.add(p)
    for r in read_states(root/'v1_state'/'collected'):
        p=root/r['audio_path']
        if p.is_file(): files.add(p)
    for state in read_states(root/'v1_state'/'aligned'):
        for r in state['chunks']:
            p=root/r['audio_path']
            if p.is_file(): files.add(p)
    # Keep original pilot manifests and resumable expansion state as well.
    for name in ['utterances.csv','word_chunks.csv','alignment_log.csv','coverage.csv','word_audio_lookup.json']:
        if (root/name).is_file(): files.add(root/name)
    files.update(p for p in (root/'v1_state').rglob('*.json') if p.is_file())
    tmp=archive.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for p in sorted(files): z.write(p,p.relative_to(root))
    with zipfile.ZipFile(tmp) as z:
        bad=z.testzip()
        if bad: raise RuntimeError(f'Archive CRC failed for {bad}')
    tmp.replace(archive)
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    print('Verified archive:',archive,'bytes:',archive.stat().st_size,'SHA256:',h.hexdigest(),flush=True)

if __name__=='__main__':
    args=PARSER.parse_args()
    if args.target<250: PARSER.error('target must be >=250')
    if args.mode=='package': package(args.root,args.archive)
    else: {'collect':collect,'align':align,'finalize':finalize}[args.mode](args.root,args.target)
