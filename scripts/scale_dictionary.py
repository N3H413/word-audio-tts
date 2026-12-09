"""Incremental, single-writer word audio expansion. See --help. Requires HF_TOKEN.
Prepare uses local v1 and transcript indexes; run/summary require only the remote repo.
Source audio is read one pinned Parquet shard at a time, in small Arrow batches.
"""
import argparse, hashlib, io, json, math, os, tempfile, unicodedata
from pathlib import Path
from collections import defaultdict
import regex
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download, CommitOperationAdd

SOURCES = {'hi': ('ai4bharat/Rasa', 'text', 'hin'),
           'en': ('mythicinfinity/libritts_r', 'text_normalized', 'eng')}

def words(text):
    return regex.findall(r"\p{L}[\p{L}\p{M}]*(?:'[\p{L}\p{M}]+)*", unicodedata.normalize('NFC', str(text)).lower().replace('’', "'"))

def digest(s): return hashlib.sha256(s.encode('utf-8')).hexdigest()

def norm(s): return ' '.join(words(s))

def read_remote(repo, name, token, revision):
    return pd.read_parquet(hf_hub_download(repo, name, repo_type='dataset', token=token, revision=revision))

def commit(api, repo, files, message):
    parent = api.repo_info(repo, repo_type='dataset').sha
    result = api.create_commit(repo, repo_type='dataset', parent_commit=parent, commit_message=message,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(path)) for name,path in files.items()])
    print('Committed:', result.oid, message, flush=True)
    return result.oid

def snapshot(api, repo):
    info = api.repo_info(repo, repo_type='dataset')
    if not info.private: raise RuntimeError('Refusing to write to a non-private repository')
    return info.sha, set(api.list_repo_files(repo, repo_type='dataset', revision=info.sha))

def make_plan(index, manifest, vocab, lang):
    """Deduplicate normalized text, then rank shards by new types, not dev coverage."""
    source = SOURCES[lang][0]
    index = index[index.dataset.eq(source)].copy()
    if index.revision.nunique() != 1: raise ValueError('Expected exactly one pinned source revision')
    seen = set(manifest.loc[manifest.language.eq(lang), 'normalized_text'].map(norm))
    index = index[index.text.notna()].copy()
    index['normalized_text'] = index.text.map(norm)
    index = index[index.normalized_text.ne('') & ~index.normalized_text.isin(seen)]
    index = index[~index.text.map(lambda t: bool(regex.search(r'\p{N}', str(t))))]
    index = index.sort_values(['source_shard','row_in_shard']).drop_duplicates('normalized_text')
    index['text_sha256'] = index.normalized_text.map(digest)
    novel = {shard: len(set(w for s in g.normalized_text for w in s.split())-vocab) for shard,g in index.groupby('source_shard')}
    index['shard_novel_types'] = index.source_shard.map(novel)
    index['row_novel_types'] = index.normalized_text.map(lambda s: len(set(s.split())-vocab))
    index = index.sort_values(['shard_novel_types','source_shard','row_in_shard'], ascending=[False,True,True])
    return index[['language','dataset','revision','source_shard','row_in_shard','text_sha256','shard_novel_types','row_novel_types']].reset_index(drop=True)

def prepare(a,api,token):
    sha, files = snapshot(api,a.repo)
    final = a.root/'dictionary_v1'
    manifest = pd.read_csv(final/'utterances.csv')
    clips = pd.read_csv(final/'word_chunks_filtered.csv')
    if 'v1/index.parquet' not in files: raise RuntimeError('Expected existing LibriTTS-R v1 upload')
    for lang in a.langs:
        target = f'v2/plans/{lang}.parquet'
        if target in files:
            print('Plan already committed:',lang,flush=True); continue
        inputs = sorted((a.root/'transcript_index_v2'/lang).rglob('*.parquet'))
        if not inputs: raise RuntimeError(f'No transcript index for {lang}')
        index = pd.concat([pd.read_parquet(p) for p in inputs], ignore_index=True)
        plan = make_plan(index,manifest,set(clips.loc[clips.language.eq(lang),'word']),lang)
        if plan.empty: raise RuntimeError('Empty candidate plan')
        with tempfile.TemporaryDirectory() as td:
            td=Path(td); ops={}; p=td/'plan.parquet'; plan.to_parquet(p,index=False); ops[target]=p
            if lang=='hi':
                # Rasa only, not IndicTTS. Preserve v1 clip metadata and original provenance.
                seed=clips[clips.dataset.eq(SOURCES['hi'][0])].sort_values(['word','audio_path']).reset_index(drop=True)
                if seed.empty: raise RuntimeError('Missing Rasa seed clips')
                parts=[]
                for i in range(0,len(seed),1000):
                    g=seed.iloc[i:i+1000].copy().reset_index(drop=True)
                    name=f'v2/seed/hi/audio_{i//1000:04d}.parquet'; local=td/f'audio_{i//1000:04d}.parquet'
                    pd.DataFrame({'audio_path':g.audio_path,'audio_bytes':[(a.root/p).read_bytes() for p in g.audio_path]}).to_parquet(local,index=False)
                    g['shard']=name; g['row']=range(len(g)); parts.append(g); ops[name]=local
                p=td/'seed_index.parquet'; pd.concat(parts,ignore_index=True).to_parquet(p,index=False); ops['v2/seed/hi/index.parquet']=p
            p=td/'ATTRIBUTION.md'; p.write_text('''# Source attribution\n\nLibriTTS-R (Koizumi et al.): https://www.openslr.org/141/ and https://huggingface.co/datasets/mythicinfinity/libritts_r\n\nRasa (AI4Bharat, where authorized): https://huggingface.co/datasets/ai4bharat/Rasa\n\nSource licenses: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/ . Rasa access terms must also be honored. Changes: word segmentation via MMS forced alignment, mono FLAC encoding and structural/energy filtering. No endorsement implied. Plans store source locators and normalized transcript hashes, not transcript text. IndicTTS audio is not included in these uploads.\n''',encoding='utf-8'); ops['v2/ATTRIBUTION.md']=p
            commit(api,a.repo,ops,f'Prepare v2 {lang} plan and permitted seed')
        print(lang,'candidate utterances:',len(plan),flush=True)

def get_index(api,repo,token):
    sha,files=snapshot(api,repo)
    paths=sorted(p for p in files if p=='v1/index.parquet' or p=='v2/seed/hi/index.parquet' or (p.startswith('v2/batches/') and p.endswith('/index.parquet')))
    if not paths: raise RuntimeError('No cloud index')
    return sha, pd.concat([read_remote(repo,p,token,sha) for p in paths],ignore_index=True)

def encode_clips(wave,sr,expected,timestamps,meta):
    import numpy as np
    import soundfile as sf
    clips=[]; pos=0; prev_end=0.
    for seg in timestamps:
        labels=words(seg['text']); start=max(0.,float(seg['start'])); end=min(len(wave)/sr,float(seg['end'])); score=float(seg['score'])
        if len(labels)!=1 or not all(map(math.isfinite,[start,end,score])) or not .06<=end-start<=3. or start<prev_end-.001: continue
        try: at=expected.index(labels[0],pos)
        except ValueError: continue
        pos=at+1; prev_end=end
        clip=wave[int(start*sr):int(end*sr)]
        if not clip.size or not np.isfinite(clip).all(): continue
        rms=float(np.sqrt(np.mean(clip**2))); peak=float(np.max(np.abs(clip)))
        if rms<10**(-60/20) and peak<10**(-45/20): continue
        b=io.BytesIO(); sf.write(b,clip,sr,format='FLAC',subtype='PCM_16')
        clips.append(dict(meta,word=labels[0],word_index=at,start=start,end=end,duration=len(clip)/sr,sample_rate=sr,alignment_score=score,audio_path=f"v2/{meta['utterance_id']}_{at:04d}.flac",audio_bytes=b.getvalue()))
    return clips

def process(row, planned, lang, model, tokenizer, temp):
    import numpy as np, soundfile as sf, torch
    from ctc_forced_aligner import load_audio,generate_emissions,preprocess_text,get_alignments,get_spans,postprocess_results
    repo, field, iso=SOURCES[lang]
    text=row[field]; expected=words(text)
    if digest(' '.join(expected))!=planned.text_sha256: raise RuntimeError('Pinned source transcript mismatch')
    value=row['audio']; raw=value.get('bytes') if isinstance(value,dict) else value
    if not isinstance(raw,bytes): raise RuntimeError('Audio column does not embed bytes')
    with io.BytesIO(raw) as b:
        info=sf.info(b)
        if not .5<=info.duration<=20: return [],len(expected),'duration_excluded'
        b.seek(0); wave,sr=sf.read(b,dtype='float32')
    if wave.ndim>1: wave=wave.mean(axis=1)
    if not np.isfinite(wave).all(): return [],len(expected),'nonfinite_audio'
    sf.write(temp,wave,sr,format='FLAC')
    audio=load_audio(str(temp),model.dtype,model.device)
    with torch.inference_mode():
        emissions,stride=generate_emissions(model,audio,batch_size=1)
        tokens,starred=preprocess_text(' '.join(expected),romanize=True,language=iso,split_size='word',star_frequency='edges')
        segments,scores,blank=get_alignments(emissions,tokens,tokenizer)
        spans=get_spans(tokens,segments,blank)
        ts=postprocess_results(starred,spans,stride,scores)
    speaker=row.get('speaker_id')
    meta=dict(language=lang,dataset=repo,revision=planned.revision,source_shard=planned.source_shard,row_in_shard=int(planned.row_in_shard),text_sha256=planned.text_sha256,
              utterance_id=lang+'_v2_'+planned.text_sha256[:24],speaker_id=repo+':'+str(speaker) if speaker is not None else '')
    return encode_clips(wave,sr,expected,ts,meta),len(expected),'aligned'

def save_batch(api,repo,lang,records,status):
    if not status: return
    key=digest('|'.join(s['row_key'] for s in status))[:24]
    prefix=f'v2/batches/{lang}/{key}'
    with tempfile.TemporaryDirectory() as td:
        td=Path(td); ops={}
        log=td/'status.parquet'; pd.DataFrame(status).to_parquet(log,index=False); ops[prefix+'/status.parquet']=log
        if records:
            frame=pd.DataFrame(records); audio=td/'audio.parquet'; index=td/'index.parquet'
            frame[['audio_path','audio_bytes']].to_parquet(audio,index=False)
            frame=frame.drop(columns=['audio_bytes']); frame['shard']=prefix+'/audio.parquet'; frame['row']=range(len(frame)); frame.to_parquet(index,index=False)
            ops[prefix+'/audio.parquet']=audio; ops[prefix+'/index.parquet']=index
        commit(api,repo,ops,f'v2 {lang} batch {len(status)} utterances, {len(records)} clips')

def run(a,api,token):
    import pyarrow.parquet as pq, torch
    from ctc_forced_aligner import load_alignment_model
    sha, files=snapshot(api,a.repo)
    if not torch.cuda.is_available(): raise RuntimeError('GPU required')
    model,tokenizer=load_alignment_model('cuda',dtype=torch.float16); model.eval()
    for lang in a.langs:
        sha,files=snapshot(api,a.repo)
        plan=read_remote(a.repo,f'v2/plans/{lang}.parquet',token,sha)
        done=set()
        for p in sorted(files):
            if p.startswith(f'v2/batches/{lang}/') and p.endswith('/status.parquet'):
                done.update(read_remote(a.repo,p,token,sha).row_key)
        remaining=max(0,a.target-len(done)); print(lang,'committed attempts:',len(done),'remaining:',remaining,flush=True)
        if not remaining: continue
        plan['row_key']=plan.revision.astype(str)+'|'+plan.source_shard.astype(str)+'|'+plan.row_in_shard.astype(str)
        plan=plan[~plan.row_key.isin(done)].head(remaining)
        records=[]; status=[]; consecutive=0
        for (source,rev,shard), group in plan.groupby(['dataset','revision','source_shard'],sort=False):
            print('Reading',source,shard,'selected rows:',len(group),flush=True)
            wanted={int(r.row_in_shard):r for r in group.itertuples(index=False)}
            with tempfile.TemporaryDirectory(prefix='word_audio_v2_') as td:
                local=hf_hub_download(source,shard,repo_type='dataset',revision=rev,token=token,local_dir=td)
                pf=pq.ParquetFile(local); columns=[SOURCES[lang][1],'audio']; names=pf.schema_arrow.names
                if 'speaker_id' in names: columns.append('speaker_id')
                if not all(c in names for c in columns): raise RuntimeError(f'Unexpected source schema: {names}')
                offset=0
                for batch in pf.iter_batches(batch_size=8,columns=columns):
                    for i,row in enumerate(batch.to_pylist(),offset):
                        if i not in wanted: continue
                        planned=wanted.pop(i)
                        try:
                            clips,expected,state=process(row,planned,lang,model,tokenizer,Path(td)/'temp.flac'); consecutive=0; error=''
                        except torch.cuda.OutOfMemoryError: raise
                        except Exception as exc:
                            clips=[]; expected=len(words(row.get(SOURCES[lang][1],''))); state='error'; error=type(exc).__name__; consecutive+=1
                            print('Row error',i,error,flush=True)
                        records.extend(clips); status.append(dict(row_key=planned.row_key,language=lang,dataset=source,revision=rev,source_shard=shard,row_in_shard=i,text_sha256=planned.text_sha256,expected_words=expected,valid_chunks=len(clips),status=state,error=error))
                        if len(status)>=a.batch_size:
                            save_batch(api,a.repo,lang,records,status); records=[]; status=[]
                        if consecutive>=5: raise RuntimeError('Five consecutive row failures; inspect before continuing')
                    offset+=batch.num_rows
                    if not wanted: break
                if wanted: raise RuntimeError('Planned source rows missing')
                del pf
            if status: save_batch(api,a.repo,lang,records,status); records=[]; status=[]

def summary(a,api,token):
    sha,index=get_index(api,a.repo,token)
    print('Pinned repository revision:',sha)
    print(index.groupby('language').agg(clips=('word','size'),vocabulary=('word','nunique')).to_string())
    print(index.groupby('dataset').size().to_string())
    out=a.root/'v2_cloud_index.parquet'; out.parent.mkdir(parents=True,exist_ok=True); index.to_parquet(out,index=False)
    print('Cloud index:',out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','run','summary']); p.add_argument('--repo',required=True); p.add_argument('--root',type=Path,default=Path('/content/word_audio_research')); p.add_argument('--langs',nargs='+',choices=['hi','en'],default=['en']); p.add_argument('--allow-rasa',action='store_true',help='Confirm source access terms permit private derived storage'); p.add_argument('--target',type=int,default=5000,help='Cumulative v2 attempted utterances per language, excluding seed'); p.add_argument('--batch-size',type=int,default=100)
    a=p.parse_args(); token=os.environ.get('HF_TOKEN');
    if not token: p.error('HF_TOKEN required')
    if 'hi' in a.langs and a.stage!='summary' and not a.allow_rasa: p.error('Check Rasa access terms, then explicitly use --allow-rasa')
    if a.target<1 or not 1<=a.batch_size<=250: p.error('Positive target and batch size 1–250 required')
    api=HfApi(token=token); snapshot(api,a.repo)
    {'prepare':prepare,'run':run,'summary':summary}[a.stage](a,api,token)

if __name__=='__main__': main()
