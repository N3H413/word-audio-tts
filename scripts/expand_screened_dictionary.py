"""Collect audio for screened transcripts and reuse word_dictionary_pipeline.py.
Keep the pilot and dataset_screening_fast caches. No audio shuffle or full dataset download.
Viewer row identity is checked against cached normalized text; viewer is not revision pinned.
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import shutil
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import requests
import soundfile as sf
from word_dictionary_pipeline import (load_pilot, words, read_states, atomic_json,
                                      read_csv, write_csv, align, finalize, package)

SOURCES = [('hi','SPRINGLab/IndicTTS-Hindi'), ('hi','ai4bharat/Rasa'),
           ('en','mythicinfinity/libritts_r')]
MAX_TRAIN = 850  # 250 + at most two 300-row Hindi sources


def get_rows(session, repo, meta, offset, length, token):
    resp = session.get('https://datasets-server.huggingface.co/rows',
        params=dict(dataset=repo, config=meta['config'], split=meta['split'], offset=offset, length=length),
        headers={'Authorization':'Bearer '+token} if token else {}, timeout=(5,25))
    resp.raise_for_status()
    return resp.json()['rows']


def get_audio(session, value):
    assets = value if isinstance(value, list) else [value]
    # Prefer the first playable asset; do not transmit the HF token to asset hosts.
    url = next((a['src'] for a in assets if isinstance(a, dict) and isinstance(a.get('src'),str)), None)
    if not url or urlsplit(url).scheme != 'https':
        raise ValueError('No HTTPS audio asset')
    with session.get(url,stream=True,timeout=(5,20)) as r:
        r.raise_for_status()
        buf=io.BytesIO()
        for block in r.iter_content(65536):
            buf.write(block)
            if buf.tell()>20*1024*1024: raise ValueError('Audio asset >20 MB')
        buf.seek(0)
        info=sf.info(buf)
        if not .5<=info.duration<=20: raise ValueError('Duration outside 0.5–20 s')
        buf.seek(0)
        wave,sr=sf.read(buf,dtype='float32')
        if wave.ndim>1: wave=wave.mean(axis=1)
        return wave,sr


def collect(root, per_source):
    pilot,_=load_pilot(root)
    state=root/'v1_state'/'collected'; state.mkdir(parents=True,exist_ok=True)
    existing=read_states(state)
    seen={l:{' '.join(words(r['normalized_text'])) for r in pilot+existing if r['language']==l} for l in ('hi','en')}
    next_order={l:max([250]+[int(r['train_order']) for r in existing if r['language']==l]) for l in seen}
    token=os.getenv('HF_TOKEN'); reports=[]
    with requests.Session() as session:
        for lang,repo in SOURCES:
            cache=root/'dataset_screening_fast'/(lang+'_'+repo.replace('/','__')+'.json')
            obj=json.loads(cache.read_text(encoding='utf-8')); meta=obj['metadata']
            if len(obj['sample'])!=len(meta['row_indices']): raise ValueError('Screening cache length mismatch')
            wanted=dict(zip(map(int,meta['row_indices']),map(tuple,obj['sample'])))
            have=sum(r['dataset']==repo and r['language']==lang for r in existing)
            errors=0; skips=0; pages=0; last_error=''
            print(f'\n{repo}: {have}/{per_source} saved',flush=True)
            for offset in sorted({i//50*50 for i in wanted}):
                if have>=per_source: break
                try: page=get_rows(session,repo,meta,offset,50,token); pages+=1
                except Exception as exc:
                    last_error=type(exc).__name__; print('Page error:',last_error,flush=True); break
                for item in page:
                    if have>=per_source: break
                    i=int(item['row_idx']); row=item['row']
                    if i not in wanted: continue
                    text=row.get(meta['text_field'])
                    if not isinstance(text,str) or tuple(words(text))!=wanted[i]:
                        skips+=1; continue
                    norm=' '.join(wanted[i])
                    if norm in seen[lang]: continue
                    try:
                        wave,sr=get_audio(session,row.get('audio'))
                        duration=len(wave)/sr
                        uid=lang+'_v1_'+hashlib.sha256(norm.encode()).hexdigest()[:20]
                        path=root/'utterances'/lang/(uid+'.flac'); path.parent.mkdir(parents=True,exist_ok=True)
                        tmp=path.with_suffix('.tmp'); sf.write(tmp,wave,sr,format='FLAC'); tmp.replace(path)
                        speaker=row.get('speaker_id')
                        if speaker is not None: speaker=repo+':'+str(speaker)
                        # Extract the cached asset revision when present; otherwise explicitly unknown.
                        asset=row.get('audio'); asset=asset[0] if isinstance(asset,list) and asset else asset
                        src=asset.get('src','') if isinstance(asset,dict) else ''
                        m=re.search(r'/--/([a-f0-9]{40})/--/',src)
                        revision=m.group(1) if m else 'viewer_unpinned'
                        record=dict(utterance_id=uid,language=lang,dataset=repo,revision=revision,
                            text=text,normalized_text=norm,audio_path=str(path.relative_to(root)),sample_rate=int(sr),
                            duration=duration,speaker_metadata=row.get('gender'),speaker_id=speaker,word_count=len(wanted[i]),
                            split='train',source_config=meta['config'],source_split=meta['split'],source_viewer_row=i,
                            source_text_sha256=hashlib.sha256(norm.encode()).hexdigest(),train_order=next_order[lang]+1)
                        atomic_json(state/(uid+'.json'),record)
                        next_order[lang]+=1; have+=1; seen[lang].add(norm)
                        if have%10==0 or have==per_source: print(f'  saved {have}/{per_source}',flush=True)
                    except Exception as exc:
                        errors+=1; last_error=type(exc).__name__
                        if errors<=3: print('  audio error:',last_error,flush=True)
                        if errors>=10: break
                if errors>=10: break
            reports.append(dict(language=lang,dataset=repo,requested=per_source,saved=have,
                audio_errors=errors,transcript_mismatches=skips,pages=pages,last_error=last_error))
            write_csv(root/'v1_state'/'screened_collection.csv',reports)
            print(reports[-1],flush=True)


def final(root):
    finalize(root,MAX_TRAIN)
    out=root/'dictionary_v1'
    manifest=read_csv(out/'utterances.csv'); chunks=read_csv(out/'word_chunks.csv')
    validation=read_csv(out/'alignment_validation.csv')
    byid={r['utterance_id']:r for r in manifest}
    groups=defaultdict(list)
    for r in validation:
        m=byid[r['utterance_id']]; stage='pilot' if r['status']=='pilot' else 'expansion'
        groups[(r['language'],m['dataset'],stage)].append(r)
    results=[]; pools=defaultdict(list)
    for c in chunks:
        pools[(c['language'],c['dataset'],'pilot' if int(c['train_order'])<=250 else 'expansion')].append(c)
    for (lang,repo,stage),rows in sorted(groups.items()):
        expected=sum(int(r['expected_words']) for r in rows); valid=sum(int(r['valid_chunks']) for r in rows)
        results.append(dict(language=lang,dataset=repo,stage=stage,utterances=len(rows),
            attempted=sum(r['status']!='not_aligned' for r in rows),expected_words=expected,valid_chunks=valid,
            alignment_yield_pct=100*valid/expected if expected else 0,
            unique_words=len({c['word'] for c in pools[(lang,repo,stage)]})))
    write_csv(out/'source_alignment.csv',results)
    audit_path=out/'listening_audit_by_source.csv'
    previous={r['audio_path']:r for r in read_csv(audit_path)} if audit_path.exists() else {}
    rng=random.Random(42); audit=[]
    for (lang,repo,stage),pool in sorted(pools.items()):
        for c in rng.sample(pool,min(10,len(pool))):
            old=previous.get(c['audio_path'],{})
            audit.append(dict(language=lang,dataset=repo,stage=stage,word=c['word'],audio_path=c['audio_path'],
                alignment_score=c['alignment_score'],label=old.get('label',''),notes=old.get('notes','')))
    write_csv(audit_path,audit)
    for name in ('pilot_baseline.csv','dataset_comparison.csv','coverage_by_token_budget.csv','source_status.csv'):
        p=root/'dataset_screening_fast'/name
        if p.is_file(): shutil.copy2(p,out/('screening_'+name))
    report=root/'v1_state'/'screened_collection.csv'
    if report.exists(): shutil.copy2(report,out/'screened_collection.csv')
    (out/'README.md').write_text('''# Word audio dictionary v1\n\nPilot: 250 IndicTTS training utterances per language. Fixed 50 per language development texts. Expansion: selected previously screened Dataset Viewer rows from IndicTTS-Hindi, Rasa Hindi, and LibriTTS-R English; exact normalized transcript match required, repeated normalized sentences excluded, audio duration 0.5–20 seconds. Sample is convenience-based and viewer is not revision-pinned; asset revision recorded if present. Speaker IDs are source-scoped where supplied, never inferred from gender.\n\nAudio paths are relative to the archive root. `word_audio_lookup.json` maps language to word to list of candidates. `word_chunks.csv` preserves timing, provenance, sample rate and raw alignment score. `source_alignment.csv` reports structural extraction yield, not acoustic accuracy. `listening_audit_by_source.csv` is a manual audit; blank labels mean not rated. `coverage_curve.csv` measures development coverage, not a final independent test. No license clearance for redistribution is claimed; keep audio local until rights are verified.\n''',encoding='utf-8')
    print('Source-specific results:',out/'source_alignment.csv',flush=True)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['collect','align','finalize','package']); ap.add_argument('--root',type=Path,default=Path('/content/word_audio_research')); ap.add_argument('--per-source',type=int,default=25); ap.add_argument('--archive',type=Path,default=Path('/content/word_dictionary_v1.zip')); a=ap.parse_args()
    if not 1<=a.per_source<=300: ap.error('per-source must be 1–300')
    if a.stage=='collect': collect(a.root,a.per_source)
    elif a.stage=='align': align(a.root,MAX_TRAIN)
    elif a.stage=='finalize': final(a.root)
    else: package(a.root,a.archive)

if __name__=='__main__': main()
