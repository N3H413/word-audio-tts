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

