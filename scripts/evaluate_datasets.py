"""Text-only screening of candidate word-audio sources. No audio decoding or alignment.
Run: python scripts/evaluate_datasets.py --root /content/word_audio_research
Output is local research data; do not commit raw transcripts without checking rights.
"""
import argparse
import csv
import json
import os
import time
import unicodedata
from collections import Counter
from pathlib import Path
import regex

CANDIDATES = [
    ('hi', 'SPRINGLab/IndicTTS-Hindi', ('default',)),
    ('hi', 'ai4bharat/Rasa', ('hindi', 'hi', 'hin')),
    ('hi', 'ai4bharat/indicvoices_r', ('hindi', 'hi', 'hin')),
    ('en', 'SPRINGLab/IndicTTS-English', ('default',)),
    ('en', 'mythicinfinity/libritts_r', ('clean', 'all')),
]
TEXT_FIELDS = ('text_normalized', 'normalized_text', 'normalized_transcript', 'transcript_normalized', 'text', 'transcript', 'transcription', 'sentence', 'verbatim', 'text_original')
BUDGETS = (3000, 6000, 10000)
SEED = 42

def words(text):
    return regex.findall(r"\p{L}[\p{L}\p{M}]*(?:'[\p{L}\p{M}]+)*", unicodedata.normalize('NFC', str(text)).lower().replace('’', "'"))

def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))

def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)

def coverage(vocab, test):
    tok = [w for s in test for w in s]; types = set(tok)
    return {
        'token_coverage_pct': round(100*sum(w in vocab for w in tok)/len(tok), 4),
        'type_coverage_pct': round(100*len(types & vocab)/len(types), 4),
        'sentence_coverage_pct': round(100*sum(all(w in vocab for w in s) for s in test)/len(test), 4),
    }

def evaluate(sample, test, baseline, budget=None):
    tokens = [w for s in sample for w in s]
    if budget is not None and len(tokens) < budget:
        return None
    tokens = tokens if budget is None else tokens[:budget]
    counts = Counter(tokens); vocab = set(counts)
    union = baseline | vocab
    direct = coverage(vocab, test); combined = coverage(union, test); base = coverage(baseline, test)
    return {'tokens': len(tokens), 'unique_words': len(vocab),
            'words_with_3plus_occurrences': sum(n >= 3 for n in counts.values()),
            'new_types_vs_pilot': len(vocab-baseline), **direct,
            **{'combined_'+k:v for k,v in combined.items()},
            'token_gain_pp': round(combined['token_coverage_pct']-base['token_coverage_pct'],4),
            'type_gain_pp': round(combined['type_coverage_pct']-base['type_coverage_pct'],4),
            'sentence_gain_pp': round(combined['sentence_coverage_pct']-base['sentence_coverage_pct'],4)}

def select_config(names, preferred):
    lookup = {s.lower():s for s in names}
    for p in preferred:
        if p in lookup: return lookup[p]
    if preferred == ('default',) and len(names)==1: return names[0]
    raise ValueError(f'No expected config; available configs: {names}')

def collect(repo, lang, preferred, token, revision, excluded, limit):
    from datasets import get_dataset_config_names, load_dataset_builder, load_dataset
    configs = get_dataset_config_names(repo, revision=revision, token=token)
    config = select_config(configs, preferred)
    builder = load_dataset_builder(repo, name=config, revision=revision, token=token)
    data_files = builder.config.data_files
    if not data_files:
        raise ValueError('No directly accessible data files; no audio-loading fallback used')
    splits = list(data_files)
    split = next((s for s in ('train.clean.100','train_clean_100','train') if s in splits), None)
    if split is None: raise ValueError(f'No supported training split: {splits}')
    features = builder.info.features or {}
    field = next((f for f in TEXT_FIELDS if f in features), None)
    if field is None: raise ValueError(f'No recognized transcript column in {list(features)}')
    files = list(data_files[split])
    if not files or not all(str(f).split('?')[0].endswith('.parquet') for f in files):
        raise ValueError('Expected Parquet shards; refusing to load audio-containing non-Parquet format')
    # Direct Parquet builder, column projection BEFORE shuffle. Avoid passing original audio schema.
    ds = load_dataset('parquet', data_files={split:files}, split=split,
                      columns=[field], streaming=True, token=token)
    ds = ds.shuffle(seed=SEED, buffer_size=512)
    seen = set(excluded); sample=[]; scanned=0; rejected=Counter()
    start = time.monotonic()
    for row in ds:
        if scanned >= limit*25: break
        scanned+=1
        text=row.get(field)
        if not isinstance(text,str) or regex.search(r'\p{N}',text):
            rejected['missing_or_numeric']+=1; continue
        ts=words(text); norm=' '.join(ts)
        if not ts or len(ts)>150:
            rejected['empty_or_long']+=1; continue
        # Match target script without excluding ordinary code-switching.
        script = r'\p{Script=Devanagari}' if lang=='hi' else r'\p{Script=Latin}'
        if not regex.search(script,norm):
            rejected['no_target_script']+=1; continue
        if norm in seen:
            rejected['duplicate_or_pilot_overlap']+=1; continue
        seen.add(norm); sample.append(ts)
        if len(sample)%250==0: print(f'  {len(sample)}/{limit} accepted',flush=True)
        if len(sample)>=limit: break
    if not sample: raise ValueError('No eligible transcripts')
    return sample, {'config':config,'split':split,'text_field':field,'shards':len(files),'scanned':scanned,
                    'accepted':len(sample),'rejections':dict(rejected),'seconds':round(time.monotonic()-start,2)}

def main():
    from huggingface_hub import HfApi, get_token
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('/content/word_audio_research'))
    ap.add_argument('--limit',type=int,default=1000); ap.add_argument('--refresh',action='store_true')
    args=ap.parse_args(); root=args.root; out=root/'dataset_screening'; out.mkdir(parents=True,exist_ok=True)
    manifest=read_csv(root/'utterances.csv'); chunks=read_csv(root/'word_chunks.csv')
    test={}; base={}; excluded={}; revisions={}
    for lang in ('hi','en'):
        rows=[r for r in manifest if r['language']==lang and '_exp_' not in r['utterance_id'] and '_v1_' not in r['utterance_id']]
        train=[r for r in rows if r['split']=='train']; held=[r for r in rows if r['split']=='test']
        if len(train)!=250 or len(held)!=50: raise ValueError(f'Expected 250 pilot train and 50 development rows for {lang}')
        ids={r['utterance_id'] for r in train}; base[lang]={r['word'] for r in chunks if r['utterance_id'] in ids and r['language']==lang}
        test[lang]=[words(r['normalized_text']) for r in held]; excluded[lang]={' '.join(words(r['normalized_text'])) for r in rows}
        revisions[lang]=train[0]['revision']
        if not base[lang] or not all(test[lang]): raise ValueError(f'Empty pilot vocabulary or test for {lang}')
    write_csv(out/'pilot_baseline.csv',[{'language':l,'unique_words':len(base[l]),**coverage(base[l],test[l])} for l in ('hi','en')])
    token=os.environ.get('HF_TOKEN') or get_token(); api=HfApi(token=token)
    summary=[]; curves=[]; status=[]
    for name in ('dataset_comparison.csv','coverage_by_token_budget.csv','source_status.csv'):
        (out/name).unlink(missing_ok=True)
    for lang,repo,prefs in CANDIDATES:
        print(f'\n{lang}: {repo}',flush=True)
        cache=out/(lang+'_'+repo.replace('/','__')+'.json')
        try:
            import hashlib
            signature=hashlib.sha256('\n'.join(sorted(excluded[lang])).encode()).hexdigest()
            if cache.exists() and not args.refresh:
                saved=json.loads(cache.read_text(encoding='utf-8'))
            else: saved={}
            if saved.get('signature')==signature and saved.get('limit')==args.limit and saved.get('seed')==SEED:
                sample=saved['sample']; meta=saved['metadata']; print('  cached',flush=True)
            else:
                info=api.dataset_info(repo, revision=revisions[lang] if repo.startswith('SPRINGLab/') else None)
                revision=info.sha
                sample,meta=collect(repo,lang,prefs,token,revision,excluded[lang],args.limit)
                meta.update(revision=revision,license=str(getattr(info.card_data,'license',None) or 'not declared'),gated=str(info.gated))
                write_json(cache,{'signature':signature,'limit':args.limit,'seed':SEED,'sample':sample,'metadata':meta})
            ident={'language':lang,'dataset':repo,'revision':meta['revision']}
            summary.append({**ident,'utterances':len(sample),'status':'complete' if len(sample)==args.limit else 'short_sample',
                            'mean_words_per_utterance':round(sum(map(len,sample))/len(sample),2),**evaluate(sample,test[lang],base[lang])})
            for b in BUDGETS:
                m=evaluate(sample,test[lang],base[lang],b)
                if m is not None: curves.append({**ident,'token_budget':b,**m})
            status.append({**ident,'status':'ok',**{k:v for k,v in meta.items() if k!='rejections'},'rejections':json.dumps(meta['rejections'])})
            print('  done:',len(sample),'transcripts',flush=True)
        except Exception as exc:
            # Do not print authenticated URLs or token-bearing exception details.
            msg=str(exc).splitlines()[0][:350] if str(exc) else ''
            if token: msg=msg.replace(token,'[REDACTED]')
            msg=regex.sub(r'hf_[A-Za-z0-9]+','[REDACTED]',msg)
            msg=regex.sub(r'https?://\S+','[URL]',msg)
            status.append({'language':lang,'dataset':repo,'status':'error','error':type(exc).__name__+': '+msg})
            print('  skipped:',status[-1]['error'],flush=True)
        write_csv(out/'dataset_comparison.csv',summary); write_csv(out/'coverage_by_token_budget.csv',curves); write_csv(out/'source_status.csv',status)
    print(f'\nResults: {out}',flush=True)
    if not summary: raise SystemExit('No datasets screened; inspect source_status.csv')

if __name__=='__main__': main()
