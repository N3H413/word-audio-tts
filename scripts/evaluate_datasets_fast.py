"""Bounded first-pass screening using the Hugging Face Dataset Viewer. No audio downloads or alignment.
Run: python scripts/evaluate_datasets_fast.py --root /content/word_audio_research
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
BUDGETS = (1000, 2000, 3000)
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

def get_json(endpoint, params, token):
    import requests
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    r = requests.get("https://datasets-server.huggingface.co/" + endpoint,
                     params=params, headers=headers, timeout=(5, 20))
    r.raise_for_status()
    return r.json()


def collect(repo, lang, preferred, token, excluded, limit):
    splits = get_json('splits', {'dataset': repo}, token)['splits']
    allowed = ('train.clean.100', 'train_clean_100', 'train')
    candidates = [s for s in splits if s['split'] in allowed]
    cfg = select_config(list(dict.fromkeys(s['config'] for s in candidates)), preferred)
    split = next(s for s in allowed if any(r['config']==cfg and r['split']==s for r in candidates))
    seen = set(excluded); sample = []; indices = []; scanned = 0; field = None; issue = ''
    script = r'\p{Script=Devanagari}' if lang=='hi' else r'\p{Script=Latin}'
    # At most five pages for each source. No shuffle and no audio URL requests.
    for offset in range(0, 500, 100):
        print(f'  requesting rows {offset}–{offset+99}', flush=True)
        try:
            page = get_json('rows', {'dataset':repo,'config':cfg,'split':split,'offset':offset,'length':100}, token)
        except Exception as exc:
            if not sample: raise
            issue = type(exc).__name__; break
        records = page['rows']
        if not records: break
        if field is None:
            names = [x['name'] for x in page.get('features', [])]
            if not names: names = list(records[0]['row'])
            field = next((f for f in TEXT_FIELDS if f in names), None)
            if field is None: raise ValueError(f'No recognized transcript column: {names}')
        for rec in records:
            scanned += 1
            text = rec['row'].get(field)
            if not isinstance(text,str) or regex.search(r'\p{N}',text): continue
            ts = words(text); norm = ' '.join(ts)
            if not ts or len(ts)>150 or not regex.search(script,norm) or norm in seen: continue
            seen.add(norm); sample.append(ts); indices.append(rec.get('row_idx'))
            if len(sample)>=limit: break
        print(f'  accepted {len(sample)}/{limit} unique transcripts', flush=True)
        if len(sample)>=limit or len(records)<100: break
    if not sample: raise ValueError('No eligible transcripts')
    return sample, {'config':cfg,'split':split,'text_field':field,'scanned':scanned,
                    'accepted':len(sample),'row_indices':indices,'page_error':issue,
                    'sampling':'first eligible rows, viewer current version (not revision-pinned)'}


def main():
    import hashlib
    ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=Path('/content/word_audio_research'))
    ap.add_argument('--limit',type=int,default=300); ap.add_argument('--refresh',action='store_true')
    args=ap.parse_args()
    if not 1 <= args.limit <= 500: ap.error('--limit must be between 1 and 500')
    root=args.root; out=root/'dataset_screening_fast'; out.mkdir(parents=True,exist_ok=True)
    manifest=read_csv(root/'utterances.csv'); chunks=read_csv(root/'word_chunks.csv')
    test={}; base={}; excluded={}
    for lang in ('hi','en'):
        rows=[r for r in manifest if r['language']==lang]
        train=[r for r in rows if r['split']=='train']; held=[r for r in rows if r['split']=='test']
        ids={r['utterance_id'] for r in train}
        base[lang]={r['word'] for r in chunks if r['utterance_id'] in ids and r['language']==lang}
        test[lang]=[words(r['normalized_text']) for r in held]
        excluded[lang]={' '.join(words(r['normalized_text'])) for r in rows}
        if not base[lang] or not test[lang] or not all(test[lang]): raise ValueError(f'Missing pilot or held-out data for {lang}')
    write_csv(out/'pilot_baseline.csv',[{'language':l,'unique_words':len(base[l]),**coverage(base[l],test[l])} for l in ('hi','en')])
    token=os.environ.get('HF_TOKEN'); summary=[]; curves=[]; status=[]
    for lang,repo,prefs in CANDIDATES:
        print(f'\n{lang}: {repo}',flush=True)
        ident={'language':lang,'dataset':repo}
        cache=out/(lang+'_'+repo.replace('/','__')+'.json')
        start=time.monotonic()
        try:
            signature=hashlib.sha256('\n'.join(sorted(excluded[lang])).encode()).hexdigest()
            saved=json.loads(cache.read_text(encoding='utf-8')) if cache.exists() and not args.refresh else {}
            if saved.get('signature')==signature and saved.get('limit')==args.limit:
                sample=saved['sample']; meta=saved['metadata']; print('  cached',flush=True)
            else:
                sample,meta=collect(repo,lang,prefs,token,excluded[lang],args.limit)
                write_json(cache,{'signature':signature,'limit':args.limit,'sample':sample,'metadata':meta})
            ident.update(config=meta['config'],split=meta['split'])
            summary.append({**ident,'utterances':len(sample),'mean_words_per_utterance':round(sum(map(len,sample))/len(sample),2),**evaluate(sample,test[lang],base[lang])})
            for b in BUDGETS:
                m=evaluate(sample,test[lang],base[lang],b)
                if m is not None: curves.append({**ident,'token_budget':b,**m})
            status.append({**ident,'status':'ok' if len(sample)==args.limit else 'short_sample',**{k:v for k,v in meta.items() if k!='row_indices'},'seconds':round(time.monotonic()-start,2)})
        except Exception as exc:
            msg=str(exc).splitlines()[0][:250] if str(exc) else ''
            if token: msg=msg.replace(token,'[REDACTED]')
            msg=regex.sub(r'https?://\S+|hf_[A-Za-z0-9]+','[REDACTED]',msg)
            status.append({**ident,'status':'error','error':type(exc).__name__+': '+msg,'seconds':round(time.monotonic()-start,2)})
            print('  skipped:',status[-1]['error'],flush=True)
        write_csv(out/'dataset_comparison.csv',summary); write_csv(out/'coverage_by_token_budget.csv',curves); write_csv(out/'source_status.csv',status)
    print(f'\nResults: {out}',flush=True)
    if not summary: raise SystemExit('No datasets screened; inspect source_status.csv')

if __name__=='__main__': main()
