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

