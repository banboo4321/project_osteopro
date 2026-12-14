"""Read only explicitly supplied report classes; retain a private review ledger."""
from collections import Counter
from pathlib import Path
import re
import pandas as pd
from .common import normalize_id, sha256, write_json

CLASSES = ['正常', '骨量减少', '骨质疏松']
REVIEW_PATTERN = re.compile(r'待复核|需复核|建议复核|待核查|需核查|待核实|需核实|推断|无法可靠|不确定|无分类图|未生成分类图')


def build_labels(sources, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, provenance = [], []
    for source in map(Path, sources):
        frame = pd.read_excel(source, sheet_name='腰椎骨密度', dtype=object, keep_default_na=False)
        for column in ('ID', '首图分类', '分类判定方式', '分类备注'):
            if column not in frame:
                raise ValueError(f'{source.name}: missing column {column}')
        provenance.append({'file': source.name, 'sha256': sha256(source), 'rows': len(frame)})
        for index, row in frame.iterrows():
            pid = normalize_id(row['ID'])
            category = str(row['首图分类']).strip()
            method, note = str(row['分类判定方式']).strip(), str(row['分类备注']).strip()
            reasons = []
            if not re.fullmatch(r'\d+', pid):
                reasons.append('missing_or_unresolved_patient_id')
            if category not in CLASSES:
                reasons.append('missing_or_unknown_class')
            if REVIEW_PATTERN.search(method + ' ' + note):
                reasons.append('classification_review_required')
            records.append({'patient_id': pid, 'class_name': category, 'source_file': source.name,
                            'source_row': int(index) + 2, 'method': method, 'note': note,
                            'reason': ';'.join(reasons)})
    ledger = pd.DataFrame(records)
    clean, duplicates = [], []
    for pid, rows in ledger.groupby('patient_id', sort=True, dropna=False):
        names = set(rows['class_name'])
        if len(rows) > 1:
            duplicates.append({'patient_id': pid, 'source_rows': len(rows),
                               'class_names': '|'.join(sorted(names)),
                               'resolution': 'review' if len(names) > 1 or rows.reason.ne('').any() else 'same_class_merged'})
        if len(names) > 1:
            ledger.loc[rows.index, 'reason'] = ledger.loc[rows.index, 'reason'].map(lambda s: (s + ';' if s else '') + 'conflicting_classes_for_patient')
        elif rows.reason.ne('').any():
            for idx in rows.index:
                if not ledger.loc[idx, 'reason']:
                    ledger.loc[idx, 'reason'] = 'another_source_for_patient_requires_review'
        else:
            name = next(iter(names))
            clean.append({'patient_id': pid, 'label': CLASSES.index(name), 'class_name': name,
                          'source_files': '|'.join(sorted(set(rows.source_file))),
                          'source_rows': '|'.join(f'{r.source_file}:{r.source_row}' for r in rows.itertuples())})
    clean = pd.DataFrame(clean, columns=['patient_id', 'label', 'class_name', 'source_files', 'source_rows'])
    review = ledger[ledger.reason.ne('')].copy()
    clean.to_csv(output / 'labels_clean.csv', index=False, encoding='utf-8-sig')
    review.to_csv(output / 'labels_review.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(duplicates, columns=['patient_id', 'source_rows', 'class_names', 'resolution']).to_csv(output / 'duplicate_ids.csv', index=False, encoding='utf-8-sig')
    summary = {'classes': dict(enumerate(CLASSES)), 'sources': provenance, 'input_rows': len(ledger),
               'clean_patients': len(clean), 'clean_class_counts': dict(Counter(clean.class_name)),
               'review_source_rows': len(review), 'review_patient_ids': int(review.patient_id.nunique()),
               'duplicate_patient_ids': len(duplicates),
               'policy': 'Explicit report class only; unresolved classes, inferred classes and conflicting patients go to review. Same-class duplicates merge by exact patient ID. Non-classification BMD/Z missingness is not a class exclusion.'}
    write_json(output / 'label_summary.json', summary)
    return summary
