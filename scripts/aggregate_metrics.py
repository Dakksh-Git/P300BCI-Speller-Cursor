import json
import pathlib
import csv
from statistics import mean, pstdev

MODELS_DIR = pathlib.Path('models')
OUTPUT_JSON = MODELS_DIR / 'metrics_summary.json'
OUTPUT_CSV = MODELS_DIR / 'metrics_summary.csv'

FIELDS = [
    'subject', 'accuracy', 'accuracy_std', 'auc', 'auc_std',
    'tn', 'fp', 'fn', 'tp'
]

def load_subject_metrics(path: pathlib.Path):
    with path.open('r', encoding='utf-8') as f:
        data = json.load(f)
    # Subject from filename: subjectN_cv_results.json
    name_part = path.name.split('_')[0]  # subject1
    subject_id = name_part.replace('subject', '')
    cm = data.get('confusion_matrix', [[0,0],[0,0]])
    tn, fp = cm[0]
    fn, tp = cm[1]
    return {
        'subject': int(subject_id) if subject_id.isdigit() else subject_id,
        'accuracy': data.get('accuracy'),
        'accuracy_std': data.get('accuracy_std'),
        'auc': data.get('auc'),
        'auc_std': data.get('auc_std'),
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'tp': tp,
    }

def main():
    json_files = sorted(MODELS_DIR.glob('subject*_cv_results.json'))
    if not json_files:
        print('No CV results JSON files found.')
        return
    rows = [load_subject_metrics(p) for p in json_files]

    # Overall summary
    overall = {
        'subjects': len(rows),
        'mean_accuracy': mean([r['accuracy'] for r in rows if r['accuracy'] is not None]),
        'mean_auc': mean([r['auc'] for r in rows if r['auc'] is not None]),
        'total_fp': sum(r['fp'] for r in rows),
        'total_tp': sum(r['tp'] for r in rows),
        'total_fn': sum(r['fn'] for r in rows),
        'total_tn': sum(r['tn'] for r in rows),
    }

    summary = {
        'per_subject': rows,
        'overall': overall,
    }

    with OUTPUT_JSON.open('w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    with OUTPUT_CSV.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f'Wrote {OUTPUT_JSON} and {OUTPUT_CSV}')

if __name__ == '__main__':
    main()
