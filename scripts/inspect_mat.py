import scipy.io as sio
import numpy as np
from pathlib import Path
import argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subject', type=int, default=1)
    ap.add_argument('--data-path', type=str, default='BNCI_dataset')
    args = ap.parse_args()
    f = Path(args.data_path)/f'A{args.subject:02d}.mat'
    mat = sio.loadmat(str(f), struct_as_record=False, squeeze_me=True)
    print('Top-level keys:', [k for k in mat.keys() if not k.startswith('__')])
    if 'data' in mat:
        data = mat['data']
        attrs = [a for a in dir(data) if not a.startswith('_')]
        print('All data attributes:', attrs)
        interesting = {'X','Y','y','trial','trialinfo','StimulusCode','StimulusType','Flashing','Target','TargetChar','EOG','fs','fsample','event','events','stimulus','labels','stim','code','type'}
        print('\nInteresting fields (case-insensitive) present:')
        for a in attrs:
            if a.lower() in {s.lower() for s in interesting}:
                val = getattr(data,a)
                if isinstance(val, np.ndarray):
                    try:
                        vmin = val.min() if val.size else ''
                        vmax = val.max() if val.size else ''
                    except Exception:
                        vmin = vmax = ''
                    print(f'  {a}: ndarray shape={val.shape} dtype={val.dtype} min={vmin} max={vmax}')
                else:
                    print(f'  {a}: type={type(val)} repr={repr(val)[:120]}')
        # Additionally, print shapes for all ndarray attributes
        print('\nSummary of ndarray attributes:')
        for a in attrs:
            try:
                val = getattr(data, a)
            except Exception:
                continue
            if isinstance(val, np.ndarray):
                print(f'  {a}: shape={val.shape} dtype={val.dtype}')
    else:
        print('No top-level "data" key found.')

if __name__ == '__main__':
    main()
