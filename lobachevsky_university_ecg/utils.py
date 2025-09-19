import os
import numpy as np
import wfdb

symbol_to_class = {
    'p': 0,
    'n': 1,
    't': 2
}

def parse_annotations(record_path, lead_name):
    try:
        ann = wfdb.rdann(record_path, lead_name)
    except:
        return np.full(5000, 3)

    mask = np.full(5000, 3)
    start_idx = None
    current_class = None

    for i, sym in enumerate(ann.symbol):
        if sym == '(' and i + 1 < len(ann.symbol):
            next_sym = ann.symbol[i + 1].lower()
            current_class = symbol_to_class.get(next_sym, None)
            start_idx = ann.sample[i]
        elif sym == ')':
            end_idx = ann.sample[i]
            if current_class is not None and start_idx is not None:
                mask[start_idx:end_idx + 1] = current_class
            start_idx = None
            current_class = None

    return mask


def load_record(record_path):
    # Сигнал
    record = wfdb.rdrecord(record_path)
    signal = record.p_signal.T

    leads = ['i', 'ii', 'iii', 'avr', 'avl', 'avf', 'v1', 'v2', 'v3', 'v4', 'v5', 'v6']

    full_mask = np.full(5000, 3)  
    for lead in leads:
        mask = parse_annotations(record_path, lead)
        full_mask = np.where(full_mask == 3, mask, full_mask)

    return signal, full_mask

X, y = load_record('lobachevsky_university_ecg/data/1')

print(X.shape)  
print(y.shape)  
print(np.unique(y, return_counts=True))