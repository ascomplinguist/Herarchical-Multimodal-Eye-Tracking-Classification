"""Dyslexia/ETDD70 raw event adapter; full-screen coordinates, no ROI crop."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
from ..representation_reading import Bounds


def iter_observations(root: Path, width=1680., height=1050., *, require_complete=True):
    """Read ETDD70 labels and T1/T4/T5 event files and yield one observation per participant and task."""
    labels=pd.read_csv(root/'dyslexia_class_label.csv')
    if labels.subject_id.duplicated().any() or not labels.class_id.isin([0,1]).all():
        raise ValueError('Invalid Dyslexia labels')
    by_id=dict(zip(labels.subject_id.astype(int),labels.class_id.astype(int)))
    paths=sorted((root/'data'/'data').glob('Subject_*_fixations.csv'))
    if not paths:raise ValueError('No Dyslexia fixation files')
    seen=set()
    for path in paths:
        match=re.fullmatch(r'Subject_(\d+)_T([145])_.*_fixations\.csv',path.name)
        if not match:continue
        sid=int(match[1]);task='T'+match[2]
        if sid not in by_id or (sid,task) in seen:raise ValueError('Unknown/duplicate subject task')
        seen.add((sid,task))
        raw=pd.read_csv(path).sort_values(['start_ms','end_ms'],kind='stable')
        required=['fix_x','fix_y','duration_ms','start_ms','end_ms','aoi_line']
        if not set(required)<=set(raw):raise ValueError(f'Missing fixation columns: {path}')
        fix=pd.DataFrame({out:pd.to_numeric(raw[src],errors='coerce') for out,src in
            [('x','fix_x'),('y','fix_y'),('duration_ms','duration_ms'),('start_ms','start_ms'),('end_ms','end_ms')]})
        # Keep all rows, including invalid events, to avoid bridging them.
        fix['line']=raw.aoi_line
        fix['valid_aoi']=raw.aoi_line.astype('string').str.fullmatch(r'line_\d+').fillna(False)
        sacraw=pd.read_csv(path.with_name(path.name.replace('_fixations.csv','_saccades.csv')))
        sac=sacraw[['start_x','start_y','end_x','end_y','duration_ms']].apply(pd.to_numeric,errors='coerce')
        yield dict(dataset='dyslexia',subject_id=sid,observation_id=task,content_id=task,
            segment_index=0,segment_count=1,label=by_id[sid],stratify_label=by_id[sid],
            fixations=fix.reset_index(drop=True),saccades=sac,bounds=Bounds(0.,0.,float(width),float(height)))
    expected={(sid,t) for sid in by_id for t in ['T1','T4','T5']}
    if require_complete and seen!=expected:raise ValueError('Incomplete Dyslexia subject/task coverage')
