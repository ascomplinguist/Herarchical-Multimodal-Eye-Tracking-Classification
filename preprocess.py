"""Dataset-specific preprocessing; run --help for usage."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from preprocessing.output import staged_outputs

ROOT = Path(__file__).resolve().parent
DATASETS = ('adhd', 'dyslexia', 'asd')


def configuration(dataset, path=None):
    """Load the dataset defaults or a supplied JSON file and validate supported settings."""
    path = path or ROOT / 'configs' / f'{dataset}.json'
    config = json.loads(Path(path).read_text())
    if set(config) != {'dataset', 'screen', 'representation_mode'}:
        raise ValueError('Config must contain exactly dataset, screen, representation_mode')
    if config['dataset'] != dataset or config['representation_mode'] != 'all_valid_horizontal_c3':
        raise ValueError('Dataset mismatch or unsupported representation mode')
    if set(config['screen']) != {'width', 'height'}:
        raise ValueError('screen requires width and height')
    dims = [config['screen'][k] for k in ('width', 'height')]
    if not np.isfinite(dims).all() or min(dims) <= 0:
        raise ValueError('Screen dimensions must be finite and positive')
    return config


def check_input(dataset, source, config, mode="reproduce"):
    """Parse all recordings and check maps and scalar features in memory without writing output."""
    from preprocessing.representation_reading import build_representation
    w, h = [config['screen'][k] for k in ('width', 'height')]
    count = 0
    subjects = set()
    if dataset == 'asd':
        from preprocessing.adapters.asd import load_recordings, deduplicate, extract_events
        from preprocessing.representation_asd import build_asd_representation
        recordings, _, _ = load_recordings(source)
        deduplicate(recordings)
        for rec in recordings:
            if rec.status != 'candidate':
                continue
            events, _ = extract_events(rec, w, h)
            image, scalars, qc = build_asd_representation(events, w, h)
            if qc['empty_fixations']:
                continue
            verify_features(image, scalars)
            count += 1
            subjects.add(rec.participant)
    else:
        if dataset == 'adhd':
            from preprocessing.adapters.adhd import iter_observations
        else:
            from preprocessing.adapters.dyslexia import iter_observations
        for rec in (iter_observations(source, w, h, require_complete=mode == "reproduce")
                    if dataset == "dyslexia" else iter_observations(source, w, h)):
            image, scalars, _ = build_representation(rec['fixations'], rec['saccades'], rec['bounds'], mode=f'{dataset}_all_valid_horizontal_c3')
            verify_features(image, scalars)
            count += 1
            subjects.add(rec['subject_id'])
        if mode == 'reproduce' and dataset == 'dyslexia' and (len(subjects), count) != (70, 210):
            raise ValueError('ETDD70 requires 70 participants and 210 task recordings')
    if count == 0:
        raise ValueError('No usable recordings')
    return dict(dataset=dataset, participants=len(subjects), recordings=count,
                check='all inputs parsed and maps/scalars checked in memory; no output written')


def verify_features(image, scalars):
    """Require finite three-channel 224-by-224 maps and twelve finite scalar features."""
    if image.shape != (3, 224, 224) or not np.isfinite(image).all():
        raise ValueError('Invalid maps')
    if len(scalars) != 12 or not np.isfinite(list(scalars.values())).all():
        raise ValueError('Invalid scalar features')


def run(dataset, source, output, config, save_previews=False, mode="reproduce"):
    """Generate and validate dataset outputs in a temporary directory, then publish to a new output directory."""
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}; choose a new directory')
    if source == output or source in output.parents or output in source.parents:
        raise ValueError('Input and output must be disjoint')
    output.parent.mkdir(parents=True, exist_ok=True)
    # The public output appears only after generation and validation succeed.
    with staged_outputs(output) as (bundle,):
        target = bundle / 'result'
        from preprocessing.preprocess_reading import prepare
        prepare(dataset, source, target, save_previews=save_previews,
                screen_width=config['screen']['width'], screen_height=config['screen']['height'],
                representation_mode=config['representation_mode'], require_study_cohort=mode == 'reproduce')
        if dataset == 'asd':
            (bundle / 'result_sequences').rename(target / 'sequences')
        from preprocessing.data import validate_manifest
        validate_manifest(target / 'manifest.csv', dataset, require_study_cohort=mode == 'reproduce')
        qc = pd.read_csv(target / 'qc.csv')
        qc.to_csv(target / 'quality_summary.csv', index=False)
        if not (target / 'exclusions.csv').exists():
            pd.DataFrame(columns=['subject_id', 'observation_id', 'reason']).to_csv(target / 'exclusions.csv', index=False)
        # Preserve native dataset/schema identifiers for interoperability.
        for file in target.rglob('*.json'):
            s = file.read_text().replace(str(bundle / 'result_sequences'), str(output / 'sequences'))
            s = s.replace(str(target), str(output))
            file.write_text(s)
        (target / 'config_used.json').write_text(json.dumps(config, indent=2)+'\n')
        provenance = json.loads((target / 'provenance.json').read_text())
        provenance.update(public_dataset_name=dataset, preprocessing_config=config,
                          package_version='1.0.0', normalization='none; fit normalization on training data later')
        (target / 'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
        # Flatten the staged result before the shared helper publishes it.
        for item in target.iterdir():
            item.rename(bundle / item.name)
        target.rmdir()
    return output / 'manifest.csv'


def main():
    """Parse public command-line arguments and run validation or preprocessing."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--config', type=Path, help='Optional; otherwise use supplied dataset defaults')
    p.add_argument('--mode', choices=('reproduce', 'new-data'), default='reproduce', help='Allow partial compatible reading cohorts with new-data')
    p.add_argument('--check-only', action='store_true', help='Read all inputs and check features without writing output')
    p.add_argument('--save-previews', action='store_true', help='Save PNG map previews for visual inspection')
    a = p.parse_args()
    try:
        config = configuration(a.dataset, a.config)
        source = a.input.resolve()
        if not source.exists():
            raise FileNotFoundError(source)
        if a.check_only:
            print(json.dumps(check_input(a.dataset, source, config, a.mode), indent=2))
        else:
            if a.output is None:
                p.error('--output is required unless --check-only is used')
            print(run(a.dataset, source, a.output.resolve(), config, save_previews=a.save_previews, mode=a.mode))
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as e:
        p.exit(2, f'Error: {e}\n')


if __name__ == '__main__':
    main()
