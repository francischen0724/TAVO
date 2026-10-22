import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np


def preprocess(raw, preprocessed, results, dataset_id):
    for path in (raw, preprocessed, results):
        Path(path).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, nnUNet_raw=str(Path(raw).resolve()), nnUNet_preprocessed=str(Path(preprocessed).resolve()),
               nnUNet_results=str(Path(results).resolve()))



    entry = ('from nnunetv2.experiment_planning.plan_and_preprocess_entrypoints '
             'import plan_and_preprocess_entry; plan_and_preprocess_entry()')
    subprocess.run([sys.executable, '-c', entry, '-d', str(dataset_id), '-c', '2d',
                    '--verify_dataset_integrity'], env=env, check=True)
    return {'status': 'preprocessing_completed', 'dataset_id': dataset_id}


def export_brats(preprocessed, output):
    from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
    source, output = Path(preprocessed), Path(output)
    if output.exists():
        raise FileExistsError(output)
    dataset = infer_dataset_class(str(source))(str(source))
    (output / 'imagesTr').mkdir(parents=True)
    (output / 'labelsTr').mkdir()
    count = 0
    for key in sorted(dataset.identifiers):
        image, seg, _, _ = dataset.load_case(key)
        if image.shape[0] != 4 or image.ndim != 4:
            raise ValueError(f'{key}: expected 4,Z,H,W preprocessed BraTS data')
        for z in range(image.shape[1]):
            name = f'{key}_slice{z:04d}.npy'
            np.save(output / 'imagesTr' / name, np.asarray(image[:, z]).transpose(1, 2, 0))
            label = np.asarray(seg[0, z]).copy()


            label[label == -1] = 0
            if label.min() < 0 or label.max() > 4:
                raise ValueError(f'{key}: unsupported BraTS label values')
            np.save(output / 'labelsTr' / name, label)
            count += 1
    return {'cases': len(dataset.identifiers), 'slices': count, 'output': str(output)}
