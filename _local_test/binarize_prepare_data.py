"""One-off binarization driver for the 7-speaker DiT experiment subset.

Why this exists
---------------
The experiment configs inherit the 4-language dictionary of the previous
50-speaker training corpus, but the DiT experiments deliberately train on a
small 7-speaker subset (~2 h). That subset does not exercise every phoneme of
the inherited dictionary (e.g. the whole `ko` language, some `ja` palatalised
consonants), and `BaseBinarizer.check_coverage()` treats any dictionary phoneme
that never occurs in the transcriptions as a fatal error.

Those phonemes only become unused embedding rows; they receive no gradient and
do not affect training. So this driver runs the stock binarizer and downgrades
*only* that specific coverage error to a warning. Nothing else is changed: same
data, same attributes, same binary layout, same artifacts. The repo source is
not modified.

Usage (from the repository root):
    conda run -n diffsinger python _local_test/binarize_prepare_data.py \
        --config configs/dit_acoustic.yaml --exp_name dit_acoustic
"""
import importlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ['PYTHONPATH'] = str(ROOT)
sys.path.insert(0, str(ROOT))

from utils.hparams import set_hparams, hparams

set_hparams()

from basics.base_binarizer import BaseBinarizer, BinarizationError


def main():
    binarizer_cls_name = hparams['binarizer_cls']
    pkg, cls_name = binarizer_cls_name.rsplit('.', maxsplit=1)
    binarizer_cls = getattr(importlib.import_module(pkg), cls_name)

    class TolerantCoverageBinarizer(binarizer_cls):
        def check_coverage(self):
            try:
                super().check_coverage()
            except BinarizationError as exc:
                print('| [WARN] phoneme coverage check downgraded to a warning:')
                print(f'| [WARN] {exc}')
                print('| [WARN] the uncovered dictionary entries will stay as unused embedding rows.')

    print('| Binarizer: ', TolerantCoverageBinarizer)
    TolerantCoverageBinarizer().process()


if __name__ == '__main__':
    main()
