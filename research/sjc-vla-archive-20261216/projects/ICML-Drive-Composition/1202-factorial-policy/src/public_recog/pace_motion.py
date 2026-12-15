"""Apply the main tracked-motion estimator to the two within-range public pace swaps."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import second_motion
from analyze import summarize


def pace_summary(measurements, sessions):
    # The original physical estimator also emits changes versus BB for other interventions.
    return summarize(measurements.assign(aab_minus_aa=measurements.aab - measurements.aa,
                                         bba_minus_bb=measurements.bba - measurements.bb), sessions)


if __name__ == '__main__':
    source = ROOT / 'results/public_recog/dlc-raw-native-pace-v2'
    receipt = json.loads((source / 'pace-acceptance.json').read_bytes())
    if receipt['status'] != 'accepted' or receipt['scenes'] != 12146:
        raise ValueError('The full within-native-range pace replay must pass before motion analysis')
    second_motion.summarize = pace_summary
    second_motion.main(source, ROOT / 'results/motion-quality/public-recog-raw-native-pace')
