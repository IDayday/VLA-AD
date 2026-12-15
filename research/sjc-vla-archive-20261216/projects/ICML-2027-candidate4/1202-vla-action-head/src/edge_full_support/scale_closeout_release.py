"""Apply the signed NavHard recovery on the authorized release CPU node."""

import argparse

import scale_closeout as closeout


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('retry','report'))
    args = parser.parse_args()
    actual_node = closeout.check_node
    closeout.check_node = lambda _prior_node: actual_node('dlch36bkb1sl1c3u-master-0')
    closeout.AFTER_24 = 'c4-edge-1204-scale-aux-navhard-native-retry-24-release'
    (closeout.recover if args.phase == 'retry' else closeout.report)()
