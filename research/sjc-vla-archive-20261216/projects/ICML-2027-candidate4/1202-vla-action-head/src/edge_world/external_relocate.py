"""Route the immutable G2 student action inputs through the release DLC."""

from external_export import JOBS, launch


if __name__ == '__main__':
    JOBS['sft-g2'] = JOBS['release']
    launch('sft-g2')
