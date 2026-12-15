"""Set assembly parallelism independently of CPU decoding and content checks."""
import argparse
import os
import sys

import shard_qa_resume


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--assembly-workers', type=int, required=True)
    options, remaining = parser.parse_known_args()
    if not 1 <= options.assembly_workers <= len(os.sched_getaffinity(0)):
        raise ValueError('Assembly worker count exceeds the assigned CPU affinity')
    run = shard_qa_resume.run

    def run_stage(*args):
        if args[0] == 'build_training':
            stage = list(args)
            stage[stage.index('--workers') + 1] = options.assembly_workers
            print('ASSEMBLY_WORKERS', options.assembly_workers,
                  'ALLOCATED_CORES', len(os.sched_getaffinity(0)), flush=True)
            return run(*stage)
        return run(*args)

    shard_qa_resume.run = run_stage
    sys.argv[1:] = remaining
    shard_qa_resume.main()


if __name__ == '__main__':
    main()
