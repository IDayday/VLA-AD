"""Run the frozen endpoint source replay with its isolated native scoring dependency."""

import argparse

import human_endpoint_control as endpoint
from human_navhard_columns import score_source_commands


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("B", "C"))
    endpoint.score_source_commands = score_source_commands
    endpoint.source(parser.parse_args().role)
