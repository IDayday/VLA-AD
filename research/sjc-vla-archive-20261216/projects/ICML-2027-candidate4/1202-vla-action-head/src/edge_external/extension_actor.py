"""Expose the source-B heads to the original benchmark policy server."""
import os

from actor_extension import locked_actor
from extension_entry import ARMS, LOCK


def start():
    domain = os.environ['C4_EXTERNAL_EXTENSION_DOMAIN']
    if domain == 'alpasim':
        import alpa_policy_server as server
    elif domain == 'navsafe':
        import navsafe_policy_server as server
    else:
        raise ValueError(f'Unknown extension policy server {domain}')
    server.ARMS = ARMS
    server.G2 = lambda arm, **settings: locked_actor(LOCK, arm, **settings)
    server.main()


if __name__ == '__main__':
    start()
