"""Translate the route lookahead without asserting a turn at the current position."""
TEXT={0:'The route ahead leads to the left.',1:'Continue straight',2:'The route ahead leads to the right.'}

def route_text(obs):
    value=int(obs['command'])
    if value not in TEXT:
        raise ValueError('Expected a known NAVSIM route direction')
    obs['navigation'].instruction_text=TEXT[value]
    return obs
