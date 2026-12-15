"""Version 2: preserve unreadable task alerts as well as scoped public state."""
from pathlib import Path

if __name__ == '__main__':
    source = Path(__file__).with_name('shared_public_observer_v1.py')
    code = source.read_text()
    old = "alerts=[a for a in state['alerts'] if a['subject'] in tasks or a['subject'] in cfg['owned_nodes']]"
    new = """alerts=[a for a in state['alerts'] if a['subject'] not in ignored and (
            a['subject'] in tasks or a['subject'] in cfg['owned_nodes'] or
            (a['code']=='TASK_STATE_UNREADABLE' and a['subject'].lower().startswith('b16')))]"""
    assert code.count(old) == 1
    code = code.replace(old, new)
    code = code.replace("OUT=ROOT/'resources/shared_public_observer_v1'", "OUT=ROOT/'resources/shared_public_observer_v2'")
    exec(compile(code, str(source), 'exec'), {'__name__':'__main__', '__file__':str(source)})
