"""Use the same paired Qwen runtime as the prospective projection panel."""
from multiprocessing.connection import Connection
from pathlib import Path
import importlib.util
import sys
import traceback

spec=importlib.util.spec_from_file_location("projection_actor",Path(__file__).resolve().parents[1]/"projection/actor.py")
actor=importlib.util.module_from_spec(spec)
spec.loader.exec_module(actor)

if __name__=="__main__":
    with Connection(int(sys.argv[1])) as pipe:
        try:
            actor.serve(pipe)
        except EOFError:
            pass
        except Exception:
            pipe.send(dict(status="FAILED",error=traceback.format_exc()))
            raise
