"""Local numpy pickle namespace compatibility; shared packages are not changed."""
from pathlib import Path
import pickle,io

class CompatibleUnpickler(pickle.Unpickler):
    def find_class(self,module,name):return super().find_class(module.replace('numpy._core','numpy.core'),name)

def load_frames(path):return CompatibleUnpickler(io.BytesIO(Path(path).read_bytes())).load()
