"""Connect the established HUGSIM observation contract to the frozen ReCogDrive VLM."""
import importlib.util

from features_data import RECOG


SOURCE = RECOG / "1104-hugsim_core_workflow_evaluation/code/hg_observations.py"
spec = importlib.util.spec_from_file_location("recogdrive_hugsim_observations", SOURCE)
observations = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observations)
to_lidar = observations.to_lidar


class HUGSIMReCogDrive:
    """Own one causal history buffer per episode and reuse the loaded VLM."""

    def __init__(self, extractor, scenario_id, *, tokens=64):
        self.extractor = extractor
        self.tokens = tokens
        self.history = observations.ObservationHistory(scenario_id)

    def one(self, obs, info, step):
        allowed = {key: info[key] for key in ("ego_box", "timestamp", "ego_velo", "accelerate",
                                             "ego_steer", "command")}
        payload = self.history.payload({"rgb": {"CAM_FRONT": obs["rgb"]["CAM_FRONT"]}}, allowed, step)
        case = {**payload["case"], "images": [obs["rgb"]["CAM_FRONT"]]}
        return {"token": case["token"], **self.extractor.one(case, tokens=self.tokens)}
