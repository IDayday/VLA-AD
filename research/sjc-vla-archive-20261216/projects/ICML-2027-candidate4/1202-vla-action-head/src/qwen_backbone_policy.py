"""Single continuous action from released Qwen front-only observation slots."""
import numpy as np
import torch

from continuous import ContinuousActor


class DrivingPolicy:
    def __init__(self, checkpoint, device="cuda:0"):
        self.device = torch.device(device)
        artifact = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if artifact["architecture"] != "continuous_actor" or artifact["spec"]["ego_only"]:
            raise ValueError("Expected the frozen Qwen second-backbone continuous policy")
        self.feature_width = artifact["spec"]["input_width"]
        self.model = ContinuousActor(**artifact["spec"])
        self.model.load_state_dict(artifact["state_dict"], strict=True)
        self.model.to(device).eval()

    @torch.inference_mode()
    def from_features(self, z, mask, aux):
        z = torch.as_tensor(z, device=self.device)
        if z.dtype == torch.uint16:
            z = z.view(torch.bfloat16)
        z = z.to(torch.float32).reshape(1, 64, self.feature_width)
        mask = torch.as_tensor(mask, device=self.device, dtype=torch.bool).reshape(1, 64)
        aux = torch.as_tensor(aux, device=self.device, dtype=torch.float32).reshape(1, 24)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            output = self.model(z, mask, aux)[0].float().cpu().numpy()
        if output.shape != (8, 3) or not np.isfinite(output).all():
            raise ValueError("Expected one finite 4-second, 2 Hz continuous plan")
        return output
