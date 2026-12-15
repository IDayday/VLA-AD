"""Zero-shot CLIP scene recommendations in the phone's upright RGB coordinates."""
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn.functional import normalize
from transformers import CLIPModel

ASSETS = Path(__file__).resolve().parents[1] / "artifacts" / "scene"
# Keep distinct concepts separate. Each label uses its best-matching description.
PROMPTS = {
    "portrait": ("a portrait photograph of a person", "people posing for a group portrait",
                 "a candid photograph of a person's face"),
    "landscape": ("a scenic landscape photograph of nature", "a wide view of a cityscape in daylight",
                  "a landscape photograph of mountains, a forest, a lake or the sea",
                  "a scenic travel photograph of architecture and its surroundings"),
    "night": ("a photograph of an illuminated city skyline at night", "a street scene at night",
              "a night photograph of the starry sky, the moon or the aurora"),
    "macro": ("a macro photograph of an insect", "a close up photograph of a flower",
              "macro photography of tiny details with a blurred background"),
    "no_subject": ("a blank featureless surface", "an empty wall with no subject",
                   "a frame of random noise and television static"),
    "low_confidence": ("a photograph of a pet animal", "a food photograph of a meal",
                       "an indoor photograph of a room with furniture", "a printed page of text",
                       "a geometric test pattern, illustration or abstract digital artwork",
                       "a product photo of a household object"),
}


def quality_reason(rgb):
    # The bright tail lets well-exposed lamps or stars survive a dark median.
    small = cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    if np.percentile(gray, 99.5) < 27:
        return "low_light"
    # A flat wall or smooth gradient can have large global contrast but no detail.
    edges = cv2.Laplacian(gray, cv2.CV_16S)
    if np.percentile(np.abs(edges), 99) < 5:
        return "no_subject"
    return None


def scene_from_scores(scores):
    """Reject weak absolute matches and near ties in CLIP cosine similarity."""
    best, second = np.argsort(scores)[-2:][::-1]
    name = tuple(PROMPTS)[best]
    if scores[best] < 0.18 or scores[best] - scores[second] < 0.010:
        return {"reason": "low_confidence"}
    if name in ("no_subject", "low_confidence"):
        return {"reason": name}
    return {"scene": name}


def calibrated_scene(scores, landscape_logit):
    decision = scene_from_scores(scores)
    # Refine only semantic abstentions. Landscape must have independent visual
    # support and must already be plausible under the frozen text prompts.
    landscape = scores[tuple(PROMPTS).index("landscape")]
    if ("reason" in decision and landscape >= 0.18 and landscape >= max(scores) - 0.04
            and landscape_logit >= 0.85):
        return {"scene": "landscape"}
    return decision


class SceneModel:
    @torch.inference_mode()
    def __init__(self, asset_dir=ASSETS, device="cuda"):
        self.device = torch.device(device)
        self.calibration = None
        calibration = os.environ.get("FRAMEMATE_SCENE_CALIBRATION")
        if calibration and calibration != "baseline":
            with np.load(calibration, allow_pickle=False) as weights:
                self.calibration = weights["weight"], weights["bias"].item()
        model = CLIPModel.from_pretrained(
            asset_dir, local_files_only=True, attn_implementation="eager",
        ).to(self.device).eval()
        tokenizer = Tokenizer.from_file(str(Path(asset_dir) / "tokenizer.json"))
        tokenizer.enable_padding(pad_id=49407, pad_token="<|endoftext|>")
        prompts = [p for group in PROMPTS.values() for p in group]
        tokens = tokenizer.encode_batch(prompts)
        ids = torch.tensor([t.ids for t in tokens], device=self.device)
        mask = torch.tensor([t.attention_mask for t in tokens], device=self.device)
        embeddings = model.get_text_features(input_ids=ids, attention_mask=mask).pooler_output
        self.text = normalize(embeddings).T.contiguous()
        self.vision = model.vision_model
        self.projection = model.visual_projection
        self.mean = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
        self.std = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

    @torch.inference_mode()
    def image_embedding(self, rgb):
        # Fit the full field of view, keeping an off-centre subject in the embedding.
        height, width = rgb.shape[:2]
        ratio = 224 / max(height, width)
        size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
        image = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        canvas = np.zeros((224, 224, 3), dtype=np.float32)
        x, y = (224 - size[0]) // 2, (224 - size[1]) // 2
        canvas[y:y + size[1], x:x + size[0]] = (image / np.float32(255) - self.mean) / self.std
        pixels = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).to(self.device)
        pooled = self.vision(pixel_values=pixels).pooler_output
        return normalize(self.projection(pooled))

    def text_scores(self, embedding):
        cosine = (embedding @ self.text)[0].cpu().numpy()
        offsets = np.cumsum([0] + [len(group) for group in PROMPTS.values()])
        return np.maximum.reduceat(cosine, offsets[:-1])

    @torch.inference_mode()
    def __call__(self, rgb):
        reason = quality_reason(rgb)
        if reason:
            return {"reason": reason}
        embedding = self.image_embedding(rgb)
        scores = self.text_scores(embedding)
        if self.calibration is None:
            return scene_from_scores(scores)
        weight, bias = self.calibration
        return calibrated_scene(scores, embedding[0].cpu().numpy() @ weight + bias)
