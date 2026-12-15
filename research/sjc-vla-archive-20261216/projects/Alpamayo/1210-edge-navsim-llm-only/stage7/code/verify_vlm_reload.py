"""Check that an epoch checkpoint can load its VLM with the expert disabled."""

import argparse
from pathlib import Path

import torch
from alpamayo2_edge.models.alpamayo2_edge import Alpamayo2Edge
from poollib.common import atomic, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    state = read(checkpoint / "trainer_state.json")
    model, loading = Alpamayo2Edge.from_pretrained(
        checkpoint, enable_expert=False, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": args.device}, output_loading_info=True,
    )
    unexpected = sorted(loading["unexpected_keys"])
    problems = {name: loading.get(name) for name in
                ("missing_keys", "mismatched_keys", "error_msgs") if loading.get(name)}
    if problems or any(not key.startswith("expert.") for key in unexpected):
        raise RuntimeError(f"Standalone VLM load incomplete: {problems}, unexpected={unexpected}")
    if model.config.enable_expert or hasattr(model, "expert"):
        raise RuntimeError("The standalone model unexpectedly instantiated the expert")
    ids = torch.tensor([[model.config.traj_ids["future_start"]]], device=args.device)
    with torch.inference_mode():
        logits = model.vlm(input_ids=ids, use_cache=False).logits
    if logits.ndim != 3 or not torch.isfinite(logits).all().item():
        raise RuntimeError("Standalone VLM returned invalid logits")
    atomic(args.receipt, dict(status="PASS", checkpoint=str(checkpoint),
        step=state["global_step"], expert_loaded=False, device=args.device,
        dtype=str(model.dtype), logits_shape=list(logits.shape),
        skipped_expert_tensors=len(unexpected), missing_vlm_tensors=0))


if __name__ == "__main__":
    main()
