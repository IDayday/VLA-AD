"""Render the 12 model-visible images and the submitted versus simulated path."""
from concurrent.futures import ProcessPoolExecutor
import sys

from PIL import Image, ImageDraw, ImageOps

from common import INTEGRATION, MAIN_SEED, WORK, atomic, case_for, original, read, write
sys.path.insert(0, str(INTEGRATION / "code"))

SCORER = None


def cameras(record, directory):
    inputs = record["input"]
    now = inputs["camera_timestamps_us"][-1]
    views = ("cam_left", "cam_front", "cam_right")
    paths = inputs["camera_paths"]
    if not all(v in paths for v in views):
        from qwen_drive.scene import CAMERA_VIEWS
        front, left, right = CAMERA_VIEWS
        views = (left, front, right)
    for i, time in enumerate(inputs["camera_timestamps_us"]):
        canvas = Image.new("RGB", (3 * 640, 388), "#121b24")
        draw = ImageDraw.Draw(canvas)
        for j, (view, label) in enumerate(zip(views, ("LEFT", "FRONT", "RIGHT"), strict=True)):
            with Image.open(paths[view][i]) as src:
                canvas.paste(ImageOps.contain(src.convert("RGB"), (640, 360)), (640 * j, 28))
            draw.text((640 * j + 8, 8), f"{label}  {(time - now)/1e6:+.3f} s", fill="white")
        with atomic(directory / f"camera-{i}.jpg") as path:
            canvas.save(path, format="JPEG", quality=90)


def plot(result, history, path):
    canvas = Image.new("RGB", (760, 580), "white")
    draw = ImageDraw.Draw(canvas)
    series = [(history, "#64748b"), (result["reference_poses"], "#2366bc"),
              (result["simulated_poses"], "#bc3837")]
    xs = [r[0] for poses, _ in series for r in poses]
    ys = [r[1] for poses, _ in series for r in poses]
    scale = min(450 / max(3, max(xs)-min(xs)), 610 / max(3, max(ys)-min(ys)))
    cx, cy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2

    def pixel(row):
        return 380 - scale*(row[1]-cy), 302 - scale*(row[0]-cx)

    draw.text((24, 17), "Ego frame (forward up, left to the left)   marks at 0.5 s", fill="#1c2833")
    for i, ((poses, color), label) in enumerate(zip(series, ("ego history", "submitted reference", "simulation"))):
        points = list(map(pixel, poses))
        draw.line(points, fill=color, width=3)
        step = max(1, round(0.5/result["interval_s"]))
        for x, y in points[::step]:
            draw.ellipse((x-3,y-3,x+3,y+3), fill=color)
        draw.text((24+i*240, 548), label, fill=color)
    for key, time in result["simulated_events"].items():
        if time is not None:
            idx = round(time/result["interval_s"])
            x, y = pixel(result["simulated_poses"][idx])
            draw.ellipse((x-7,y-7,x+7,y+7), outline="#212529", width=2)
            draw.text((x+8,y+8), f"{key} {time:.1f}", fill="#212529")
    with atomic(path) as temp:
        canvas.save(temp, format="PNG")


def make(token):
    global SCORER
    from nav_input import load_scene
    from scoring import Scoring

    directory = WORK / "evidence" / token
    if (directory / "scene.json").is_file():
        return token
    if SCORER is None:
        SCORER = Scoring()
    case = case_for(token)
    base = original(case)
    scene, index = load_scene(case["query"])
    if index != base["input"]:
        raise ValueError(f"Input reconstruction mismatch {token}")
    result = SCORER(case, base["submitted_trajectory"], diagnose=True)
    if result["metrics"] != case["scores"][str(MAIN_SEED)]:
        raise ValueError(f"Scoring mismatch {token}")
    cameras(base, directory)
    plot(result, scene.history.tolist(), directory / "trajectory.png")
    write(directory / "scene.json", {"token": token, "sample_id": base["sample_id"],
          "assistant_text": base["assistant_text"], "reasoning": base["reasoning"],
          "generated_token_ids": base["generated_token_ids"], "input": index,
          "ego_history": scene.history.tolist(), "ego_velocity": scene.history_velocity.tolist(),
          "ego_acceleration": scene.history_acceleration.tolist(),
          "native_trajectory": base["native_trajectory"], "submitted_trajectory": base["submitted_trajectory"],
          **result})
    return token


if __name__ == "__main__":
    tokens = sys.argv[1:] or read(WORK / "population.json")["tokens"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for token in pool.map(make, tokens):
            print(token, flush=True)
