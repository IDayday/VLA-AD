import json
import sys
import uuid
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests/e2e"))
import closed_loop_framing as client


class Reply:
    def __init__(self, status, body):
        self.status = status
        self.body = body

    def read(self):
        return json.dumps(self.body).encode()

    def getheader(self, key, default=None):
        return "application/json" if key == "Content-Type" else default


class HoldConnection:
    def __init__(self, fail_at):
        self.frame_ids = []
        self.reply = None
        self.fail_at = fail_at

    def request(self, method, path, frame=None, headers=None):
        if method == "GET":
            self.reply = Reply(200, {"status": "ready"})
            return
        assert path == "/v1/framing/analyze"
        assert frame.startswith(b"\xff\xd8") and headers["Content-Type"] == "image/jpeg"
        frame_id = headers["X-Frame-Id"]
        self.frame_ids.append(frame_id)
        if len(self.frame_ids) == self.fail_at:
            self.reply = Reply(429, {"code": "rate_limited"})
        else:
            self.reply = Reply(200, {
                "status": "ok", "frame_id": frame_id, "direction": "hold", "scene": "landscape",
                "box": {"left": 0, "top": 0, "right": 1, "bottom": 1},
            })

    def getresponse(self):
        return self.reply

    def close(self):
        pass


@pytest.mark.parametrize("fail_at", [None, 3])
def test_per_frame_requests_and_atomic_shard_output(monkeypatch, tmp_path, fail_at):
    rows = [dict(id=i, author=f"author{i}", source="test source", sha256="test digest") for i in (0, 1)]
    output = tmp_path / "trace.jsonl"
    partial = tmp_path / "trace.jsonl.partial"
    wire = HoldConnection(fail_at)
    monkeypatch.setattr(client.http.client, "HTTPConnection", lambda *a, **kw: wire)
    monkeypatch.setattr(client, "selected_photos", lambda split: rows)
    monkeypatch.setattr(client, "fetch_photo", lambda row, cache: Image.new("RGB", (240, 320)))
    monkeypatch.setattr(client, "CACHE", tmp_path)
    monkeypatch.setattr(client.time, "sleep", lambda t: None)
    monkeypatch.setattr(sys, "argv", ["closed_loop_framing.py", "--arm", "follow", "--output", str(output),
                                      "--shard-index", "1", "--shard-count", "2"])
    if fail_at:
        with pytest.raises(RuntimeError, match="Failed request") as exc:
            client.main()
        assert "HTTP 429" in str(exc.value.__cause__)
        assert not output.exists()
        assert len(partial.read_text().splitlines()) == 1
        return
    client.main()
    completed = [json.loads(line) for line in output.read_text().splitlines()]
    assert not partial.exists()
    assert [r["start"] for r in completed] == list(client.STARTS)
    assert len(set(wire.frame_ids)) == len(wire.frame_ids) == 10
    assert all(uuid.UUID(frame_id).version == 4 for frame_id in wire.frame_ids)
    for row in completed:
        assert (row["photo"], row["aspect"], row["stop_reason"]) == (1, "3:4", "two_holds")
        first, second = row["events"]
        assert first["jpeg_sha256"] == second["jpeg_sha256"]
        assert first["response"]["frame_id"] != second["response"]["frame_id"]
        assert second["http_status"] == 200
