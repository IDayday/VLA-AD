from pathlib import Path
import subprocess, hashlib

root = Path(__file__).resolve().parents[3]
target = Path(__file__).resolve().parent / "src/navsim"
base = "870d7167b17889dbdc89d1517f428cd8d8ee083d"
if target.exists():
    raise SystemExit("Refusing to overwrite existing code/src/navsim")
sources = subprocess.check_output(
    ["git", "ls-tree", "-r", base, "navsim"], cwd=root, text=True
)
file = "navsim/agents/recogdrive/recogdrive_dit.py"
identity = next(
    row.split()[2] for row in sources.splitlines() if row.endswith("\t" + file)
)
data = (root / file).read_bytes()
if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != identity:
    raise SystemExit("Unexpected base DiT")
# Copy only versioned files. Do not copy local caches or experiment outputs.
for row in sources.splitlines():
    _, name = row.split("\t", 1)
    if name.endswith((".py", ".yaml", ".yml", ".json")):
        dst = target.parent / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((root / name).read_bytes())
p = target / "agents/recogdrive/recogdrive_dit.py"
s = p.read_text()
s = (
    s[: s.index("        self.cot_cross_attn =")]
    + s[s.index("        self.last_cot_delta_norm:") :]
)
s = (
    s[: s.index("            cot_attn_output =")]
    + '            raise RuntimeError("Stage 2 IL does not contain CoT modules")\n'
    + s[
        s.index("            hidden_states = hidden_states + cot_delta")
        + len("            hidden_states = hidden_states + cot_delta") :
    ]
)
s = s.replace(
    "float(all(torch.count_nonzero(block.cot_out_proj.weight.detach()).item() == 0 for block in self.transformer_blocks))",
    "1.0",
)
p.write_text(s)
