"""Node-local rollout and scoring, with globally ordered optimizer updates."""

import argparse
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import ExitStack
import json
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
from uuid import UUID
from rollout_layout import configure_driver, driver_replicas, inference_window
from rollout_dispatch import GroupQueue, clip_homes, pending_fixed_slots


TEAM = Path("/mnt/data/alpasim/0.197.0-ppu22")
RELEASE = TEAM / "alpagym/releases/20261209-nurec-l3"
HERE = Path(__file__).resolve().parent


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario-file", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--cluster-dir", type=Path)
    p.add_argument("--nodes", type=int, default=int(os.getenv("WORLD_SIZE", 1)))
    p.add_argument("--node-rank", type=int, default=int(os.getenv("RANK", 0)))
    p.add_argument("--master-addr", default=os.getenv("MASTER_ADDR", ""))
    p.add_argument("--master-port", type=int, default=int(os.getenv("MASTER_PORT", 23621)))
    p.add_argument("--members", help="Comma-separated Pod names ordered by rank for independent DLC jobs")
    p.add_argument("--local-smoke", action="store_true", help="Use one node for a bounded local validation")
    p.add_argument("--model", choices=["edge", "1.5"], default="edge")
    p.add_argument("--scope", choices=["expert", "vlm"], default="expert")
    p.add_argument("--renderer-backend", choices=["nurec", "l3"], default="nurec")
    p.add_argument("--l3-manifest", type=Path)
    p.add_argument("--topology", choices=["shared", "split"], help="Apply the model's tested role defaults")
    p.add_argument("--driver-cards", help="Device count or explicit IDs (e.g. 0,1, or 0,)")
    p.add_argument("--trainer-cards", help="Device count or explicit IDs")
    p.add_argument("--renderer-cards", help="Device count or explicit IDs, 0 for shared cards")
    p.add_argument("--renderer-groups-per-process", type=int, choices=(1, 2), default=1,
                   help="Keep two distinct fixed NuRec scenes in one renderer when their slots use the same dedicated card")
    p.add_argument("--renderer-workers", type=int, choices=(1, 2), default=1,
                   help="Serve two independently leased scenes with concurrent renderer requests")
    p.add_argument("--groups-per-card", type=int, choices=[1, 2, 3, 4])
    p.add_argument("--rollout-batch-size", type=int, choices=range(9), default=0,
                   help="Maximum decisions per shared Edge expert driver call (0 keeps independent drivers)")
    p.add_argument("--rollout-driver-replicas", type=int, choices=range(1, 5), default=1,
                   help="Resident batched Driver processes per driving card, each serving complete rollout pairs")
    p.add_argument("--rollout-batch-wait-ms", type=float, default=0., help="Wait briefly for other ready sessions before a batched Driver forward")
    p.add_argument("--batched-replay-overlap", action="store_true", help="Write completed batched decisions while the Driver keeps running")
    p.add_argument("--rollout-oldest-first", action="store_true", help="Resume the earliest pending group after the in-flight limit frees capacity")
    p.add_argument("--shared-rollout-queue", action="store_true", help="Dispatch paired rollouts from a shared per-node queue")
    p.add_argument("--rollout-clip-affinity", action="store_true", help="Limit each NuRec rollout slot to the clips its renderer can retain")
    p.add_argument("--rollout-prefer-home", action="store_true",
                   help="On measured passes, only move work after the slot's own warm queue empties")
    p.add_argument("--rollout-prefetch", action="store_true", help="Prepare the next paired simulation while the current pair is running")
    p.add_argument("--reuse-sampling-while-scoring", action="store_true",
                   help="Release the sampled pair's slot while CPU scoring reads its closed rollouts")
    p.add_argument("--passes", type=int, default=1)
    p.add_argument("--phase-timeout-seconds", type=int, default=2400,
                   help="Maximum seconds per warmup or training phase, 0 disables this limit")
    p.add_argument("--warmup-groups", type=int, default=0, help="First complete groups excluded from measurement")
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--mini-batch", type=int)
    p.add_argument("--expert-forward-batch", type=int, help="Parallel expert replay decisions per forward")
    p.add_argument("--discard-consumed-replay", action="store_true", help="Bound local scratch by removing replay after all its decisions were committed")
    p.add_argument("--replay-cleanup-workers", type=int, choices=(1, 2, 4, 8), default=1,
                   help="Parallel node-local removal of completed rollout archives")
    p.add_argument("--memfd-replay-mib-per-driver", type=int, default=0,
                   help="Node-local, bounded memory for each native Driver's replay archives, then spill to files")
    p.add_argument("--mmap-replay", action="store_true", help="Map node-local replay archives when loading tensors")
    p.add_argument("--pack-expert-replay", action="store_true", help="Pack expert replay KV tensors into one destination per layer and column")
    p.add_argument("--pin-expert-replay", action="store_true", help="Overlap directly packed host replay copies with subsequent preparation")
    p.add_argument("--overlap-driver-replay-copy", action="store_true", help="Copy stable expert KV replay on a side stream while the Driver proceeds")
    p.add_argument("--driver-resize-device", choices=["cpu", "ppu"], default="cpu", help="Run Edge image resizing and pixel preparation on the selected device")
    p.add_argument("--driver-resize-cache-entries", type=int, default=0, help="Reuse exact resized camera frames in each native Edge driver")
    p.add_argument("--driver-input-cache-entries", type=int, default=0, help="Reuse exact first-decision camera preprocessing within each native driver")
    p.add_argument("--batch-driver-vision", action="store_true", help="Batch independent, equal-size images in the frozen vision encoder")
    p.add_argument("--driver-decode-graph", action="store_true", help="Use the upstream graph decoder for frozen Edge text continuations")
    p.add_argument("--driver-decode-compile", action="store_true", help="Compile the model step used by the upstream decode graph")
    p.add_argument("--driver-decode-cached-prefix", action="store_true",
                   help="Use the upstream decoder with byte-identical frozen Edge prefixes")
    p.add_argument("--driver-vision-cache-frames", type=int, default=0, help="Reuse frozen vision features for exactly matching camera frames")
    p.add_argument("--driver-cpu-threads", type=int, default=1, help="Intra-op CPU threads per driving process")
    p.add_argument("--pin-role-numa", action="store_true", help="Keep the PPU services on their device-local allowed CPUs")
    p.add_argument("--profile-driver", action="store_true", help="Record model and expert time for native driver decisions")
    p.add_argument("--profile-trainer", action="store_true", help="Record per-rank timings for each optimizer step")
    p.add_argument("--profile-rollout-rpc", action="store_true", help="Record AlpaSim's node-local RPC counters per rollout")
    p.add_argument("--force-gt-frame-cache", action="store_true",
                   help="Reuse NuRec frames from the recorded-motion interval on the local node")
    p.add_argument("--reuse-nonlinear-controller", action="store_true",
                   help="Reuse the nonlinear MPC compilation across independent vehicle sessions")
    p.add_argument("--publish-every", type=int)
    p.add_argument("--max-lag", type=int)
    p.add_argument("--max-inflight", type=int, help="Unconsumed groups per node")
    p.add_argument("--max-attempts", type=int, default=4)
    p.add_argument("--port", type=int, default=24600)
    p.add_argument("--score-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261208)
    p.add_argument("--lr", type=float, default=3e-6)
    p.add_argument("--save-final", action="store_true", help="Write final model and optimizer beneath output")
    p.add_argument("--no-frame-cache", dest="frame_cache", action="store_false")
    a = p.parse_args()
    a.overlap_replay_write = os.environ.get("ALPAGYM_OVERLAP_REPLAY_WRITE") == "1"
    try:
        a.prefix_cache_entries = int(os.environ.get("ALPAGYM_PREFIX_CACHE_ENTRIES", "0"))
    except ValueError:
        p.error("ALPAGYM_PREFIX_CACHE_ENTRIES must be an integer")
    if a.prefix_cache_entries < 0 or (a.prefix_cache_entries and not a.overlap_replay_write):
        p.error("Frozen prefix reuse requires the native replay pipeline and a nonnegative cache size")
    if a.overlap_replay_write and (a.model != "edge" or a.scope != "expert" or a.rollout_batch_size):
        p.error("The native replay pipeline uses independent Edge expert drivers")
    a.topology = a.topology or ("split" if a.renderer_cards not in (None, "0") else "shared")
    profile_path = HERE / "profiles.json"
    configurations = json.loads(profile_path.read_text()) if profile_path.is_file() else {}
    profile = configurations.get(f"{a.model}/{a.scope}", {}).get(a.topology, {})
    defaults = dict(driver_cards="12", trainer_cards="4", renderer_cards="0", groups_per_card=3,
                    mini_batch=4, expert_forward_batch=1, publish_every=2, max_lag=24, max_inflight=48)
    if a.topology == "split":
        defaults.update(driver_cards="6", renderer_cards="6")
    for option, value in defaults.items():
        if getattr(a, option) is None:
            setattr(a, option, type(value)(profile.get(option, value)))
    if a.nodes not in (3, 4) and not (a.nodes == 1 and a.local_smoke):
        p.error("Use three or four nodes, or one node with --local-smoke")
    if a.groups_per_card not in (1, 2, 3, 4):
        p.error("Invalid groups-per-card in the profile")
    if a.nodes > 1 and a.groups_per_card == 1 and a.scope == "expert" and a.renderer_backend == "nurec":
        p.error("Use 2, 3 or 4 concurrent paired groups per driver card")
    if not 0 <= a.node_rank < a.nodes:
        p.error("Invalid node rank")
    if a.members:
        names = a.members.split(",")
        if len(set(names)) != a.nodes or len(names) != a.nodes or names[a.node_rank] != socket.gethostname():
            p.error("Explicit members must match the actual Pod names in rank order")
    if a.model == "1.5" and a.scope != "vlm":
        p.error("The continuous expert route is available for Edge")
    if a.driver_cpu_threads < 1:
        p.error("Driving needs at least one CPU thread per process")
    if min(a.driver_input_cache_entries, a.driver_resize_cache_entries, a.driver_vision_cache_frames) < 0:
        p.error("Driver input cache size must be nonnegative")
    native_input_options = (a.profile_driver or a.driver_input_cache_entries or a.driver_resize_cache_entries
                            or a.driver_resize_device == "ppu" or a.overlap_driver_replay_copy
                            or a.batch_driver_vision or a.driver_vision_cache_frames or a.driver_decode_graph)
    if native_input_options and not a.overlap_replay_write:
        p.error("Driver input profiling and caching use the native replay pipeline")
    if a.driver_decode_compile and not a.driver_decode_graph:
        p.error("The compiled decoder requires --driver-decode-graph")
    if a.driver_decode_cached_prefix and not (a.driver_decode_graph and a.prefix_cache_entries):
        p.error("Decoding cached prefixes requires the graph decoder and ALPAGYM_PREFIX_CACHE_ENTRIES")
    if (a.pack_expert_replay or a.pin_expert_replay) and a.scope != "expert":
        p.error("Direct replay packing requires the action expert training route")
    if a.rollout_batch_size and (a.model != "edge" or a.scope != "expert"):
        p.error("Shared batched driving supports the Edge expert route")
    if a.rollout_driver_replicas > 1 and (not a.rollout_batch_size or a.rollout_driver_replicas > a.groups_per_card):
        p.error("Multiple rollout Driver replicas require batched driving and a complete pair per replica")
    if not math.isfinite(a.rollout_batch_wait_ms) or a.rollout_batch_wait_ms < 0:
        p.error("Driver batch wait must be finite and nonnegative")
    if (a.batched_replay_overlap or a.rollout_batch_wait_ms) and not a.rollout_batch_size:
        p.error("Replay overlap and batch wait require batched driving")
    if a.rollout_oldest_first and a.shared_rollout_queue:
        p.error("Oldest-first dispatch requires the fixed scene placement")
    if a.rollout_prefetch and not a.shared_rollout_queue:
        p.error("Rollout prefetch uses the shared paired rollout queue")
    if a.rollout_clip_affinity and (not a.shared_rollout_queue or a.renderer_backend != "nurec"):
        p.error("Clip affinity uses the shared rollout queue with NuRec")
    if a.rollout_prefer_home and not a.rollout_clip_affinity:
        p.error("Prefer-home dispatch requires the warmed clip affinity queue")
    if a.renderer_groups_per_process > 1 and (a.topology != "split" or a.renderer_backend != "nurec"
                                               or a.shared_rollout_queue):
        p.error("Two-scene renderer sharing uses dedicated NuRec cards and fixed scene assignments")
    if a.renderer_workers > 1 and a.renderer_groups_per_process == 1:
        p.error("Two rendering workers require two-scene sharing")
    if (a.renderer_backend == "l3") != bool(a.l3_manifest):
        p.error("Set --l3-manifest for L3")
    if a.force_gt_frame_cache and a.renderer_backend != "nurec":
        p.error("Recorded-motion frame caching is enabled for NuRec")
    if min(a.passes, a.mini_batch, a.publish_every, a.max_inflight, a.max_attempts, a.score_workers, a.expert_forward_batch) < 1:
        p.error("Passes, mini-batch, publication interval and budgets must be positive")
    if a.phase_timeout_seconds < 0:
        p.error("Phase timeout must be positive or zero")
    if a.replay_cleanup_workers > 1 and not a.discard_consumed_replay:
        p.error("Parallel replay cleanup requires --discard-consumed-replay")
    if a.memfd_replay_mib_per_driver < 0:
        p.error("The memory archive budget must be nonnegative")
    if a.memfd_replay_mib_per_driver and not (a.discard_consumed_replay and a.overlap_replay_write):
        p.error("Memory replay archives require a native Driver and node-local cleanup")
    if a.max_lag < a.publish_every - 1 or not 24 <= a.steps <= 199 or a.warmup_groups < 0:
        p.error("Lag must cover the publication interval, with valid simulation steps and warm-up")
    if not math.isfinite(a.lr) or a.lr <= 0:
        p.error("Learning rate must be positive")
    a.node_layout = "all"
    if (a.renderer_cards == "0") != (a.topology == "shared"):
        p.error("The shared topology uses zero dedicated renderer cards")
    return a


def roles(a, available):
    """Counts consume the remaining visible devices in role order."""
    choices = [a.driver_cards, a.trainer_cards, a.renderer_cards]
    used = set()
    resolved = []
    for spec in choices:
        explicit = [int(x) for x in spec.strip(",").split(",")] if "," in spec else None
        resolved.append(explicit)
        if explicit is not None:
            if len(set(explicit)) != len(explicit) or not set(explicit) <= set(available) - used:
                raise ValueError(f"Overlapping or unallocated devices in {spec}")
            used.update(explicit)
    remaining = deque(x for x in available if x not in used)
    for i, spec in enumerate(choices):
        if resolved[i] is None:
            count = int(spec)
            if not 0 <= count <= len(remaining):
                raise ValueError("Role counts exceed the actual allocation")
            resolved[i] = [remaining.popleft() for _ in range(count)]
    drivers, trainers, renderers = resolved
    if not drivers or not trainers or len(renderers) > 2 * len(drivers) * a.groups_per_card:
        raise ValueError("Assign devices to both driving and training and enough groups to use the renderers")
    if remaining and not a.local_smoke:
        raise ValueError("Assign all allocated devices to a role")
    return resolved


def device_cpus(devices):
    allowed = os.sched_getaffinity(0)
    topology = subprocess.check_output(['ppu-smi', 'topo', '-m'], text=True, timeout=10)
    result = {}
    for line in topology.splitlines():
        fields = line.split()
        if len(fields) < 5 or not fields[0].startswith('PPU') or not fields[0][3:].isdigit():
            continue
        index = int(fields[0][3:])
        if index not in devices or not fields[-1].isdigit() or not fields[-2].isdigit():
            continue
        host = set()
        for item in fields[-3].split(','):
            first, sep, last = item.partition('-')
            host.update(range(int(first), 1 + int(last if sep else first)))
        result[index] = sorted(host & allowed)
    if set(result) != set(devices) or not all(result.values()):
        raise ValueError('PPU topology does not expose allowed local CPU lists for all assigned devices')
    return result


def group_layout(case_count, passes, nodes, rank, slots):
    """Return each repeated scene to the node and lane that warmed it."""
    selected = []
    assignments = [[] for _ in range(slots)]
    for group in range(case_count * passes):
        # A tiny smoke test can distribute repeats to otherwise empty ranks.
        placement = group % case_count if case_count >= nodes else group
        if placement % nodes == rank:
            selected.append(group)
            assignments[(placement // nodes) % slots].append(group)
    return selected, assignments


def renderer_owners(fixed_cases, renderers, share):
    owners = list(range(len(fixed_cases)))
    clips_by_slot = [{clip for clip, _ in cases} for cases in fixed_cases]
    if share:
        waiting = {}
        for slot, clips in enumerate(clips_by_slot):
            if len(clips) != 1:
                continue
            device = renderers[slot % len(renderers)]
            previous = waiting.get(device)
            if previous is not None and clips.isdisjoint(clips_by_slot[previous]):
                owners[slot] = previous
                clips_by_slot[previous].update(clips)
                del waiting[device]
            else:
                waiting[device] = slot
    return owners, clips_by_slot


class TrainingRun:
    def __init__(self, a, cluster, helpers):
        self.a = a
        self.cluster = cluster
        self.helpers = helpers
        self.root = a.output.resolve()
        self.evidence = a.evidence.resolve()
        self.trainer = self.root / "trainer"
        self.root.mkdir()
        self.evidence.mkdir(parents=True, exist_ok=True)
        self.trainer.mkdir()
        self.children = {}
        self.logs = ExitStack()
        self.replay_cleanup = (self.logs.enter_context(ThreadPoolExecutor(max_workers=a.replay_cleanup_workers))
                               if a.discard_consumed_replay else None)
        self.replay_deletions = set()
        self.replay_cleanup_backpressure_s = 0.
        self.phase_drain = {}
        self.slots = []
        self.lanes = {}
        self.completed = []
        self.updates = []
        self.version = 0
        self.policy = {"version": 0}
        self.consumed = {}
        self.throttle_seconds = 0.
        self.throttle_since = None
        self.throttle_events = 0
        self.warmed = {}

    def write(self, path, data):
        self.helpers["write_json"](path, data)

    def spawn(self, name, command, env):
        log = self.logs.enter_context((self.evidence / f"{name}.log").open("x"))
        self.children[name] = subprocess.Popen(
            command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )

    def check(self):
        self.cluster.check()
        for name, child in self.children.items():
            if child.poll() is not None:
                raise RuntimeError(f"Resident {name} exited with {child.returncode}")
        for lane in self.lanes.values():
            error = lane / "replay/refresh-error.json"
            if error.is_file():
                raise RuntimeError(error.read_text())

    def close(self):
        for lane in self.lanes.values():
            if lane.is_dir():
                (lane / "stop").touch()
        (self.trainer / "stop").touch()
        deadline = time.monotonic() + 25
        for child in self.children.values():
            try:
                child.wait(timeout=max(.05, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
        deadline = time.monotonic() + 12
        for child in self.children.values():
            try:
                child.wait(timeout=max(.05, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        self.logs.close()

    def launch(self, cases, assignments, drivers, trainers, renderers):
        a, h = self.a, self.helpers
        owner = h["coordinator"]()
        self.owner = owner
        affinity = device_cpus(drivers + trainers + renderers) if a.pin_role_numa else {}
        self.cpu_affinity = affinity
        taskset = shutil.which('taskset') if affinity else None
        if affinity and not taskset:
            raise ValueError('Role CPU placement requires taskset')
        native, cpu = h["environments"]()
        for env in (native, cpu):
            for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
                env.pop(key, None)
        if a.profile_driver:
            cpu["ALPAGYM_PROFILE_DRIVER"] = "1"
        if a.driver_input_cache_entries:
            cpu["ALPAGYM_DRIVER_INPUT_CACHE_ENTRIES"] = str(a.driver_input_cache_entries)
        if a.driver_resize_cache_entries:
            cpu["ALPAGYM_DRIVER_RESIZE_CACHE_ENTRIES"] = str(a.driver_resize_cache_entries)
        if a.driver_resize_device == "ppu":
            cpu["ALPAGYM_DRIVER_RESIZE_DEVICE"] = "ppu"
        if a.batch_driver_vision:
            cpu["ALPAGYM_BATCH_DRIVER_VISION"] = "1"
        if a.driver_decode_graph:
            cpu["ALPAGYM_DRIVER_DECODE_GRAPH"] = "1"
        if a.driver_decode_cached_prefix:
            cpu["ALPAGYM_DRIVER_DECODE_CACHED_PREFIX"] = "1"
        if a.driver_decode_compile:
            cpu.update(ALPAGYM_DRIVER_DECODE_COMPILE="1", TORCHINDUCTOR_COMPILE_THREADS="1",
                       TORCHINDUCTOR_CACHE_DIR=str(self.root.parent / "cache/driver-inductor"),
                       TRITON_CACHE_DIR=str(self.root.parent / "cache/driver-triton"))
        if a.driver_vision_cache_frames:
            cpu["ALPAGYM_DRIVER_VISION_CACHE_FRAMES"] = str(a.driver_vision_cache_frames)
        if a.overlap_driver_replay_copy:
            cpu["ALPAGYM_OVERLAP_DRIVER_REPLAY_COPY"] = "1"
        if a.memfd_replay_mib_per_driver:
            cpu["ALPAGYM_MEMFD_REPLAY_MIB"] = str(a.memfd_replay_mib_per_driver)
        native["PYTHONPATH"] = str(TEAM / "public/tools" / ("alpamayo2-edge" if a.model == "edge" else "alpamayo1-5") / "src")
        py = TEAM / "public/envs/alpamayo-drivers-ppu22/bin/python"
        self.write(self.trainer / "settings.json", {
            "owner": owner, "model": a.model, "scope": a.scope, "lr": a.lr,
            "publish_every": a.publish_every, "max_lag": a.max_lag, "release": str(RELEASE),
            "expert_forward_batch": a.expert_forward_batch, "profile_trainer": a.profile_trainer,
            "mmap_replay": a.mmap_replay, "pack_expert_replay": a.pack_expert_replay,
            "pin_expert_replay": a.pin_expert_replay,
            "trainer_cpu_affinity": [affinity[card] for card in trainers] if affinity else None,
        })
        place = ["--standalone"] if a.nodes == 1 else [
            "--nnodes", str(a.nodes), "--node-rank", str(a.node_rank),
            "--master-addr", a.master_addr, "--master-port", str(a.master_port),
        ]
        self.spawn("trainer", [
            py, "-B", "-m", "torch.distributed.run", *place,
            "--nproc-per-node", str(len(trainers)), HERE / "async_trainer.py", self.trainer,
        ], dict(native, CUDA_VISIBLE_DEVICES=",".join(map(str, trainers))))

        present = sorted({cases[g % len(cases)][0] for groups in assignments for g in groups})
        if a.renderer_backend == "l3":
            assets, _ = h["load_l3_manifest"](a.l3_manifest, present)
            plan = dict(
                renderer_backend="l3", l3_runtime=str(RELEASE / "l3-runtime"),
                model=a.model, smoke_steps=a.steps, navigation="geometry",
                cases=[dict(clip_id=c) for c in present],
                scenes={c: h["stage_rig_aliases"](assets[c], self.root / "l3-artifacts") for c in present},
            )
        else:
            plan_file = self.root / "plan.json"
            # The team scenario index expects its staging seed. Per-rollout seeds
            # are still taken from the experiment when dispatching each group.
            h["stage"](plan_file, a.model, [dict(clip_id=c, seed=20261121) for c in present], 1, "recorded", a.steps)
            plan = json.loads(plan_file.read_text())
            if a.model == "edge":
                plan["policy_variant"] = "edge-single"
        width = a.groups_per_card * 2
        if not 1024 <= a.port < a.port + 12 * width * len(drivers) < 65536:
            raise ValueError("Invalid lane port range")
        active_slots = [(slot, groups) for slot, groups in zip(h["device_slots"]([width] * len(drivers), 2), assignments)
                        if groups]
        local_cases = sorted({cases[g % len(cases)] for groups in assignments for g in groups}, key=str)
        fixed_cases = [{cases[g % len(cases)] for g in groups} for _, groups in active_slots]
        if a.rollout_prefer_home:
            self.fixed_homes = {case: index for index, local in enumerate(fixed_cases) for case in local}
        owners, renderer_clips = renderer_owners(fixed_cases, renderers, a.renderer_groups_per_process > 1)
        self.renderer_processes = len(set(owners))
        # Each NuRec cell config retains two clip backends.
        self.allowed_cases = clip_homes(fixed_cases, cache_size=2) if a.rollout_clip_affinity else None
        leaders = driver_replicas(((drivers[card], indices) for (_, card, indices), _ in active_slots),
                                  a.rollout_driver_replicas)
        # A shared renderer belongs to one paired slot. Each pair keeps independent CPU sim and driver state.
        for pair, ((_, card, indices), groups) in enumerate(active_slots):
            control = self.root / f"policy-pair-{pair}.json"
            self.write(control, self.policy)
            if self.allowed_cases is not None:
                possible = sorted(self.allowed_cases[pair], key=str)
            else:
                possible = local_cases if a.shared_rollout_queue else sorted(fixed_cases[pair], key=str)
            clips = {clip for clip, _ in possible}
            if a.renderer_groups_per_process > 1 and owners[pair] == pair:
                clips.update(renderer_clips[pair])
            lane_plan = dict(plan, cases=[row for row in plan["cases"] if row["clip_id"] in clips])
            renderer_card = renderers[pair % len(renderers)] if renderers else drivers[card]
            render_owner = active_slots[owners[pair]][0][2][0]
            for i in indices:
                lane = self.root / f"lane-{i:02}"
                self.lanes[i] = lane
                cfg = dict(
                    index=i, owner=owner, lane=str(lane), plan=lane_plan,
                    scenario_starts=possible, cache_rgb=a.frame_cache, renderer_owner=i == render_owner,
                    renderer_port=a.port + render_owner * 12 + 6, port=a.port + i * 12,
                    driver_device=drivers[card],
                    renderer_device=renderer_card,
                    renderer_workers=a.renderer_workers if len(renderer_clips[owners[pair]]) == 2 else 1,
                    cache=str(self.root / "native-cache"), scope=a.scope, control=str(control),
                    prefetch=a.rollout_prefetch, batched_replay_overlap=a.batched_replay_overlap,
                    driver_cpu_threads=a.driver_cpu_threads,
                    profile_rollout_rpc=a.profile_rollout_rpc,
                    force_gt_frame_cache=a.force_gt_frame_cache,
                    reuse_nonlinear_controller=a.reuse_nonlinear_controller,
                )
                if affinity:
                    cfg['role_cpu_affinity'] = {role: ','.join(map(str, affinity[device]))
                                                for role, device in (('driver', drivers[card]), ('renderer', renderer_card))}
                    cfg['taskset'] = taskset
                shared_lane = (a.rollout_batch_size or a.rollout_prefetch or a.overlap_replay_write
                               or a.driver_cpu_threads != 1 or affinity or a.renderer_workers > 1
                               or a.profile_rollout_rpc or a.reuse_nonlinear_controller or a.force_gt_frame_cache)
                launcher = HERE / "rollout_lane.py" if shared_lane else RELEASE / "lane.py"
                if a.rollout_batch_size:
                    configure_driver(cfg, self.root, leaders[i], a.port, a.rollout_batch_size, a.rollout_batch_wait_ms)
                conf = self.root / f"lane-{i}.json"
                self.write(conf, cfg)
                self.spawn(f"lane-{i}", [sys.executable, "-B", launcher, conf],
                           dict(cpu, CUDA_VISIBLE_DEVICES=str(drivers[card])))
            self.slots.append(dict(index=pair, indices=indices, control=control, groups=groups,
                                   seq=0, job=None, prefetched=None))
        startup = time.monotonic()
        while not (self.trainer / "ready.json").is_file() or not all((lane / "ready.json").exists() for lane in self.lanes.values()):
            self.check()
            if time.monotonic() - startup > 1000:
                raise TimeoutError("Resident services failed to become ready")
            time.sleep(.2)

    def retire_replay(self, group):
        if self.replay_cleanup is None:
            return
        for episode in group["pair"]:
            archive = Path(episode["replay"])
            expected = self.lanes[episode["lane"]] / "replay" / str(UUID(episode["session"]))
            if archive != expected or archive.resolve() != expected:
                raise ValueError("Refusing to remove replay outside its completed session")
            self.replay_deletions.add(self.replay_cleanup.submit(shutil.rmtree, archive))
        while len(self.replay_deletions) >= 2 * self.a.max_inflight:
            started = time.monotonic()
            done, _ = wait(self.replay_deletions, return_when=FIRST_COMPLETED)
            self.replay_cleanup_backpressure_s += time.monotonic() - started
            self.note_deletions(done)

    def note_deletions(self, done):
        for future in done:
            future.result()
        self.replay_deletions.difference_update(done)

    def collect_job(self, job, scorers, ready):
        if job.get("scored"):
            return
        slot = job["slot"]
        for i in slot["indices"]:
            if i in job["scores"]:
                continue
            done = self.lanes[i] / f"done-{job['seq']}.json"
            if done.is_file():
                row = json.loads(done.read_text())
                row["scoring_enqueued_epoch_s"] = time.time()
                if "rpc_profile" in row:
                    job.setdefault("rollout_rpc_profiles", {})[i] = row["rpc_profile"]
                job["scores"][i] = scorers.submit(self.helpers["evaluate"], row)
        if ((self.a.rollout_prefetch or self.a.reuse_sampling_while_scoring) and len(job["scores"]) == 2
                and slot["job"] is job):
            slot["seq"] += 1
            slot["job"] = None
        if len(job["scores"]) != 2 or not all(f.done() for f in job["scores"].values()):
            return
        pair = sorted((f.result() for f in job["scores"].values()), key=lambda x: x["seed"])
        if "rollout_rpc_profiles" in job:
            for episode in pair:
                episode["rpc_profile"] = job["rollout_rpc_profiles"][episode["lane"]]
        first = self.a.seed + job["group"] * 2
        if ([p["seed"] for p in pair] != [first, first + 1]
            or any((p["clip"], p["policy_start_us"]) != job["scene"] for p in pair)
            or len({(p["render_start_us"], p["group"]) for p in pair}) != 1
            or {p["group"] for p in pair} != {job["group"]} or pair[0]["session"] == pair[1]["session"]):
            raise ValueError("Scored pair differs from dispatched group")
        advantages = self.helpers["advantage"].compute_advantage([row["reward"] for row in pair])
        rows = []
        sig = None
        for i, episode in enumerate(pair):
            replay = Path(episode["replay"])
            paths = sorted(replay.glob("*.pt"))
            if not paths or len(paths) != episode["valid_decisions"]:
                raise ValueError("Scored pair missing policy decisions")
            loaded = json.loads((replay.parent / f"loaded-{job['version']}.json").read_text())
            expected = job.get("signature") or sig or loaded["signature"]
            if loaded["signature"] != expected:
                raise ValueError("Sampler did not use its pinned policy")
            sig = expected
            rows.extend({
                "path": str(path), "advantage": advantages[i], "group": job["group"],
                "attempt": job["attempt"], "version": job["version"], "signature": sig,
            } for path in paths)
        self.warmed.setdefault(job["scene"], set()).add(slot["index"])
        job["scored"] = True
        ready.append(dict(job, scores=None, pair=pair, rows=deque(rows), consumed=0))
        if slot["job"] is job:
            slot["seq"] += 1
            slot["job"] = None

    def take_group(self, slot, phase, pool, avoid=None):
        if pool is not None:
            return pool.take(slot["index"], avoid=avoid)
        if slot["groups"] and slot["groups"][0][0] in phase:
            return slot["groups"].popleft()
        return None

    def write_pair(self, slot, group, scene, command, seq):
        for member, i in enumerate(slot["indices"]):
            self.write(self.lanes[i] / f"{command}-{seq}.json", dict(
                clip=scene[0], policy_start_us=scene[1], group=group,
                seed=self.a.seed + group * 2 + member,
            ))

    def dispatch(self, slot, phase, cases, active, pool):
        if slot["job"] is not None:
            if self.a.rollout_prefetch and slot["prefetched"] is None:
                slot["prefetched"] = self.take_group(slot, phase, pool, avoid=slot["job"]["scene"])
                if slot["prefetched"] is not None:
                    group = slot["prefetched"][0]
                    self.write_pair(slot, group, cases[group % len(cases)], "prefetch", slot["seq"] + 1)
            return
        entry = slot["prefetched"] or self.take_group(slot, phase, pool)
        if entry is None:
            return
        slot["prefetched"] = None
        group, attempt = entry
        scene = cases[group % len(cases)]
        self.write(slot["control"], self.policy)
        job = dict(group=group, scene=scene, attempt=attempt, scores={}, slot=slot, seq=slot["seq"],
                   version=self.policy["version"], signature=self.policy.get("signature"))
        slot["job"] = job
        active[group] = job
        self.write_pair(slot, group, scene, "cmd", slot["seq"])

    def phase(self, groups, cases, scorers, cards):
        a = self.a
        remaining = set(groups)
        pool = None
        if a.shared_rollout_queue:
            hot = bool(a.warmup_groups and groups and groups[0] >= a.warmup_groups)
            def case_for(entry):
                return cases[entry[0] % len(cases)]

            homes = self.fixed_homes if a.rollout_prefer_home else None
            pool = GroupQueue(((g, 1) for g in groups), case_for, self.warmed, hot, self.allowed_cases, homes)
            if hot and any(case_for(entry) not in self.warmed for entry in pool.entries):
                raise ValueError("Shared rollout queue requires a warmed position for each measured scene")
        active = {}
        ready = deque()
        dispatched = 0
        selected = {}
        seq = len(self.updates)
        start = time.monotonic()
        while True:
            self.check()
            self.note_deletions({future for future in self.replay_deletions if future.done()})
            receipt = self.trainer / f"done-{seq}.json"
            if dispatched == cards and receipt.is_file():
                result = json.loads(receipt.read_text())
                if result.get("empty"):
                    if remaining:
                        raise RuntimeError("Global training ended with unfinished local groups")
                    self.updates.append(result)
                    count = len(self.replay_deletions)
                    empty_received = time.time()
                    start_cleanup = time.monotonic()
                    self.note_deletions(wait(self.replay_deletions).done)
                    self.phase_drain = dict(empty_step_epoch_s=empty_received,
                                            pending_replays=count,
                                            waiting_for_cleanup_s=time.monotonic() - start_cleanup)
                    return
                self.version = result["version"]
                if result.get("policy"):
                    self.policy = result["policy"]
                self.updates.append(result)
                result["local_decisions"] = sum(count for _, count in selected.values())
                committed_at = time.time()
                for group, count in selected.values():
                    group["consumed"] += count
                    if not group["rows"]:
                        number = group["group"]
                        self.completed.append({
                            **{k: group[k] for k in ("group", "attempt", "version", "pair", "consumed")},
                            "committed_epoch_s": committed_at, "optimizer_version": self.version,
                        })
                        remaining.remove(number)
                        del active[number]
                        self.retire_replay(group)
                dispatched = 0
                selected.clear()
                seq += 1
            for job in active.values():
                self.collect_job(job, scorers, ready)
            if dispatched < cards:
                for _ in range(len(ready)):
                    group = ready.popleft()
                    if self.version - group["version"] <= a.max_lag:
                        ready.append(group)
                        continue
                    if group["attempt"] >= a.max_attempts:
                        raise RuntimeError(f"Group {group['group']} repeatedly exceeded max-lag")
                    del active[group["group"]]
                    self.retire_replay(group)
                    retry = group["group"], group["attempt"] + 1
                    if pool is None:
                        group["slot"]["groups"].appendleft(retry)
                    else:
                        pool.retry(retry)
                    key = group["group"]
                    self.consumed[key] = self.consumed.get(key, 0) + group["consumed"]
                limit = a.mini_batch
                pending = (any(not job.get("scored") for job in active.values())
                           or bool(pool and pool.entries)
                           or any(slot["prefetched"] or (pool is None and any(g in remaining for g, _ in slot["groups"]))
                                  for slot in self.slots))
                budget_full = len(active) >= a.max_inflight and all(job.get("scored") for job in active.values())
                available = sum(len(group["rows"]) for group in ready)
                while dispatched < cards and (available >= limit or not pending or budget_full):
                    items = []
                    while ready and len(items) < limit:
                        group = ready.popleft()
                        count = min(len(group["rows"]), limit - len(items))
                        items.extend(group["rows"].popleft() for _ in range(count))
                        prior = selected.get(group["group"])
                        selected[group["group"]] = (group, count + (prior[1] if prior else 0))
                        if group["rows"]:
                            ready.appendleft(group)
                    self.write(self.trainer / f"train-{seq}-{dispatched}.json",
                               {"rows": items, "before": self.version})
                    available -= len(items)
                    dispatched += 1
            throttled = len(active) >= a.max_inflight and any(
                s["job"] is None and (s["prefetched"] or (pool is not None and pool.entries)
                                      or (pool is None and s["groups"] and s["groups"][0][0] in remaining))
                for s in self.slots
            )
            if throttled and self.throttle_since is None:
                self.throttle_since = time.monotonic()
                self.throttle_events += 1
            if not throttled and self.throttle_since is not None:
                self.throttle_seconds += time.monotonic() - self.throttle_since
                self.throttle_since = None
            if len(active) < a.max_inflight:
                eligible = pending_fixed_slots(self.slots, remaining) if a.rollout_oldest_first else self.slots
                for slot in eligible:
                    if len(active) >= a.max_inflight:
                        break
                    if slot["job"] is None:
                        self.dispatch(slot, remaining, cases, active, pool)
            if a.rollout_prefetch and (len(active) < a.max_inflight or all(s["job"] for s in self.slots)):
                for slot in self.slots:
                    if slot["job"] is not None:
                        self.dispatch(slot, remaining, cases, active, pool)
            if a.phase_timeout_seconds and time.monotonic() - start > a.phase_timeout_seconds:
                raise TimeoutError("Phase exceeded the bounded trial time")
            time.sleep(.05)


def main():
    a = options()
    sys.path[:0] = [str(RELEASE), str(TEAM / "1121-first-baselines/code"), str(TEAM / "config/nurec-ppu")]
    from campaign import stage, write_json
    from cluster import Cluster
    from groups import device_slots, scenarios
    from native_services import environments
    from orchestrate import allocated_devices
    from owner import coordinator, scoring_worker_started
    from l3 import load_manifest as load_l3_manifest, stage_rig_aliases
    from scoring import evaluate
    from telemetry import Utilization
    sys.path.insert(0, str(TEAM / "alpagym/upstream"))
    from cosmos_rl.dispatcher.algo.grpo import GRPO

    work = Path(os.environ["ALPASIM_WORK_DIR"]).resolve()
    if work.is_relative_to(TEAM) or not a.output.resolve().is_relative_to(work):
        raise ValueError("Output must be under a caller-owned ALPASIM_WORK_DIR")
    drivers, trainers, renderers = roles(a, allocated_devices())
    cases = scenarios(None, a.scenario_file)
    total = len(cases) * a.passes
    if total <= a.warmup_groups or total < a.nodes:
        raise ValueError("Insufficient unique scenarios or warm-up leaves no measured groups")
    helpers = dict(locals(), advantage=GRPO(reward_fn=None))
    cluster = Cluster(a)
    run = TrainingRun(a, cluster, helpers)
    monitor = Utilization(drivers + trainers + renderers)
    monitor.thread.start()
    selected, assignments = group_layout(len(cases), a.passes, a.nodes, a.node_rank,
                                         len(drivers) * a.groups_per_card)
    try:
        cluster.agree(dict(
            cases=cases, model=a.model, scope=a.scope, passes=a.passes, warmup=a.warmup_groups,
            phase_timeout_seconds=a.phase_timeout_seconds,
            case_affinity=len(cases) >= a.nodes,
            seed=a.seed, steps=a.steps, backend=a.renderer_backend, mini_batch=a.mini_batch,
            publish_every=a.publish_every, max_lag=a.max_lag, max_inflight=a.max_inflight,
            lr=a.lr, role_counts=[len(drivers), len(trainers), len(renderers)],
            expert_forward_batch=a.expert_forward_batch,
            rollout_batch_size=a.rollout_batch_size,
            rollout_driver_replicas=a.rollout_driver_replicas,
            shared_rollout_queue=a.shared_rollout_queue, rollout_prefetch=a.rollout_prefetch,
            overlap_replay_write=a.overlap_replay_write, prefix_cache_entries=a.prefix_cache_entries,
            rollout_clip_affinity=a.rollout_clip_affinity, batched_replay_overlap=a.batched_replay_overlap,
            rollout_prefer_home=a.rollout_prefer_home,
            rollout_batch_wait_ms=a.rollout_batch_wait_ms,
            rollout_oldest_first=a.rollout_oldest_first, mmap_replay=a.mmap_replay,
            pack_expert_replay=a.pack_expert_replay, pin_expert_replay=a.pin_expert_replay,
            discard_consumed_replay=a.discard_consumed_replay, driver_input_cache_entries=a.driver_input_cache_entries,
            driver_cpu_threads=a.driver_cpu_threads, driver_resize_cache_entries=a.driver_resize_cache_entries,
            driver_resize_device=a.driver_resize_device, overlap_driver_replay_copy=a.overlap_driver_replay_copy,
            driver_vision_cache_frames=a.driver_vision_cache_frames, batch_driver_vision=a.batch_driver_vision,
            pin_role_numa=a.pin_role_numa, driver_decode_graph=a.driver_decode_graph,
            reuse_sampling_while_scoring=a.reuse_sampling_while_scoring, driver_decode_compile=a.driver_decode_compile,
            driver_decode_cached_prefix=a.driver_decode_cached_prefix,
            reuse_nonlinear_controller=a.reuse_nonlinear_controller,
            force_gt_frame_cache=a.force_gt_frame_cache,
            renderer_groups_per_process=a.renderer_groups_per_process,
            groups_per_card=a.groups_per_card, members=a.members,
        ), run.check)
        run.launch(cases, assignments, drivers, trainers, renderers)
        cluster.exchange("services-ready", {}, run.check)
        for slot in run.slots:
            slot["groups"] = deque((group, 1) for group in slot["groups"])
        with ProcessPoolExecutor(
            max_workers=a.score_workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=scoring_worker_started, initargs=(run.owner,),
        ) as scorers:
            warm = [g for g in selected if g < a.warmup_groups]
            if a.warmup_groups:
                run.phase(warm, cases, scorers, len(trainers))
                cluster.exchange("warmup-complete", {}, run.check)
            first = time.time()
            monitor.begin()
            previous_cleanup_wait = run.replay_cleanup_backpressure_s
            run.phase([g for g in selected if g >= a.warmup_groups], cases, scorers, len(trainers))
            elapsed = time.time() - first
            utilization = monitor.finish()
            if a.save_final:
                run.write(run.trainer / "save.json", {"sequence": len(run.updates)})
                while not (run.trainer / "saved.json").is_file():
                    run.check()
                    time.sleep(.1)
            measured = [r["group"] for r in run.completed if r["group"] >= a.warmup_groups]
            peers = cluster.exchange("finished", dict(
                groups=measured, version=run.version, start=first, duration=elapsed, resources=utilization,
                signature=next((r["signature"] for r in reversed(run.updates) if "signature" in r), None),
            ), run.check)
        if sorted(g for r in peers for g in r["groups"]) != list(range(a.warmup_groups, total)):
            raise ValueError("Final group coverage differs from the scenario manifest")
        if len({(r["version"], r["signature"]) for r in peers}) != 1:
            raise ValueError("Final trainer replicas disagree")
        global_duration = max(r["start"] + r["duration"] for r in peers) - min(r["start"] for r in peers)
        samples = [r["resources"] for r in peers]
        observed = sum(x["observed_device_seconds"] for x in samples)
        report = dict(
            complete=True, optimizations=run.version, model=a.model, scope=a.scope,
            group_size=2, drivers=drivers, trainers=trainers, renderers=renderers,
            mini_batch=a.mini_batch, expert_forward_batch=a.expert_forward_batch,
            rollout_batch_size=a.rollout_batch_size,
            rollout_driver_replicas=a.rollout_driver_replicas,
            shared_rollout_queue=a.shared_rollout_queue, rollout_prefetch=a.rollout_prefetch,
            rollout_inference=(inference_window(run.root, first, first + elapsed)
                               if a.rollout_batch_size or a.rollout_prefetch else None),
            groups_per_card=a.groups_per_card, warmup_groups=a.warmup_groups,
            batched_replay_overlap=a.batched_replay_overlap, rollout_batch_wait_ms=a.rollout_batch_wait_ms,
            rollout_oldest_first=a.rollout_oldest_first, mmap_replay=a.mmap_replay,
            pack_expert_replay=a.pack_expert_replay, pin_expert_replay=a.pin_expert_replay,
            discard_consumed_replay=a.discard_consumed_replay, driver_input_cache_entries=a.driver_input_cache_entries,
            driver_cpu_threads=a.driver_cpu_threads, driver_resize_cache_entries=a.driver_resize_cache_entries,
            driver_resize_device=a.driver_resize_device, overlap_driver_replay_copy=a.overlap_driver_replay_copy,
            publish_every=a.publish_every, max_lag=a.max_lag,
            max_inflight=a.max_inflight, topology=a.topology, renderer_backend=a.renderer_backend,
            groups=run.completed, updates=run.updates, node=a.node_rank,
            resources=peers, retries_after_partial=run.consumed,
            throttle_events=run.throttle_events, throttle_seconds=run.throttle_seconds,
            driver_vision_cache_frames=a.driver_vision_cache_frames, batch_driver_vision=a.batch_driver_vision,
            ppu_local_cpus=run.cpu_affinity, driver_decode_graph=a.driver_decode_graph,
            reuse_sampling_while_scoring=a.reuse_sampling_while_scoring, driver_decode_compile=a.driver_decode_compile,
            driver_decode_cached_prefix=a.driver_decode_cached_prefix,
            reuse_nonlinear_controller=a.reuse_nonlinear_controller,
            force_gt_frame_cache=a.force_gt_frame_cache,
            renderer_groups_per_process=a.renderer_groups_per_process, renderer_processes=run.renderer_processes,
            rollout_prefer_home=a.rollout_prefer_home,
            renderer_workers=a.renderer_workers,
            replay_cleanup_workers=a.replay_cleanup_workers, phase_drain=run.phase_drain,
            memfd_replay_mib_per_driver=a.memfd_replay_mib_per_driver,
            replay_cleanup_backpressure_s=run.replay_cleanup_backpressure_s - previous_cleanup_wait,
            hot_window=dict(start=first, duration=elapsed),
            hot_performance=dict(
                combinations_per_hour=3600 * (total - a.warmup_groups) / global_duration,
                mean_util_pct=sum(x["busy_percent_seconds"] for x in samples) / observed if observed else None,
                mean_memory_gib=sum(x["used_gib_seconds"] for x in samples) / observed if observed else None,
                peak_memory_gib=max((x["peak_memory_gib"] for x in samples if x["peak_memory_gib"] is not None), default=None),
            ),
        )
        run.write(run.evidence / "result.json", report)
        print(json.dumps(report["hot_performance"]), flush=True)
    except BaseException as exc:
        cluster.fail(exc)
        raise
    finally:
        run.close()
        cluster.close()
        monitor.close()


if __name__ == "__main__":
    def terminate(signum, _):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    main()
