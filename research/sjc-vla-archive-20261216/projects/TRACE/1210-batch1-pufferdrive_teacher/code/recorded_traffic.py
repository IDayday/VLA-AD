"""Sample NuRec participant tracks for the PufferDrive shadow simulator."""

import numpy as np


class RecordedTraffic:
    def __init__(self, artifact, step_us, horizon, min_duration_us):
        self.step_us = step_us
        self.horizon = horizon
        clip = artifact.rig.trajectory.time_range_us
        self.stop_us = clip.stop - 1
        self.tracks = artifact.traffic_objects.clip_trajectories(
            clip.start, clip.stop, exclude_empty=True,
        ).filter_short_trajectories(min_duration_us)
        self.start_us = None
        self.states = None
        self.present = None

    def _sample(self, timestamp_us):
        self.start_us = timestamp_us
        timestamps = np.arange(timestamp_us, self.stop_us + (self.horizon + 1) * self.step_us,
                               self.step_us, dtype=np.int64)
        self.states = np.zeros((len(timestamps), len(self.tracks), 8), dtype=np.float32)
        self.present = np.zeros(self.states.shape[:2], dtype=bool)
        for index, track in enumerate(self.tracks.values()):
            trajectory = track.trajectory
            times, unique = np.unique(trajectory.timestamps_us, return_index=True)
            xyz = trajectory.positions[unique]
            x, y, z, w = trajectory.quaternions[unique].T
            yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
            seconds = (times.astype(np.int64) - int(times[0])) / 1e6
            velocity = np.zeros((len(times), 2), dtype=np.float32)
            if len(times) > 1 and not track.is_static:
                velocity = np.gradient(xyz[:, :2], seconds, axis=0)
            active = (timestamps >= int(times[0])) & (timestamps <= int(times[-1]))
            sample_times = (timestamps[active] - int(times[0])) / 1e6
            values = np.column_stack((xyz, yaw, velocity))
            self.states[active, index, :6] = np.column_stack([
                np.interp(sample_times, seconds, field) for field in values.T
            ])
            # Continue only actors still present at the end of the recording.
            extrapolated = timestamps > self.stop_us
            if int(times[-1]) >= self.stop_us - self.step_us and np.any(extrapolated):
                delta = (timestamps[extrapolated] - int(times[-1])) / 1e6
                self.states[extrapolated, index, :6] = values[-1]
                self.states[extrapolated, index, :2] += delta[:, None] * velocity[-1]
                active |= extrapolated
            self.states[:, index, 6:] = max(0.25, track.aabb.x), max(0.25, track.aabb.y)
            self.present[:, index] = active

    def window(self, timestamp_us, ego_xy, slots, far_away):
        if self.states is None:
            self._sample(timestamp_us)
        start, remainder = divmod(timestamp_us - self.start_us, self.step_us)
        if remainder or start < 0 or start + self.horizon > len(self.states):
            raise ValueError(f'Unexpected traffic replay timestamp {timestamp_us}')
        states = self.states[start:start + self.horizon]
        present = self.present[start:start + self.horizon]
        distances = np.where(present, np.sum((states[..., :2] - ego_xy) ** 2, axis=-1), np.inf)
        closest = np.min(distances, axis=0)
        selected = np.argsort(closest, kind='stable')[:slots]
        selected = selected[np.isfinite(closest[selected])]
        replay = np.zeros((self.horizon, slots, 8), dtype=np.float32)
        replay[..., :3] = far_away
        replay[..., 6:] = 1.0
        valid = present[:, selected]
        replay[:, :len(selected)] = np.where(valid[..., None], states[:, selected], replay[:, :len(selected)])
        return replay, int(np.count_nonzero(valid))
