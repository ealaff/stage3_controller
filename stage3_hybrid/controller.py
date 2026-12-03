"""Stage 3 sensor-learned racing controller; consolidated without algorithm changes."""

from dataclasses import dataclass
import math
import numpy as np
from scipy.ndimage import median_filter
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import uuid
import zipfile
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import signal
from threading import Event
import time
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32MultiArray, Int32, String


# CONFIG
@dataclass(frozen=True)
class Config:
    period: float = 0.04
    sensor_timeout: float = 0.35
    wheelbase: float = 0.3302
    front: float = 0.47
    rear: float = 0.14
    width: float = 0.31
    margin: float = 0.08
    lidar_x: float = 0.275
    max_steer: float = 0.40
    steer_rate: float = 2.6
    acceleration: float = 4.0
    reactive_acceleration: float = 3.5
    braking: float = 5.5
    lateral_accel: float = 4.5
    clearance_speed_base: float = 2.0
    clearance_speed_gain: float = 30.0
    reactive_speed: float = 6.0
    race_speed: float = 12.0
    reaction: float = 0.18
    lookahead_min: float = 0.80
    lookahead_max: float = 4.3
    preview_max: float = 18.0
    sample_step: float = 0.12
    disparity_threshold: float = 0.30
    cloud_resolution: float = 0.08
    cloud_limit: int = 60000
    path_spacing: float = 0.16
    sample_spacing: float = 0.08
    storage_limit: int = 12000000


CONFIG = Config()


# CONTROL
def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


@dataclass
class Scan:
    ranges: np.ndarray
    angles: np.ndarray
    valid: np.ndarray
    points: np.ndarray
    maximum: float

    @classmethod
    def decode(cls, message, cfg=CONFIG):
        values = np.asarray(message.ranges, dtype=float)
        if (len(values) < 20 or not math.isfinite(message.angle_increment)
                or abs(message.angle_increment) < 1e-7
                or not math.isfinite(message.angle_min)
                or not math.isfinite(message.range_max) or message.range_max <= 0):
            return None
        angles = message.angle_min + np.arange(len(values)) * message.angle_increment
        valid = ((np.isfinite(values) & (values >= message.range_min))
                 | np.isposinf(values))
        ranges = np.where(valid, np.minimum(values, message.range_max), 0.0)
        filtered = median_filter(ranges, size=3, mode='nearest')
        ranges = np.where(valid, filtered, 0.0)
        if message.angle_increment < 0:
            angles, ranges, valid = angles[::-1], ranges[::-1], valid[::-1]
        forward = np.abs(angles) < math.radians(65)
        if not np.any(forward) or np.mean(valid[forward]) < 0.90:
            return None
        hits = valid & (ranges < message.range_max - 0.05)
        points = np.column_stack((cfg.lidar_x + ranges[hits] * np.cos(angles[hits]),
                                  ranges[hits] * np.sin(angles[hits])))
        return cls(ranges, angles, valid, points, message.range_max)

    def world_points(self, pose, maximum=12.0):
        points = self.points[np.linalg.norm(self.points, axis=1) < maximum]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return points @ np.array([[c, s], [-s, c]]) + pose[:2]


def curvature(points):
    """Signed three-point curvature, with stable treatment of duplicates."""
    points = np.asarray(points, dtype=float)
    a, b = points[1:-1] - points[:-2], points[2:] - points[1:-1]
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    denom *= np.linalg.norm(points[2:] - points[:-2], axis=1)
    k = 2.0 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / np.maximum(denom, 1e-8)
    return np.r_[k[0], k, k[-1]] if len(k) else np.zeros(len(points))


def path_poses(points):
    delta = np.gradient(points, axis=0)
    return np.column_stack((points, np.arctan2(delta[:, 1], delta[:, 0])))


def to_local(points, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return (np.asarray(points) - pose[:2]) @ np.array([[c, -s], [s, c]])


def preview_distance(speed, cfg=CONFIG):
    return min(cfg.preview_max, max(2.5, speed * cfg.reaction
               + speed * speed / (2 * cfg.braking) + 1.5))


def arc(steer, previous, speed, distance, cfg=CONFIG, direction=1):
    """Predict the steering actuator ramp, not an instantaneous wheel jump."""
    stations = np.linspace(0.0, distance, max(3, math.ceil(distance / cfg.sample_step) + 1))
    poses = np.zeros((len(stations), 3))
    for i, ds in enumerate(np.diff(stations), 1):
        elapsed = (stations[i] - ds / 2) / max(abs(speed), 0.7)
        delta = np.clip(steer, previous - cfg.steer_rate * elapsed,
                        previous + cfg.steer_rate * elapsed)
        ds *= direction
        turn = math.tan(delta) * ds / cfg.wheelbase
        mid = poses[i - 1, 2] + turn / 2
        poses[i] = poses[i - 1] + (ds * math.cos(mid), ds * math.sin(mid), turn)
    return stations, poses


def free_distance(scan, stations, poses, cfg=CONFIG, visibility=True, escaping=False):
    """First collision/occlusion along a swept rectangular vehicle body."""
    if scan is None or not len(poses):
        return 0.0
    c, s = np.cos(poses[:, 2]), np.sin(poses[:, 2])
    yaw_step = np.r_[0.0, np.abs(wrap(np.diff(poses[:, 2])))]
    pad = np.minimum(0.03 + 0.05 * stations, cfg.margin) + cfg.front * yaw_step / 2
    blocked = np.zeros(len(poses), dtype=bool)
    if len(scan.points):
        dx = scan.points[None, :, 0] - poses[:, None, 0]
        dy = scan.points[None, :, 1] - poses[:, None, 1]
        longitudinal = c[:, None] * dx + s[:, None] * dy
        lateral = -s[:, None] * dx + c[:, None] * dy
        inside = ((longitudinal > -cfg.rear - pad[:, None])
                  & (longitudinal < cfg.front + pad[:, None])
                  & (np.abs(lateral) < cfg.width / 2 + pad[:, None]))
        if escaping:
            # A contact already overlapping the body must not forbid backing
            # out. Permit only decreasing penetration until it first clears;
            # new contacts and re-entry still block the reverse rollout.
            separation = np.maximum.reduce((longitudinal - cfg.front,
                -cfg.rear - longitudinal, np.abs(lateral) - cfg.width / 2))
            cleared = np.maximum.accumulate(~inside, axis=0)
            exiting = (inside[0][None, :] & ~cleared
                       & (separation >= separation[0][None, :] - 0.005))
            inside &= ~exiting
        blocked |= np.any(inside, axis=1)
    if visibility:
        # Reject routes behind unseen obstacles as well as measured hits.
        for side in (-1.0, 0.0, 1.0):
            px = poses[:, 0] + cfg.front * c - side * (cfg.width / 2) * s - cfg.lidar_x
            py = poses[:, 1] + cfg.front * s + side * (cfg.width / 2) * c
            bearing, distance = np.arctan2(py, px), np.hypot(px, py)
            indices = np.searchsorted(scan.angles, bearing)
            covered = (indices > 0) & (indices < len(scan.angles))
            indices = np.clip(indices, 1, len(scan.angles) - 1)
            observed = np.minimum(scan.ranges[indices], scan.ranges[indices - 1])
            valid = scan.valid[indices] & scan.valid[indices - 1]
            blocked |= ~covered | ~valid | (distance > observed + 0.015)
    hits = np.flatnonzero(blocked)
    return max(0.0, float(stations[hits[0]]) - cfg.sample_step / 2) if len(hits) else float(stations[-1])


def stopping_speed(distance, cfg=CONFIG):
    usable = max(0.0, distance - 0.08)
    delay = cfg.braking * cfg.reaction
    return max(0.0, math.sqrt(delay * delay + 2 * cfg.braking * usable) - delay)


@dataclass
class Choice:
    steering: float
    speed: float
    free: float
    kind: str = 'disparity'


@dataclass
class StallWatchdog:
    since: float | None = None

    def update(self, now, commanded, measured):
        if abs(commanded) > 0.15 or measured > 0.20:
            self.since = None
            return False
        if self.since is None:
            self.since = now
        return now - self.since > 0.8


class DisparityExtender:
    def __init__(self, cfg=CONFIG):
        self.cfg = cfg
        self.last_angle = 0.0

    def choose(self, scan, speed, steering):
        cfg = self.cfg
        if scan is None:
            return None
        mask = np.abs(scan.angles) < math.radians(95)
        angles, ranges = scan.angles[mask], scan.ranges[mask].copy()
        step = float(np.median(np.diff(angles)))
        original = ranges.copy()
        for i in np.flatnonzero(np.abs(np.diff(original)) > cfg.disparity_threshold):
            near = max(0.06, min(original[i], original[i + 1]))
            padding = math.ceil(math.asin(min(0.99, (cfg.width / 2 + cfg.margin) / near)) / step)
            if original[i] < original[i + 1]:
                ranges[i + 1:min(len(ranges), i + padding + 2)] = np.minimum(
                    ranges[i + 1:min(len(ranges), i + padding + 2)], near)
            else:
                ranges[max(0, i - padding):i + 1] = np.minimum(
                    ranges[max(0, i - padding):i + 1], near)
        depth = np.minimum(ranges, 12.0)
        scores = depth - 0.9 * np.abs(angles) - 0.8 * np.abs(angles - self.last_angle)
        scores[(ranges < 0.45) | (np.abs(angles) > math.radians(85))] = -np.inf
        selected, choices = [], []
        lookahead = np.clip(0.85 + 0.22 * speed, cfg.lookahead_min, cfg.lookahead_max)
        for i in np.argsort(scores)[::-1]:
            if not np.isfinite(scores[i]):
                break
            angle = float(angles[i])
            if any(abs(angle - a) < math.radians(4) for a in selected):
                continue
            selected.append(angle)
            target = float(np.clip(math.atan2(2 * cfg.wheelbase * math.sin(angle), lookahead),
                                   -cfg.max_steer, cfg.max_steer))
            distance, poses = arc(target, steering, speed, preview_distance(speed, cfg), cfg)
            free = free_distance(scan, distance, poses, cfg)
            if free > 0.10:
                k = abs(math.tan(target) / cfg.wheelbase)
                limit = min(cfg.reactive_speed, stopping_speed(free, cfg),
                            math.sqrt(cfg.lateral_accel / max(k, 0.025)))
                score = min(free, 7.0) + 0.06 * depth[i] - 0.65 * abs(angle)
                score -= 0.5 * abs(target - steering)
                choices.append((score, angle, Choice(target, limit, free)))
            if len(selected) >= 12:
                break
        if not choices:
            return None
        _, self.last_angle, choice = max(choices, key=lambda item: item[0])
        return choice


# LEARNING
def resample_closed(points, spacing):
    delta = np.linalg.norm(np.diff(points, axis=0), axis=1)
    points = points[np.r_[True, delta > 0.015]]
    if np.linalg.norm(points[-1] - points[0]) < 0.02:
        points = points[:-1]
    closed = np.vstack((points, points[0]))
    stations = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
    count = max(80, math.ceil(stations[-1] / spacing))
    sample = np.linspace(0.0, stations[-1], count, endpoint=False)
    return np.column_stack([np.interp(sample, stations, closed[:, j]) for j in range(2)])


def closed_curvature(points):
    return curvature(np.vstack((points[-1], points, points[0])))[1:-1]


def cyclic_speed(points, k, clearance, cfg=CONFIG):
    ds = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    speed = np.minimum(cfg.race_speed, np.sqrt(cfg.lateral_accel / np.maximum(np.abs(k), 0.005)))
    speed = np.minimum(speed, cfg.clearance_speed_base + cfg.clearance_speed_gain * clearance)
    squared = speed * speed
    n = len(points)
    for j in range(2 * n):
        i = j % n
        squared[(i + 1) % n] = min(squared[(i + 1) % n], squared[i] + 2 * cfg.acceleration * ds[i])
    for j in range(2 * n - 1, -1, -1):
        i = j % n
        squared[i] = min(squared[i], squared[(i + 1) % n] + 2 * cfg.braking * ds[i])
    return np.sqrt(np.maximum(squared, 0.0))


@dataclass
class Route:
    points: np.ndarray
    speeds: np.ndarray
    clearance: np.ndarray
    metadata: dict
    obstacles: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))

    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=float)
        self.speeds = np.asarray(self.speeds, dtype=float)
        self.clearance = np.asarray(self.clearance, dtype=float)
        delta = np.roll(self.points, -1, axis=0) - self.points
        self.stations = np.r_[0.0, np.cumsum(np.linalg.norm(delta, axis=1))]
        self.length = float(self.stations[-1])
        tangent = np.roll(self.points, -1, axis=0) - np.roll(self.points, 1, axis=0)
        self.headings = np.arctan2(tangent[:, 1], tangent[:, 0])
        self.k = closed_curvature(self.points)
        self.tree = cKDTree(self.points)
        self.wall_tree = cKDTree(self.obstacles) if len(self.obstacles) else None

    def sample(self, stations):
        s = np.mod(stations, self.length)
        def interpolate(array):
            return np.interp(s, self.stations, np.r_[array, array[0]])
        points = np.column_stack((interpolate(self.points[:, 0]), interpolate(self.points[:, 1])))
        headings = np.arctan2(interpolate(np.sin(self.headings)), interpolate(np.cos(self.headings)))
        return points, headings, interpolate(self.speeds), interpolate(self.k)

    def nearest(self, pose, previous=None):
        if previous is None:
            _, indices = self.tree.query(pose[:2], k=min(40, len(self.points)))
            indices = np.atleast_1d(indices)
            score = np.linalg.norm(self.points[indices] - pose[:2], axis=1)
            score += 1.5 * np.abs(wrap(self.headings[indices] - pose[2]))
            i = int(indices[np.argmin(score)])
            return float(self.stations[i]), float(np.linalg.norm(self.points[i] - pose[:2]))
        samples = previous + np.arange(-1.0, 4.0, 0.10)
        points, headings, _, _ = self.sample(samples)
        score = np.linalg.norm(points - pose[:2], axis=1)
        score += 0.3 * np.abs(wrap(headings - pose[2]))
        i = int(np.argmin(score))
        return float(samples[i]), float(np.linalg.norm(points[i] - pose[:2]))

    def frame_matches(self, start):
        try:
            seed = np.asarray(self.metadata.get('start_pose', []), dtype=float)
        except (TypeError, ValueError):
            return False
        return (seed.shape == (3,) and np.isfinite(seed).all()
                and np.linalg.norm(seed[:2] - start[:2]) < 1.5
                and abs(float(wrap(seed[2] - start[2]))) < 0.6)


class BoundaryMemory:
    def __init__(self, cfg=CONFIG):
        self.cfg, self.cells = cfg, {}

    def add(self, points):
        for point in points[::2]:
            key = tuple(np.rint(point / self.cfg.cloud_resolution).astype(int))
            self.cells[key] = (float(point[0]), float(point[1]))
        while len(self.cells) > self.cfg.cloud_limit:
            self.cells.pop(next(iter(self.cells)))

    def snapshot(self):
        return np.asarray(list(self.cells.values()), dtype=np.float32).reshape(-1, 2)


def footprint_hits(points, headings, tree, cfg=CONFIG, padding=0.0):
    center_offset = (cfg.front - cfg.rear) / 2
    half_length = (cfg.front + cfg.rear) / 2
    c, s = np.cos(headings), np.sin(headings)
    centers = points + center_offset * np.column_stack((c, s))
    radius = math.hypot(half_length + padding, cfg.width / 2 + padding) + 0.03
    neighbours = tree.query_ball_point(centers, radius)
    bad = np.zeros(len(points), dtype=bool)
    for i, ids in enumerate(neighbours):
        if not ids:
            continue
        delta = tree.data[ids] - points[i]
        longitudinal = c[i] * delta[:, 0] + s[i] * delta[:, 1]
        lateral = -s[i] * delta[:, 0] + c[i] * delta[:, 1]
        # Offline observations have range noise; live collision checking keeps
        # the full padded body and is authoritative before every command.
        bad[i] = np.any((longitudinal > -cfg.rear + 0.01 - padding)
                        & (longitudinal < cfg.front - 0.01 + padding)
                        & (np.abs(lateral) < cfg.width / 2 - 0.012 + padding))
    return bad


def fit_lap(recording, obstacles, metadata, cfg=CONFIG):
    data = np.asarray(recording, dtype=float)
    if data.ndim != 2 or data.shape[1] != 5 or len(data) < 100 or not np.isfinite(data).all():
        raise ValueError('incomplete or nonfinite recorded lap')
    points = data[:, :2]
    gaps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    length = float(gaps.sum())
    if not 20.0 < length < 5000.0 or gaps.max() > 1.5:
        raise ValueError('recording contains an odometry gap or invalid length')
    if np.linalg.norm(points[-1] - points[0]) > 1.5:
        raise ValueError('lap does not close')
    if abs(float(wrap(data[-1, 2] - data[0, 2]))) > 0.8:
        raise ValueError('lap closure has inconsistent heading')
    if metadata.get('collisions', 1) != 0:
        raise ValueError('collided lap retained as raw data only')
    raw = resample_closed(points, cfg.path_spacing)
    if len(obstacles) < 20 or not np.isfinite(obstacles).all():
        raise ValueError('insufficient boundary observations')
    tree = cKDTree(obstacles)
    tangent = np.roll(raw, -1, axis=0) - np.roll(raw, 1, axis=0)
    headings = np.arctan2(tangent[:, 1], tangent[:, 0])
    normals = np.column_stack((-np.sin(headings), np.cos(headings)))
    offset = np.zeros(len(raw))
    # Infer cross-track wall clearance from our own LiDAR observations. This
    # recenters a wall-hugging exploration lap without a supplied centerline.
    for i, ids in enumerate(tree.query_ball_point(raw, 2.5)):
        delta = obstacles[ids] - raw[i]
        forward = delta @ np.array([math.cos(headings[i]), math.sin(headings[i])])
        side = (delta @ normals[i])[np.abs(forward) < 0.30]
        left, right = side[side > cfg.width/2], side[side < -cfg.width/2]
        if len(left) and len(right) and 0.5 < left.min() - right.max() < 5.0:
            offset[i] = np.clip((left.min() + right.max()) / 2, -0.40, 0.40)
    offset = gaussian_filter1d(offset, sigma=8.0, mode='wrap')
    selected, best_time = None, float('inf')
    for weight in (0.0, 0.5, 1.0):
        base = raw + weight * offset[:, None] * normals
        for sigma in (3.0, 5.0, 8.0):
            candidate = gaussian_filter1d(base, sigma=sigma, axis=0, mode='wrap')
            change = candidate - raw
            change *= np.minimum(1.0, 0.45 / np.maximum(np.linalg.norm(change, axis=1), 1e-8))[:, None]
            candidate = raw + change
            tangent = np.roll(candidate, -1, axis=0) - np.roll(candidate, 1, axis=0)
            headings = np.arctan2(tangent[:, 1], tangent[:, 0])
            k = closed_curvature(candidate)
            if np.max(np.abs(k)) > math.tan(cfg.max_steer) / cfg.wheelbase:
                continue
            if np.any(footprint_hits(candidate, headings, tree, cfg, padding=cfg.margin + 0.02)):
                continue
            centers = candidate + (cfg.front - cfg.rear)/2 * np.column_stack((np.cos(headings), np.sin(headings)))
            clearance = np.maximum(0.0, tree.query(centers)[0] - cfg.width/2)
            speeds = cyclic_speed(candidate, k, clearance, cfg)
            eta = float(np.sum(np.linalg.norm(np.roll(candidate, -1, axis=0)-candidate, axis=1) / speeds))
            if eta < best_time:
                selected, best_time = (candidate, headings, k), eta
    if selected is None:
        raise ValueError('no observed collision-free smoothing of this lap')
    points, headings, k = selected
    centers = points + (cfg.front - cfg.rear) / 2 * np.column_stack((np.cos(headings), np.sin(headings)))
    clearance = np.maximum(0.0, tree.query(centers)[0] - cfg.width / 2)
    speeds = cyclic_speed(points, k, clearance, cfg)
    meta = dict(metadata, schema=1, complete=True, source='practice_sensors')
    meta['estimated_time'] = float(np.sum(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
                                         / np.maximum(speeds, 0.2)))
    return Route(points, speeds, clearance, meta, obstacles)


class Store:
    """No default folder, no directory creation, and no race-mode writes."""
    def __init__(self, mode, directory, cfg=CONFIG):
        self.mode, self.cfg = mode, cfg
        self.root = Path(directory) if directory else None
        if self.root is not None and (not self.root.is_absolute() or not self.root.is_dir()):
            self.root = None

    def atomic(self, filename, **arrays):
        if self.mode != 'practice' or self.root is None:
            return False
        if sum(np.asarray(a).nbytes for a in arrays.values()) > self.cfg.storage_limit:
            raise ValueError('learned-data size limit exceeded')
        if filename not in ('racing_line.npz', 'recorded_lap.npz'):
            raise ValueError('unsupported data filename')
        destination = self.root / filename
        if destination.is_symlink():
            raise ValueError('refusing a symlink data file')
        temporary = self.root / ('.' + filename + '.' + uuid.uuid4().hex + '.tmp')
        try:
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0)
            fd = os.open(temporary, flags, 0o600)
            with os.fdopen(fd, 'wb') as stream:
                np.savez(stream, **arrays)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
            return True
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def save_raw(self, recording, obstacles, metadata):
        return self.atomic('recorded_lap.npz', recording=np.asarray(recording, dtype=np.float32),
                           obstacles=np.asarray(obstacles, dtype=np.float32),
                           metadata=np.asarray(json.dumps(metadata)))

    def save_route(self, route):
        return self.atomic('racing_line.npz', points=route.points.astype(np.float32),
                           speeds=route.speeds.astype(np.float32),
                           clearance=route.clearance.astype(np.float32),
                           obstacles=route.obstacles.astype(np.float32),
                           metadata=np.asarray(json.dumps(route.metadata)))

    def load(self):
        if self.root is None:
            return None
        filename = self.root / 'racing_line.npz'
        if filename.is_symlink() or not filename.is_file() or filename.stat().st_size > self.cfg.storage_limit:
            return None
        try:
            with zipfile.ZipFile(filename) as archive:
                entries = archive.infolist()
                if len(entries) > 12 or sum(e.file_size for e in entries) > 3 * self.cfg.storage_limit:
                    return None
            with np.load(filename, allow_pickle=False) as saved:
                points, speeds = saved['points'], saved['speeds']
                clearance, obstacles = saved['clearance'], saved['obstacles']
                metadata = json.loads(str(saved['metadata'].item()))
                seed = np.asarray(metadata.get('start_pose', []), dtype=float)
                n = len(points)
                if (points.shape != (n, 2) or not 80 <= n <= 40000
                        or speeds.shape != (n,) or clearance.shape != (n,)
                        or obstacles.ndim != 2 or obstacles.shape[1] != 2
                        or not 20 <= len(obstacles) <= self.cfg.cloud_limit
                        or not all(np.isfinite(a).all() for a in (points, speeds, clearance, obstacles))
                        or np.any(clearance < 0)
                        or np.any(speeds <= 0)
                        or metadata.get('schema') != 1 or metadata.get('complete') is not True
                        or metadata.get('source') != 'practice_sensors'
                        or seed.shape != (3,) or not np.isfinite(seed).all()
                        or metadata.get('collisions') != 0):
                    return None
                gaps = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
                if gaps.max() > 1.5 or gaps.min() < 0.005 or not 20 < gaps.sum() < 5000:
                    return None
                route = Route(points.copy(), speeds.copy(), clearance.copy(), metadata, obstacles.copy())
                if np.max(np.abs(route.k)) > math.tan(self.cfg.max_steer) / self.cfg.wheelbase * 1.01:
                    return None
                if np.any(footprint_hits(route.points, route.headings, cKDTree(route.obstacles), self.cfg, padding=self.cfg.margin)):
                    return None
                # Recompute limits instead of trusting serialized speed values.
                route.speeds = cyclic_speed(route.points, route.k, route.clearance, self.cfg)
                return route
        except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile, EOFError,
                MemoryError, OverflowError):
            return None


# PURSUIT
class AdaptivePursuit:
    def __init__(self, cfg=CONFIG):
        self.cfg, self.progress = cfg, None

    def reset(self):
        self.progress = None

    def choose(self, route, pose, scan, speed, steering):
        cfg = self.cfg
        station, error = route.nearest(pose, self.progress)
        if error > 2.5:
            self.reset()
            return None
        reference, heading, _, _ = route.sample(np.asarray([station]))
        heading_error = float(wrap(pose[2] - heading[0]))
        if abs(heading_error) > 0.85:
            return None
        self.progress = station
        normal = np.asarray([-math.sin(heading[0]), math.cos(heading[0])])
        d0 = float(np.dot(np.asarray(pose[:2]) - reference[0], normal))
        distance = min(cfg.preview_max, preview_distance(speed, cfg) + 1.0)
        stations = np.linspace(0.0, distance, math.ceil(distance / cfg.sample_step) + 1)
        center, headings, limits, k_ref = route.sample(station + stations)
        normals = np.column_stack((-np.sin(headings), np.cos(headings)))
        slope = float(np.clip(math.tan(heading_error), -0.65, 0.65))
        transition = min(distance, max(1.6, 0.35 * speed + 1.0, 4.0 * abs(d0)))
        t = np.minimum(stations, transition)
        matrix = np.array([[transition**3, transition**4, transition**5],
                           [3*transition**2, 4*transition**3, 5*transition**4],
                           [6*transition, 12*transition**2, 20*transition**3]])
        a, b, c = np.linalg.solve(matrix, [-d0 - slope * transition, -slope, 0.0])
        lateral = d0 + slope*t + a*t**3 + b*t**4 + c*t**5
        active = stations < transition
        first = np.where(active, slope + 3*a*t**2 + 4*b*t**3 + 5*c*t**4, 0.0)
        second = np.where(active, 6*a*t + 12*b*t**2 + 20*c*t**3, 0.0)
        points = center + normals * lateral[:, None]
        points[0] = pose[:2]
        local = to_local(points, pose)
        along = 1.0 - k_ref * lateral
        tangent = headings + np.arctan2(first, along) - pose[2]
        poses = np.column_stack((local, tangent))
        # Differentiate the smooth Frenet transition analytically. Taking
        # second differences of interpolated polylines creates false curvature
        # peaks at sample boundaries and unnecessary braking.
        derivative = np.gradient(k_ref, stations)
        k = (along * (k_ref * along + second)
             + first * (derivative * lateral + 2*k_ref*first))
        k /= np.maximum((along**2 + first**2)**1.5, 1e-6)
        if np.max(np.abs(k)) > math.tan(cfg.max_steer) / cfg.wheelbase * 1.05:
            return None
        if route.wall_tree is None or np.any(footprint_hits(points, tangent + pose[2],
                                        route.wall_tree, cfg, padding=cfg.margin)):
            return None
        # Practice already observed this corridor. An inner wall occluding the
        # next corner is not an obstacle on the validated learned racing line.
        free = free_distance(scan, stations, poses, cfg)
        if free < 0.45:
            return None
        lookahead = float(np.clip(0.8 + 0.28 * speed, cfg.lookahead_min, cfg.lookahead_max))
        lookahead /= 1.0 + min(0.5, np.max(np.abs(k_ref[stations < lookahead + 1.0])) * 0.8)
        lookahead = max(cfg.lookahead_min, lookahead)
        index = min(len(local)-1, int(np.searchsorted(stations, min(lookahead, free))))
        aim = local[index]
        if aim[0] <= 0.05:
            return None
        delta = float(np.clip(math.atan2(2*cfg.wheelbase*aim[1],
                              max(0.1, float(np.dot(aim, aim)))), -cfg.max_steer, cfg.max_steer))
        end = max(2, int(np.searchsorted(stations, min(free, distance))))
        local_limits = np.minimum(limits[:end],
            np.sqrt(cfg.lateral_accel / np.maximum(np.abs(k[:end]), 0.01)))
        braking_room = np.maximum(0.0, stations[:end] - speed * cfg.reaction)
        reachable = np.sqrt(local_limits**2 + 2 * cfg.braking * braking_room)
        limit = min(float(np.min(reachable)), stopping_speed(free, cfg))
        return Choice(delta, limit, free, 'pursuit')


# NODE
class HybridController(Node):
    def __init__(self):
        super().__init__('stage3_hybrid')
        self.cfg = CONFIG
        self.mode = os.environ.get('F1TENTH_MODE', 'race').lower()
        if self.mode not in ('practice', 'race'):
            self.mode = 'race'
        directory = os.environ.get('F1TENTH_DATA_DIR', '') if 'F1TENTH_MODE' in os.environ else ''
        self.store = Store(self.mode, directory)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='stage3_learning')
        self.future = self.pool.submit(self.store.load) if self.mode == 'race' else None
        self.route, self.start_pose, self.pose, self.scan = None, None, None, None
        self.route_checked = False
        self.memory = BoundaryMemory()
        self.disparity, self.pursuit = DisparityExtender(), AdaptivePursuit()
        self.last_scan = self.last_odom = float('-inf')
        self.last_cloud = self.last_log = 0.0
        self.speed = self.steering = self.command_speed = 0.0
        self.last_tick = time.monotonic()
        self.position_history = deque(maxlen=240)
        self.racing, self.laps, self.collision_active = False, 0, False
        self.collisions, self.lap_collisions = 0, 0
        self.recorded, self.lap_history = [], []
        self.best_eta = float('inf')
        self.recovery = False
        self.recovery_start = self.reverse_distance = 0.0
        self.reverse_origin = None
        self.watchdog = StallWatchdog()
        self.created = time.monotonic()
        self.drive = self.create_publisher(AckermannDriveStamped, '/drive', 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/ego_racecar/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Bool, '/ego_racecar/collision', self.on_collision, 10)
        self.create_subscription(String, '/competition/race_status', self.on_status, 10)
        self.create_subscription(Int32, '/competition/lap_count', self.on_lap, 10)
        self.create_subscription(Float32MultiArray, '/competition/lap_history', self.on_history, 10)
        self.timer = self.create_timer(self.cfg.period, self.tick)
        self.get_logger().info(f'mode={self.mode}; sensor-only startup; reactive fallback ready')

    def publish(self, speed, steering):
        message = AckermannDriveStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.drive.speed = float(np.clip(speed, -0.5, self.cfg.race_speed))
        message.drive.steering_angle = float(np.clip(steering, -self.cfg.max_steer, self.cfg.max_steer))
        self.drive.publish(message)
        self.command_speed, self.steering = message.drive.speed, message.drive.steering_angle

    def on_scan(self, message):
        try:
            self.scan = Scan.decode(message)
            self.last_scan = time.monotonic()
        except (ValueError, FloatingPointError):
            self.scan = None

    def on_odom(self, message):
        p, q = message.pose.pose.position, message.pose.pose.orientation
        values = (p.x, p.y, q.x, q.y, q.z, q.w)
        if not all(math.isfinite(value) for value in values):
            self.pose = None
            return
        yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        pose = np.asarray([p.x, p.y, yaw])
        if self.pose is not None and np.linalg.norm(pose[:2] - self.pose[:2]) > 2.0:
            self.pursuit.reset()
            self.position_history.clear()
            self.recorded.clear()
            self.route = None
        self.pose = pose
        self.last_odom = time.monotonic()
        velocity = message.twist.twist.linear
        self.speed = math.hypot(velocity.x, velocity.y)
        if not math.isfinite(self.speed):
            self.pose = None
            return
        if self.start_pose is None:
            self.start_pose = pose.copy()
        if not self.position_history or np.linalg.norm(pose[:2] - self.position_history[-1][1][:2]) > 0.04:
            self.position_history.append((self.last_odom, pose.copy()))
        if self.mode == 'practice' and self.racing and self.command_speed >= 0:
            if not self.recorded or np.linalg.norm(pose[:2] - self.recorded[-1][:2]) > self.cfg.sample_spacing:
                # Erase only short backtracking loops caused by recovery.
                if len(self.recorded) > 8:
                    recent = np.asarray(self.recorded[-35:])[:, :2]
                    index = int(np.argmin(np.linalg.norm(recent - pose[:2], axis=1)))
                    if index < len(recent) - 3 and np.linalg.norm(recent[index] - pose[:2]) < 0.12:
                        del self.recorded[len(self.recorded) - len(recent) + index + 1:]
                self.recorded.append([p.x, p.y, yaw, self.speed, self.last_odom])

    def on_collision(self, message):
        contact = bool(message.data)
        if contact and not self.collision_active:
            self.collisions += 1
            self.recovery = True
            self.recovery_start = time.monotonic()
            self.reverse_origin = None
            self.get_logger().warning('Contact: checking a sensor-validated escape route')
        self.collision_active = contact

    def on_status(self, message):
        active = message.data.upper() == 'RACING'
        if active and not self.racing:
            self.recorded.clear()
            self.lap_collisions = self.collisions
        self.racing = active

    def on_history(self, message):
        self.lap_history = list(message.data)

    def on_lap(self, message):
        count = int(message.data)
        if count < self.laps:
            self.recorded.clear()
        if count > self.laps and self.mode == 'practice':
            if len(self.recorded) >= 100 and (self.future is None or self.future.done()):
                recording = np.asarray(self.recorded, dtype=float)
                cloud = self.memory.snapshot()
                metadata = dict(schema=1, complete=True, source='practice_sensors', lap=count,
                                collisions=self.collisions - self.lap_collisions,
                                start_pose=self.start_pose.tolist() if self.start_pose is not None else [])
                self.future = self.pool.submit(self.learn, recording, cloud, metadata, self.best_eta)
                self.get_logger().info(f'Lap {count}: queued immediate atomic checkpoint ({len(recording)} samples)')
            self.recorded.clear()
            self.lap_collisions = self.collisions
        self.laps = count

    def learn(self, recording, cloud, metadata, best_eta):
        # Save useful data before doing optimization; shutdown is not required.
        if not self.store.save_raw(recording, cloud, metadata):
            raise OSError('practice data folder unavailable; lap was not saved')
        route = fit_lap(recording, cloud, metadata)
        if route.metadata['estimated_time'] < best_eta:
            self.store.save_route(route)
        return route

    def collect_learning(self, now):
        if self.mode == 'practice' and self.pose is not None and now - self.last_cloud > 0.5:
            self.memory.add(self.scan.world_points(self.pose))
            self.last_cloud = now
        if self.future is not None and self.future.done():
            future, self.future = self.future, None
            try:
                result = future.result()
                if result is None and self.mode == 'race':
                    self.get_logger().info('No valid learned route; using Disparity Extender')
                if result is not None:
                    if self.mode == 'race':
                        self.route = result
                        self.route_checked = False
                        self.get_logger().info(f'Loaded learned route: {len(result.points)} points, {result.length:.1f} m')
                    else:
                        self.best_eta = min(self.best_eta, result.metadata['estimated_time'])
                        self.get_logger().info(f'Learned route saved; predicted lap {self.best_eta:.2f} s')
            except Exception as error:
                self.get_logger().warning(f'Learning/data unavailable; reactive driving continues: {error}')
        if self.route is not None and not self.route_checked and self.start_pose is not None:
            self.route_checked = True
            if not self.route.frame_matches(self.start_pose):
                self.route = None
                self.get_logger().warning('Learned start frame mismatch; using Disparity Extender')

    def backup(self, now, dt):
        if self.speed > 0.25:
            self.publish(0.0, self.steering)
            return
        # Return along a recently traversed, observed approach. Never assume
        # that the scanner's unseen rear sector is empty.
        target = None
        for stamp, pose in reversed(self.position_history):
            distance = np.linalg.norm(pose[:2] - self.pose[:2])
            if 0.22 < distance < 0.65:
                local = to_local(pose[None, :2], self.pose)[0]
                if local[0] < -0.12:
                    target = local
                    break
        if target is None:
            self.recovery = False
            self.publish(0.0, self.steering)
            return
        delta = float(np.clip(math.atan2(2*self.cfg.wheelbase*target[1], np.dot(target, target)),
                              -self.cfg.max_steer, self.cfg.max_steer))
        delta = float(np.clip(delta, self.steering - self.cfg.steer_rate*dt,
                              self.steering + self.cfg.steer_rate*dt))
        distance, poses = arc(delta, self.steering, 0.45, min(0.40, np.linalg.norm(target)),
                              self.cfg, direction=-1)
        free = free_distance(self.scan, distance, poses, self.cfg, visibility=False, escaping=True)
        if self.reverse_origin is None:
            self.reverse_origin = self.pose[:2].copy()
            self.recovery_start = now
        if (now - self.recovery_start > 1.25
                or np.linalg.norm(self.pose[:2] - self.reverse_origin) > 0.35):
            self.recovery = False
            self.reverse_origin = None
            self.pursuit.reset()
        self.publish(-min(0.45, stopping_speed(free)) if free > 0.12 else 0.0, delta)

    def tick(self):
        try:
            self.control()
        except Exception as error:
            now = time.monotonic()
            if now - self.last_log > 2.0:
                self.get_logger().error(f'Control error; retrying without exiting: {type(error).__name__}: {error}')
                self.last_log = now
            self.publish(0.0, 0.0)

    def control(self):
        now = time.monotonic()
        dt = float(np.clip(now - self.last_tick, 0.01, 0.12))
        self.last_tick = now
        if (self.pose is None or self.scan is None or now - self.last_scan > self.cfg.sensor_timeout
                or now - self.last_odom > self.cfg.sensor_timeout):
            self.publish(0.0, self.steering)
            return
        self.collect_learning(now)
        if self.recovery:
            escape = self.disparity.choose(self.scan, self.speed, self.steering)
            if escape is not None and escape.free > 0.6 and not self.collision_active:
                self.recovery = False
                self.reverse_origin = None
            else:
                self.backup(now, dt)
                return
        choice = None
        if self.mode == 'race' and self.route is not None and self.route_checked:
            choice = self.pursuit.choose(self.route, self.pose, self.scan, self.speed, self.steering)
        if choice is None:
            choice = self.disparity.choose(self.scan, self.speed, self.steering)
        if choice is None:
            if self.watchdog.update(now, 0.0, self.speed):
                self.recovery = True
                self.reverse_origin = None
            self.publish(0.0, self.steering)
            return
        delta = float(np.clip(choice.steering, self.steering - self.cfg.steer_rate*dt,
                              self.steering + self.cfg.steer_rate*dt))
        preview = preview_distance(self.speed)
        stations, poses = arc(delta, self.steering, self.speed, preview, self.cfg)
        free = free_distance(self.scan, stations, poses)
        clearance_speed = stopping_speed(free)
        speed = min(choice.speed, clearance_speed,
                    math.sqrt(self.cfg.lateral_accel / max(abs(math.tan(delta)/self.cfg.wheelbase), 0.01)))
        acceleration = self.cfg.acceleration if choice.kind == 'pursuit' else self.cfg.reactive_acceleration
        speed = min(speed, max(0.0, self.command_speed) + acceleration*dt)
        if self.watchdog.update(now, speed, self.speed):
            self.recovery = True
            self.reverse_origin = None
        self.publish(speed, delta)
        if now - self.last_log > 5.0:
            self.get_logger().info(f'{self.mode} {choice.kind}: v={self.speed:.2f}/{speed:.2f} '
                                   f'free={free:.2f} laps={self.laps} '
                                   f'contacts={self.collisions} uptime={now-self.created:.1f}s')
            self.last_log = now


def main():
    interrupted = Event()
    previous = {sig: signal.signal(sig, lambda *_: interrupted.set())
                for sig in (signal.SIGINT, signal.SIGTERM)}
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = HybridController()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        while rclpy.ok() and not interrupted.is_set():
            try:
                executor.spin_once(timeout_sec=0.1)
            except ExternalShutdownException:
                break
            except Exception as error:
                # Middleware/callback faults must not terminate a race.
                if not interrupted.is_set() and rclpy.ok():
                    now = time.monotonic()
                    if now - node.last_log > 2.0:
                        node.get_logger().error(f'ROS callback failed; retrying: {error}')
                        node.last_log = now
                    node.publish(0.0, node.steering)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.timer.cancel()
        if rclpy.ok():
            node.publish(0.0, 0.0)
        node.pool.shutdown(wait=False, cancel_futures=True)
        executor.shutdown(timeout_sec=0.2)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
