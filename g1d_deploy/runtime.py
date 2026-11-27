"""Portable, actor-only inference for the tactile scan research policies.

This module has NO robot transport or command publisher. A checksum proves
integrity against this local manifest, not the publisher's authenticity. Only
load bundles obtained from a trusted source: TorchScript is executable code.
The normal-velocity helper is a reference transformation, NOT a safety system,
medical controller, or substitute for an independently engineered watchdog.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re

import numpy as np


class BundleError(ValueError):
    """An incomplete, modified, or unsupported portable bundle."""


def _relative_file(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise BundleError("Manifest paths must be nonempty POSIX relative paths")
    path = PurePosixPath(relative)
    if path.is_absolute() or any(part in (".", "..") for part in relative.split("/")):
        raise BundleError(f"Unsafe manifest path: {relative!r}")
    if any(not part for part in relative.split("/")):
        raise BundleError(f"Noncanonical manifest path: {relative!r}")
    target = root
    for part in path.parts:
        target = target / part
        if target.is_symlink():
            raise BundleError(f"Symlink not permitted in artifact path: {relative}")
    if not target.is_file() or not target.resolve().is_relative_to(root):
        raise BundleError(f"Missing or nonlocal artifact: {relative}")
    return target


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_bundle(bundle_root: str | Path) -> dict:
    """Verify all declared artifacts before any model deserialization.

    Repository documentation, source files, and local output files need not be
    listed. Every model entry must refer exclusively to listed artifact files.
    This permits ordinary git metadata without treating it as an extra model.
    """
    supplied_root = Path(bundle_root).absolute()
    if supplied_root.is_symlink():
        raise BundleError("Bundle root must not be a symlink")
    root = supplied_root.resolve()
    manifest_path = _relative_file(root, "manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BundleError(f"Cannot parse bundle manifest: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("format") != "g1d_sim2real_bundle_v1":
        raise BundleError("Unsupported portable bundle format")
    files, models = manifest.get("files"), manifest.get("models")
    if not isinstance(files, dict) or not files or not isinstance(models, dict) or not models:
        raise BundleError("Manifest must declare files and models")
    for relative, expected in files.items():
        if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
            raise BundleError(f"Invalid SHA256 for {relative!r}")
        if relative == "manifest.json":
            raise BundleError("Manifest cannot hash itself")
        target = _relative_file(root, relative)
        if _sha256(target) != expected:
            raise BundleError(f"Artifact checksum mismatch: {relative}")
    required_by_kind = {
        "torchscript_actor": ("actor_path", "schema_path", "config_path", "fixture_path"),
        "native_sb3_archive": ("native_model_path", "normalization_path", "pair_path", "schema_path", "config_path"),
    }
    for name, entry in models.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise BundleError("Invalid model entry")
        kind = entry.get("kind", "torchscript_actor")
        if kind not in required_by_kind:
            raise BundleError(f"Unsupported model kind {kind!r} for {name!r}")
        for key in required_by_kind[kind]:
            relative = entry.get(key)
            if not isinstance(relative, str) or relative not in files:
                raise BundleError(f"Model {name!r} {key} is not a verified artifact")
        for key, relative in entry.items():
            if key.endswith("_path") and (not isinstance(relative, str) or relative not in files):
                raise BundleError(f"Model {name!r} {key} is not a verified artifact")
    return manifest


class VerifiedActor:
    """Verified deterministic TorchScript actor, with no MuJoCo/SB3 dependency."""

    def __init__(self, bundle_root: str | Path, model: str = "scan_tactile", *, device: str = "cpu"):
        self.root = Path(bundle_root).resolve()
        # All artifacts, including the unselected actors, are checked first.
        self.manifest = verify_bundle(bundle_root)
        if model not in self.manifest["models"]:
            raise BundleError(f"Unknown model {model!r}; choose {sorted(self.manifest['models'])}")
        self.name, self.entry = model, self.manifest["models"][model]
        if self.entry.get("kind", "torchscript_actor") != "torchscript_actor":
            raise BundleError(f"Model {model!r} is a native SB3 archive, not a portable TorchScript actor; "
                              "it is retained for provenance/simulation and cannot be replayed by this offline actor runtime")
        self.schema = json.loads(_relative_file(self.root, self.entry["schema_path"]).read_text())
        self.config = json.loads(_relative_file(self.root, self.entry["config_path"]).read_text())
        self._validate_schema()
        # Import/load only after artifact integrity and schema validation.
        import torch
        self._torch = torch
        self.device = torch.device(device)
        self.actor = torch.jit.load(str(_relative_file(self.root, self.entry["actor_path"])),
                                    map_location=self.device).eval()

    def _validate_schema(self):
        schema = self.schema
        if not isinstance(schema, dict):
            raise BundleError("Actor schema must be an object")
        for key, expected in (("actor_dimension", 720), ("history_frames", 8), ("frame_dimension", 90)):
            if type(schema.get(key)) is not int or schema[key] != expected:
                raise BundleError(f"Unsupported {key}: expected {expected}")
        if schema.get("observation_mode") not in ("tactile", "no_tactile"):
            raise BundleError("Only explicitly tactile/no_tactile actors are supported")
        settings = schema.get("action")
        if not isinstance(settings, dict):
            raise BundleError("Missing action scaling in schema")
        for key in ("normal_speed_m_s", "max_action_delta"):
            value = settings.get(key)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                raise BundleError(f"Invalid action.{key}")
        if settings["max_action_delta"] > 2:
            raise BundleError("max_action_delta must not exceed the action range")
        # This bundle is a reproduction of the declared trained action mapping,
        # not a tool for changing speed/force limits without retraining.
        if settings["normal_speed_m_s"] != .004 or settings["max_action_delta"] != .15:
            raise BundleError("Unexpected trained normal-action scaling")

    @property
    def fixture_path(self) -> Path:
        return _relative_file(self.root, self.entry["fixture_path"])

    def predict(self, observation) -> np.ndarray:
        """Return normalized advisory actions for one 720-vector or N x 720.

        Inputs are already scaled/history-stacked EXACTLY as during training.
        This function does not infer geometry, convert taxels to Newtons, or
        synthesize missing inputs. Non-tactile actors always zero their touch
        and touch-difference channels in every historical frame.
        """
        try:
            supplied = np.asarray(observation)
            if supplied.dtype.kind not in "fiu" or supplied.ndim not in (1, 2):
                raise ValueError("Expected a numeric actor vector or batch")
            if supplied.shape[-1] != 720 or (supplied.ndim == 2 and len(supplied) == 0):
                raise ValueError("Expected actor shape (720,) or (N,720), N>0")
            if not np.isfinite(supplied).all():
                raise ValueError("Actor input contains NaN or Inf")
            array = np.array(supplied, dtype=np.float32, copy=True)
            if not np.isfinite(array).all():
                raise ValueError("Actor input overflows float32")
        except (TypeError, OverflowError) as exc:
            raise ValueError("Actor input must be a finite numeric array") from exc
        single = array.ndim == 1
        batch = array.reshape(-1, 720)
        if self.schema["observation_mode"] == "no_tactile":
            batch.reshape(-1, 8, 90)[:, :, :15] = 0.
        with self._torch.inference_mode():
            action = self.actor(self._torch.as_tensor(batch, device=self.device))
        if not isinstance(action, self._torch.Tensor):
            raise BundleError("Actor did not return a tensor")
        result = action.detach().cpu().numpy()
        if result.shape != (len(batch), 1) or not np.isfinite(result).all():
            raise BundleError("Actor must return one finite normal action per observation")
        result = np.clip(result.astype(np.float32), -1., 1.)
        return result[0] if single else result


@dataclass(frozen=True)
class AdvisoryNormalCommand:
    timestamp_s: float
    requested_action: float
    limited_action: float
    normal_velocity_m_s: float
    advisory_only: bool = True
    hardware_command_sent: bool = False

    def as_dict(self):
        return asdict(self)


class NormalActionReference:
    """Reference slew/scale conversion for logs, never connected to hardware.

    Timestamps must increase strictly, and stale gaps raise instead of emitting
    an advisory command. This is NOT a hardware watchdog: a separate validated
    controller must define what the robot does on any invalid/stale observation.
    """

    def __init__(self, *, normal_speed_m_s=.004, max_action_delta=.15, max_gap_s=.1):
        values = (normal_speed_m_s, max_action_delta, max_gap_s)
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError("Speed, action delta and timestamp gap must be positive and finite")
        if max_action_delta > 2:
            raise ValueError("Action delta cannot exceed 2")
        self.normal_speed_m_s = float(normal_speed_m_s)
        self.max_action_delta, self.max_gap_s = float(max_action_delta), float(max_gap_s)
        self.reset()

    def reset(self):
        self.previous_action = 0.
        self.previous_timestamp_s = None

    def update(self, action, timestamp_s: float) -> AdvisoryNormalCommand:
        array = np.asarray(action)
        if array.shape not in ((), (1,)) or array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            raise ValueError("Expected one finite normalized action")
        requested = float(array.reshape(-1)[0])
        if not -1. <= requested <= 1.:
            raise ValueError("Normalized action is outside [-1,1]")
        if isinstance(timestamp_s, bool) or not isinstance(timestamp_s, (float, int)) or not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("Timestamp must be finite, nonnegative seconds")
        timestamp_s = float(timestamp_s)
        if self.previous_timestamp_s is not None:
            delta = timestamp_s - self.previous_timestamp_s
            if delta <= 0 or delta > self.max_gap_s:
                raise ValueError("Timestamp is non-increasing or exceeds configured maximum gap; no advisory emitted")
        limited = float(np.clip(requested, self.previous_action-self.max_action_delta,
                                self.previous_action+self.max_action_delta))
        command = AdvisoryNormalCommand(timestamp_s, requested, limited,
                                         limited*self.normal_speed_m_s)
        self.previous_action, self.previous_timestamp_s = limited, timestamp_s
        return command
