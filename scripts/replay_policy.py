"""Replay recorded actor vectors offline. This script NEVER commands a robot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g1d_deploy import NormalActionReference, VerifiedActor


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=ROOT)
    parser.add_argument("--model", default="scan_tactile")
    parser.add_argument("--input", type=Path, help="NPZ with actor array; allow_pickle=False")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true", help="Compare the verified fixture to recorded source-policy actions")
    parser.add_argument("--max-gap-s", type=float, default=.1)
    args = parser.parse_args(argv)
    if not args.smoke and args.input is None:
        parser.error("Provide --input or --smoke; no synthetic hardware observations are generated")
    if args.output is not None and args.output.exists():
        parser.error("Output already exists; choose a new path")
    return args


def main(argv=None):
    args = parse_args(argv)
    actor = VerifiedActor(args.bundle_root, args.model, device=args.device)
    source = args.input or actor.fixture_path
    with np.load(source, allow_pickle=False) as archive:
        if "actor" not in archive:
            raise ValueError("Replay archive must contain actor observations")
        observations = np.asarray(archive["actor"])
        expected = np.asarray(archive["expected_action"]) if "expected_action" in archive else None
        timestamps = np.asarray(archive["timestamps_s"]) if "timestamps_s" in archive else None
    if observations.ndim != 2 or observations.shape[1:] != (720,):
        raise ValueError("Replay actor must have shape (N,720)")
    predictions = actor.predict(observations)
    report = dict(format="g1d_offline_actor_replay_v1", model=args.model,
        input=str(source), samples=len(observations), observation_mode=actor.schema["observation_mode"],
        advisory_only=True, hardware_command_sent=False, simulated_or_recorded_input=True,
        note="Inference replay only, not a robot trial, physical success evaluation, or medical safety validation",
        normalized_actions=predictions.tolist())
    if args.smoke:
        if expected is None or expected.shape != predictions.shape or not np.isfinite(expected).all():
            raise ValueError("Smoke comparison requires finite expected_action matching (N,1)")
        error = float(np.max(np.abs(predictions-expected)))
        report.update(source_policy_max_absolute_error=error, parity_tolerance=1e-6,
                      smoke_passed=error <= 1e-6)
        if error > 1e-6:
            raise ValueError(f"Source-policy parity failed: maximum absolute error {error:.9g}")
    if timestamps is not None:
        if timestamps.shape != (len(predictions),):
            raise ValueError("timestamps_s must have one value per recorded observation")
        settings = actor.schema["action"]
        limiter = NormalActionReference(normal_speed_m_s=settings["normal_speed_m_s"],
            max_action_delta=settings["max_action_delta"], max_gap_s=args.max_gap_s)
        report["advisory_normal_commands"] = [limiter.update(action, float(timestamp)).as_dict()
            for action, timestamp in zip(predictions, timestamps)]
    else:
        report["advisory_normal_commands"] = None
        report["timestamp_note"] = "No timestamps recorded: no temporal conversion or freshness claim is made"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps({key: value for key, value in report.items()
        if key not in ("normalized_actions", "advisory_normal_commands")}, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
