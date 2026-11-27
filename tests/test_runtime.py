"""Portable runtime contracts, using temporary test actors (not robot models)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from g1d_deploy import BundleError, NormalActionReference, VerifiedActor, verify_bundle


class ToyActor(torch.nn.Module):
    def forward(self, actor):
        return torch.tanh(actor[:, :1])


class InvalidOutputActor(torch.nn.Module):
    def forward(self, actor):
        return actor[:, :2]


class NonfiniteActor(torch.nn.Module):
    def forward(self, actor):
        return actor[:, :1] / 0.


class OutOfRangeActor(torch.nn.Module):
    def forward(self, actor):
        return actor[:, :1] * 10.


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.artifacts = self.root / "artifacts" / "scan_tactile"
        self.artifacts.mkdir(parents=True)
        self.actor_path = self.artifacts / "actor.pt"
        with torch.inference_mode():
            torch.jit.trace(ToyActor(), torch.zeros((1, 720))).save(str(self.actor_path))
        self.schema = dict(actor_dimension=720, history_frames=8, frame_dimension=90,
            observation_mode="tactile", action=dict(normal_speed_m_s=.004, max_action_delta=.15))
        self.schema_path = self.artifacts / "schema.json"
        self.schema_path.write_text(json.dumps(self.schema))
        (self.artifacts / "config.json").write_text("{}")
        self.observation = np.zeros((3, 720), np.float32)
        self.observation[:, 0] = [-.5, 0., .5]
        np.savez(self.artifacts / "parity_fixture.npz", actor=self.observation,
                 expected_action=np.tanh(self.observation[:, :1]), timestamps_s=[0., .02, .04])
        self.entry = dict(actor_path=self.relative(self.actor_path),
            schema_path=self.relative(self.schema_path),
            config_path=self.relative(self.artifacts / "config.json"),
            fixture_path=self.relative(self.artifacts / "parity_fixture.npz"))
        self.manifest = dict(format="g1d_sim2real_bundle_v1", files={}, models={"scan_tactile": self.entry})
        self.refresh_manifest()

    def relative(self, path):
        return path.relative_to(self.root).as_posix()

    def refresh_manifest(self):
        self.manifest["files"] = {self.relative(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.artifacts.iterdir() if path.is_file()}
        self.write_manifest()

    def write_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest))

    def replace_actor(self, model):
        torch.jit.trace(model, torch.ones((1, 720))).save(str(self.actor_path))
        self.refresh_manifest()

    def test_verify_predict_single_and_batch(self):
        actor = VerifiedActor(self.root)
        self.assertEqual(actor.predict(self.observation[0]).shape, (1,))
        result = actor.predict(self.observation)
        self.assertEqual(result.shape, (3, 1))
        np.testing.assert_allclose(result, np.tanh(self.observation[:, :1]), atol=1e-7)
        np.testing.assert_array_equal(result, actor.predict(self.observation))

    def test_bad_input_shapes_and_nonfinite(self):
        actor = VerifiedActor(self.root)
        cases = [np.zeros(719), np.zeros((1, 8, 90)), np.zeros((0, 720)),
                 np.full(720, np.nan), np.full(720, np.inf), np.full(720, "bad"), np.zeros(720, bool)]
        for value in cases:
            with self.subTest(shape=value.shape), self.assertRaises(ValueError):
                actor.predict(value)

    def test_no_tactile_masks_all_frames_without_changing_caller(self):
        self.schema["observation_mode"] = "no_tactile"
        self.schema_path.write_text(json.dumps(self.schema))
        self.refresh_manifest()
        actor = VerifiedActor(self.root)
        observation = np.ones((2, 720), np.float32)
        np.testing.assert_array_equal(actor.predict(observation), np.zeros((2, 1)))
        np.testing.assert_array_equal(observation, np.ones((2, 720)))
        # Inspect the delivered actor tensor to ensure every history frame,
        # not just the newest frame, is masked. No privileged branch exists.
        delivered = []
        class Recorder:
            def __call__(self, value):
                delivered.append(value.detach().cpu().numpy().copy())
                return value[:, :1]
        actor.actor = Recorder()
        actor.predict(observation)
        frames = delivered[0].reshape(2, 8, 90)
        np.testing.assert_array_equal(frames[:, :, :15], 0.)
        np.testing.assert_array_equal(frames[:, :, 15:], 1.)

    def test_modified_artifact_is_rejected_before_model_loading(self):
        self.actor_path.write_bytes(b"not a model")
        with self.assertRaisesRegex(BundleError, "checksum"):
            VerifiedActor(self.root)

    def test_unselected_model_asset_is_still_verified(self):
        other = self.artifacts / "other.pt"
        other.write_bytes(b"other")
        self.refresh_manifest()
        other.write_bytes(b"modified")
        with self.assertRaisesRegex(BundleError, "checksum"):
            verify_bundle(self.root)

    def test_unsafe_manifest_paths_rejected(self):
        digest = hashlib.sha256(b"outside").hexdigest()
        for path in ("../outside", "/tmp/outside", "artifacts/../outside", "a\\b", "a//b", "./inside"):
            self.manifest["files"] = {path: digest}
            self.write_manifest()
            with self.subTest(path=path), self.assertRaises(BundleError):
                verify_bundle(self.root)

    def test_symlink_artifact_rejected_even_with_matching_hash(self):
        link = self.artifacts / "symlink.pt"
        link.symlink_to(self.actor_path)
        self.refresh_manifest()
        with self.assertRaisesRegex(BundleError, "Symlink"):
            verify_bundle(self.root)

    def test_model_cannot_refer_to_unverified_file(self):
        self.entry["actor_path"] = "unlisted.pt"
        self.write_manifest()
        with self.assertRaisesRegex(BundleError, "verified artifact"):
            verify_bundle(self.root)

    def test_invalid_schema_rejected(self):
        self.schema["frame_dimension"] = 89
        self.schema_path.write_text(json.dumps(self.schema))
        self.refresh_manifest()
        with self.assertRaisesRegex(BundleError, "frame_dimension"):
            VerifiedActor(self.root)

    def test_unknown_model_and_format_rejected(self):
        with self.assertRaisesRegex(BundleError, "Unknown model"):
            VerifiedActor(self.root, "not_present")
        self.manifest["format"] = "other"
        self.write_manifest()
        with self.assertRaisesRegex(BundleError, "format"):
            verify_bundle(self.root)

    def test_native_archive_verified_but_cannot_be_loaded_as_actor(self):
        self.manifest["models"]["grasp_initializer"] = dict(kind="native_sb3_archive",
            native_model_path=self.entry["actor_path"], normalization_path=self.entry["fixture_path"],
            pair_path=self.entry["config_path"], schema_path=self.entry["schema_path"],
            config_path=self.entry["config_path"])
        self.write_manifest()
        verify_bundle(self.root)
        with self.assertRaisesRegex(BundleError, "native SB3 archive"):
            VerifiedActor(self.root, "grasp_initializer")
        self.manifest["models"]["grasp_initializer"]["normalization_path"] = "missing.pkl"
        self.write_manifest()
        with self.assertRaisesRegex(BundleError, "verified artifact"):
            verify_bundle(self.root)

    def test_additional_artifact_reference_cannot_bypass_manifest(self):
        self.entry["other_path"] = "unverified.bin"
        self.write_manifest()
        with self.assertRaisesRegex(BundleError, "verified artifact"):
            verify_bundle(self.root)

    def test_unknown_model_kind_rejected(self):
        self.entry["kind"] = "direct_hardware_controller"
        self.write_manifest()
        with self.assertRaisesRegex(BundleError, "Unsupported model kind"):
            verify_bundle(self.root)

    def test_invalid_actor_output_shape_rejected(self):
        self.replace_actor(InvalidOutputActor())
        with self.assertRaisesRegex(BundleError, "finite normal action"):
            VerifiedActor(self.root).predict(self.observation)

    def test_nonfinite_actor_output_rejected(self):
        self.replace_actor(NonfiniteActor())
        with self.assertRaisesRegex(BundleError, "finite normal action"):
            VerifiedActor(self.root).predict(self.observation)

    def test_finite_actor_output_clipped(self):
        self.replace_actor(OutOfRangeActor())
        result = VerifiedActor(self.root).predict(self.observation)
        np.testing.assert_array_equal(result, [[-1.], [0.], [1.]])

    def test_reference_slew_timestamps_and_no_hardware(self):
        reference = NormalActionReference()
        first = reference.update([1.], 100.)
        self.assertAlmostEqual(first.limited_action, .15)
        self.assertAlmostEqual(first.normal_velocity_m_s, .0006)
        self.assertTrue(first.advisory_only)
        self.assertFalse(first.hardware_command_sent)
        second = reference.update([-1.], 100.02)
        self.assertAlmostEqual(second.limited_action, 0.)
        for timestamp in (100.02, 100., 101., float("nan")):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                reference.update([1.], timestamp)
            self.assertEqual(reference.previous_timestamp_s, 100.02)
            self.assertEqual(reference.previous_action, 0.)
        reference.reset()
        self.assertEqual(reference.previous_action, 0.)
        self.assertIsNone(reference.previous_timestamp_s)
        self.assertAlmostEqual(reference.update(-1., 0.).limited_action, -.15)

    def test_reference_invalid_actions_and_configuration(self):
        reference = NormalActionReference()
        for action in ([1.1], [float("nan")], [0., 1.], [True]):
            with self.subTest(action=action), self.assertRaises(ValueError):
                reference.update(action, 0.)
        for kwargs in (dict(max_gap_s=0.), dict(normal_speed_m_s=-.1), dict(max_action_delta=3.)):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                NormalActionReference(**kwargs)

    def test_cli_smoke_and_no_overwrite(self):
        output = self.root / "output.json"
        command = [sys.executable, str(ROOT / "scripts" / "replay_policy.py"),
                   "--bundle-root", str(self.root), "--smoke", "--output", str(output)]
        result = subprocess.run(command, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(output.read_text())
        self.assertTrue(report["smoke_passed"])
        self.assertFalse(report["hardware_command_sent"])
        self.assertEqual(len(report["advisory_normal_commands"]), 3)
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
