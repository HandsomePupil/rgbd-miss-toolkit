"""Run against the shipped files, with only the package and standard library available."""
import unittest

from rgbd_miss.availability import COMPLETE, FrameState, load_release, verify_release


class ReleasedBenchmarks(unittest.TestCase):
    def test_all_fixed_frames_and_sidecars_match(self):
        for name, sequences, frames, missing, incomplete_starts in [
                ('DepthTrack_miss', 50, 76373, 44379, 16),
                ('RGBD1K_miss', 50, 117900, 68670, 18)]:
            with self.subTest(name=name):
                report = verify_release(name, protocol='v4')
                self.assertEqual(report['verified_sequences'], sequences)
                self.assertEqual(report['verified_frames'], frames)
                self.assertEqual(report['missing_frames'], missing)
                self.assertEqual(sequences - report['first_states']['complete'], incomplete_starts)

    def test_controls_and_time_axis(self):
        manifest = load_release('rgbd1k')
        self.assertTrue(manifest.frame('cart1', 0).paired)
        self.assertFalse(load_release('rgbd1k', protocol='v4').frame('cart1', 0).paired)
        self.assertEqual(manifest.frame('cart1', 0, mode='complete'), FrameState(0, COMPLETE))
        self.assertEqual(manifest.frame_count('cart1'), 500)
        self.assertEqual(manifest.frame('cart1', 499).frame_index, 499)
        for index in (500, -1, True):
            with self.assertRaises(IndexError):
                manifest.frame('cart1', index)
        with self.assertRaises(ValueError):
            manifest.assert_frame_count('cart1', 499)
        with self.assertRaises(KeyError):
            manifest.frame('pigeon04_wild', 0)
        with self.assertRaises(ValueError):
            manifest.frame('cart1', 0, mode='full_typo')
        with self.assertRaises(ValueError):
            load_release('RGBT')

    def test_state_bit_order(self):
        self.assertEqual(FrameState(0, (1, 0)).branch, 'depth_missing')
        self.assertEqual(FrameState(0, (0, 1)).branch, 'rgb_missing')
        with self.assertRaises(ValueError):
            FrameState(0, (0, 0))

    def test_loader_scalars_preserve_indices_and_bits(self):
        class Scalar:
            ndim = 0

            def __init__(self, value):
                self.value = value

            def item(self):
                return self.value

        class Vector(Scalar):
            ndim = 1

        observed = FrameState(Scalar(3), (Scalar(False), Scalar(True)))
        self.assertEqual(observed, FrameState(3, (0, 1)))
        self.assertTrue(all(type(bit) is int for bit in observed.availability))
        for invalid in (Scalar(True), Scalar(1.5), Vector(1), -1):
            with self.assertRaises(ValueError):
                FrameState(invalid, (1, 1))


if __name__ == '__main__':
    unittest.main()
