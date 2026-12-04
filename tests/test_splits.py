import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from uuid import uuid4

from rgbd_miss.splits import audit_training, freeze_training, verify_frozen


class SplitExport(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.gettempdir()) / ('rgbd-miss-splits-' + uuid4().hex)
        self.root.mkdir()
        self.addCleanup(shutil.rmtree, self.root)
        self.conf = self.root / 'config.json'
        self.spec = {'datasets': {}}
        for ds, training, validation in [('depthtrack', ['private_b', 'private_a'], ['private_v']),
                                         ('rgbd1k', ['Cart/cart1'], ['Category/other'])]:
            settings = {'train_root': ds}
            self.spec['datasets'][ds] = settings
            for split, ids in [('train', training), ('validation', validation)]:
                name = f'{ds}-{split}.txt'
                (self.root / name).write_text('\n'.join(ids), encoding='utf-8')
                settings[split + '_list'] = name
                for sid in ids:
                    self._make_sequence(ds, sid, (self.root / ds), frames=3)
        self.save()

    def _make_sequence(self, ds, sid, base, frames):
        p = base / sid
        p.mkdir(parents=True)
        gt = 'groundtruth.txt' if ds == 'depthtrack' else 'groundtruth_rect.txt'
        (p / gt).write_text('1,1,10,10\n' * frames, encoding='utf-8')
        for folder, ext in [('color', '.jpg'), ('depth', '.png')]:
            (p / folder).mkdir()
            for i in range(1, min(frames, 3) + 1):
                (p / folder / f'{i:08}{ext}').write_bytes(f'{folder}-{sid}-{i}'.encode())

    def save(self):
        self.conf.write_text(json.dumps(self.spec), encoding='utf-8')

    def test_freeze_order_digests_groups_and_independent_paths(self):
        self.spec['group_file'] = 'recordings.csv'
        (self.root / 'recordings.csv').write_text(
            'dataset,sequence_id,group_id\ndepthtrack,private_b,recording-A\n', encoding='utf-8')
        self.save()
        dest = self.root / 'export'
        report = freeze_training(self.conf, dest)
        self.assertEqual(report['basename_collisions'][0]['status'], 'test_root_unconfigured')
        self.assertEqual((dest / 'depthtrack_train.txt').read_bytes(), b'private_b\nprivate_a\n')
        self.assertEqual((dest / 'rgbd1k_train.txt').read_bytes(), b'Cart/cart1\n')
        self.assertEqual(len(report['file_sha256']), 5)
        for name, digest in report['file_sha256'].items():
            self.assertEqual(hashlib.sha256((dest / name).read_bytes()).hexdigest(), digest)
        self.assertEqual(json.loads((dest / 'split_manifest.json').read_bytes()), report)
        self.assertNotIn(str(self.root), json.dumps(report))
        with self.assertRaises(FileExistsError):
            freeze_training(self.conf, dest)

    def test_review_test_alias_by_paired_content(self):
        base = self.root / 'rgbd1k-test'
        self.spec['datasets']['rgbd1k']['test_root'] = base.name
        self.save()
        self._make_sequence('rgbd1k', 'cart1', base, 500)
        self.assertEqual(audit_training(self.conf)['basename_collisions'][0]['status'], 'not_inspected')
        report = audit_training(self.conf, inspect_files=True)
        evidence = report['basename_collisions'][0]
        self.assertEqual(evidence['status'], 'sampled_pairs_differ')
        self.assertEqual([s['frame_index'] for s in evidence['samples']], [0, 1, 2])
        for file in ('color/00000002.jpg', 'depth/00000002.png'):
            (base / 'cart1' / file).write_bytes((self.root / 'rgbd1k/Cart/cart1' / file).read_bytes())
        with self.assertRaisesRegex(ValueError, 'Identical paired'):
            freeze_training(self.conf, self.root / 'failed')
        self.assertFalse((self.root / 'failed').exists())

    def test_verify_frozen_without_source_and_reject_tampering(self):
        dest = self.root / 'release'
        report = freeze_training(self.conf, dest)
        shutil.rmtree(self.root / 'depthtrack')
        shutil.rmtree(self.root / 'rgbd1k')
        checked = verify_frozen(dest)
        manifest = dest / 'split_manifest.json'
        pin = hashlib.sha256(manifest.read_bytes()).hexdigest()
        self.assertEqual(checked['split_manifest_sha256'], pin)
        self.assertEqual(set(checked['verified_files']), set(report['file_sha256']))
        ordered = dest / 'depthtrack_train.txt'
        original = ordered.read_bytes()
        ordered.write_bytes(b'private_a\nprivate_b\n')
        with self.assertRaisesRegex(ValueError, 'depthtrack_train.txt: SHA-256'):
            verify_frozen(dest)
        ordered.write_bytes(original)
        report['test_manifest_sha256']['rgbd1k'] = '0' * 64
        manifest.write_text(json.dumps(report), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'v4 test manifests'):
            verify_frozen(dest)
        with self.assertRaisesRegex(ValueError, 'manifest SHA-256'):
            verify_frozen(dest, expected_manifest_sha256=pin)

    def test_train_validation_alias(self):
        # No test sequence has this basename. Cross-validation aliases still need auditing.
        self._make_sequence('rgbd1k', 'Second/private_b', self.root / 'rgbd1k', 3)
        (self.root / 'rgbd1k-validation.txt').write_text('Second/private_b\n', encoding='utf-8')
        report = audit_training(self.conf, inspect_files=True)
        aliases = [a for a in report['basename_collisions']
                   if {s['split'] for s in a['sequences']} == {'train', 'validation'}]
        self.assertEqual([a['status'] for a in aliases], ['sampled_pairs_differ'])


if __name__ == '__main__':
    unittest.main()
