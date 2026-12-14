import hashlib, io, json, os, sys, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atk import assets as A  # noqa: E402

BUCKET = 'hf://buckets/someone/AnnotationToolkit_Assets'


def entry(path, data, group='lidar', **extra):
    return dict(path=path, group=group, size=len(data), sha256=hashlib.sha256(data).hexdigest(), **extra)


class FakeTransport:
    """A bucket in a folder; ``corrupt`` paths download with one byte changed; ``upstream`` is the fallback repo."""

    def __init__(self, folder: Path, corrupt=(), upstream=None):
        self.folder, self.corrupt, self.upstream, self.uploads = folder, set(corrupt), upstream or {}, []

    def bucket_download(self, uri, dest):
        src = self.folder / uri[len(BUCKET) + 1:]
        if not src.is_file():
            return False
        data = src.read_bytes()
        dest.write_bytes(data[:-1] + b'X' if uri[len(BUCKET) + 1:] in self.corrupt else data)
        return True

    def bucket_upload(self, src, uri):
        self.uploads.append(uri); dest = self.folder / uri[len(BUCKET) + 1:]
        dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(src.read_bytes()); return True

    def bucket_files(self, bucket):
        return {p.relative_to(self.folder).as_posix(): p.stat().st_size for p in self.folder.rglob('*') if p.is_file()}

    def repo_download(self, repo, file, revision, local_dir):
        if (repo, file) not in self.upstream:
            return None
        (local_dir / file).write_bytes(self.upstream[repo, file]); return local_dir / file


def quiet(fn, *args, **kw):
    out = io.StringIO()
    with redirect_stdout(out):
        return fn(*args, **kw), out.getvalue()


class AssetsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); base = Path(self.tmp.name)
        self.root, self.remote = base / 'assets', base / 'bucket'; self.root.mkdir(); self.remote.mkdir()
        self.a, self.b, self.c = b'weights-a' * 100, b'weights-b' * 50, b'big-camera-model'
        self.manifest = dict(version=1, bucket=BUCKET, assets=[
            entry('checkpoints/openpcdet/a.pth', self.a), entry('checkpoints/openpcdet/b.pth', self.b),
            entry('checkpoints/yolo/c.pt', self.c, group='camera', fallback=dict(type='hf', repo='up/c', file='c.pt'))])
        for path, data in (('checkpoints/openpcdet/a.pth', self.a), ('checkpoints/openpcdet/b.pth', self.b)):
            (self.remote / path).parent.mkdir(parents=True, exist_ok=True); (self.remote / path).write_bytes(data)
        env = mock.patch.dict(os.environ, {'ATK_ASSET_GROUPS': '', 'ATK_ASSET_BUCKET': '', 'ATK_ASSETS_ROOT': str(self.root)}); env.start(); self.addCleanup(env.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def test_select(self):
        m = self.manifest
        self.assertEqual([a['path'] for a in A.select(m)], ['checkpoints/openpcdet/a.pth', 'checkpoints/openpcdet/b.pth'])
        self.assertEqual(len(A.select(m, ['all'])), 3); self.assertEqual(len(A.select(m, default_all=True)), 3)
        self.assertEqual([a['group'] for a in A.select(m, ['camera'])], ['camera'])
        self.assertEqual(len(A.select(m, [], ['checkpoints\\openpcdet\\b.pth'])), 1)
        with mock.patch.dict(os.environ, {'ATK_ASSET_GROUPS': 'camera,lidar'}):
            self.assertEqual(len(A.select(m)), 3)
        with self.assertRaises(A.AssetError):
            A.select(m, ['nope'])
        with self.assertRaises(A.AssetError):
            A.select(m, [], ['checkpoints/x.pth'])

    def test_bucket_uri(self):
        self.assertEqual(A.bucket_uri(self.manifest), BUCKET)
        with mock.patch.dict(os.environ, {'ATK_ASSET_BUCKET': 'other/Bucket'}):
            self.assertEqual(A.bucket_uri(self.manifest), 'hf://buckets/other/Bucket')
        with self.assertRaises(A.AssetError):
            A.bucket_uri(dict(bucket='hf://buckets/<user>/AnnotationToolkit_Assets'))

    def test_pull_verifies_and_falls_back(self):
        fake = FakeTransport(self.remote, corrupt={'checkpoints/openpcdet/b.pth'}, upstream={('up/c', 'c.pt'): self.c})
        code, text = quiet(A.pull, self.manifest, self.manifest['assets'], fake, self.root)
        self.assertEqual(code, 1, text)
        self.assertEqual((self.root / 'checkpoints/openpcdet/a.pth').read_bytes(), self.a)
        self.assertFalse((self.root / 'checkpoints/openpcdet/b.pth').exists())  # corrupt download is never kept
        self.assertEqual(list(self.root.rglob('*.part')), [])
        self.assertEqual((self.root / 'checkpoints/yolo/c.pt').read_bytes(), self.c)  # not in the bucket: upstream
        self.assertIn('FAILED checkpoints/openpcdet/b.pth: sha256', text)
        fake.corrupt.clear()
        code, text = quiet(A.pull, self.manifest, self.manifest['assets'], fake, self.root)
        self.assertEqual(code, 0, text); self.assertIn('2 of 3 already present', text)
        self.assertEqual(quiet(A.verify, self.manifest, self.manifest['assets'], self.root)[0], 0)
        (self.root / 'checkpoints/openpcdet/a.pth').write_bytes(self.a[:-1] + b'?')
        code, text = quiet(A.verify, self.manifest, self.manifest['assets'], self.root)
        self.assertEqual(code, 1); self.assertIn('1 bad', text)

    def test_pull_without_bucket(self):
        self.manifest['bucket'] = 'hf://buckets/<user>/AnnotationToolkit_Assets'
        fake = FakeTransport(self.remote, upstream={('up/c', 'c.pt'): self.c})
        with self.assertRaises(A.AssetError):
            quiet(A.pull, self.manifest, self.manifest['assets'], fake, self.root)
        code, text = quiet(A.pull, self.manifest, A.select(self.manifest, ['camera']), fake, self.root)
        self.assertEqual(code, 0, text)

    def test_add_and_adopt(self):
        src = Path(self.tmp.name) / 'old'; (src / 'openpcdet').mkdir(parents=True)
        (src / 'openpcdet/a.pth').write_bytes(self.a); (src / 'notes.txt').write_text('x')
        (src / 'same_size.bin').write_bytes(b'z' * len(self.b))
        code, text = quiet(A.adopt, self.manifest, src, root=self.root)
        self.assertEqual((self.root / 'checkpoints/openpcdet/a.pth').read_bytes(), self.a)
        self.assertFalse((src / 'openpcdet/a.pth').exists()); self.assertIn('2 unknown', text)
        (src / 'openpcdet/a.pth').write_bytes(self.a)  # a second copy of something already adopted
        quiet(A.adopt, self.manifest, src, copy=True, root=self.root); self.assertTrue((src / 'openpcdet/a.pth').exists())
        quiet(A.adopt, self.manifest, src, root=self.root); self.assertFalse((src / 'openpcdet/a.pth').exists())
        new = Path(self.tmp.name) / 'new.pth'; new.write_bytes(b'new weights')
        _, text = quiet(A.add, self.manifest, new, 'pointnet', origin='trained', root=self.root)
        self.assertEqual((self.root / 'checkpoints/pointnet/new.pth').read_bytes(), b'new weights')
        self.assertEqual(self.manifest['assets'][-1]['origin'], 'trained')
        new.write_bytes(b'other weights')
        with self.assertRaises(A.AssetError):
            quiet(A.add, self.manifest, new, 'pointnet', root=self.root)
        with self.assertRaises(A.AssetError):
            quiet(A.add, self.manifest, new, 'pointnet', path='../outside.pth', root=self.root)
        path = Path(self.tmp.name) / 'manifest.json'; A.save_manifest(self.manifest, path)
        self.assertEqual([a['group'] for a in A.load_manifest(path)['assets']], ['camera', 'lidar', 'lidar', 'pointnet'])

    def test_push(self):
        (self.remote / 'checkpoints/openpcdet/b.pth').unlink()
        (self.root / 'checkpoints/openpcdet').mkdir(parents=True)
        (self.root / 'checkpoints/openpcdet/a.pth').write_bytes(self.a); (self.root / 'checkpoints/openpcdet/b.pth').write_bytes(self.b)
        fake = FakeTransport(self.remote)
        code, text = quiet(A.push, self.manifest, self.manifest['assets'], fake, yes=True, root=self.root)
        self.assertEqual(code, 1, text)  # c.pt is not downloaded
        self.assertEqual(fake.uploads, [f'{BUCKET}/checkpoints/openpcdet/b.pth']); self.assertIn('1 uploaded', text)
        (self.remote / 'checkpoints/openpcdet/a.pth').write_bytes(b'something else')
        code, text = quiet(A.push, self.manifest, A.select(self.manifest, ['lidar']), fake, yes=True, root=self.root)
        self.assertEqual(code, 1); self.assertIn('the bucket has a different file', text)
        code, text = quiet(A.push, self.manifest, A.select(self.manifest, ['lidar']), fake, yes=False, root=self.root,
                           ask=lambda _: 'n')
        self.assertEqual(code, 1)

    def test_manifest_validation(self):
        path = Path(self.tmp.name) / 'm.json'
        path.write_text(json.dumps(dict(assets=[entry('x', b'1'), entry('x', b'2')])))
        with self.assertRaises(A.AssetError):
            A.load_manifest(path)
        path.write_text(json.dumps(dict(assets=[entry('../x', b'1')])))
        with self.assertRaises(A.AssetError):
            A.load_manifest(path)


class RealManifestTest(unittest.TestCase):
    def test_repository_manifest_is_valid(self):
        m = A.load_manifest()
        self.assertEqual(sorted(A.groups(m)), ['camera', 'lidar', 'pointnet', 'wilddet3d'])
        self.assertTrue(all(len(a['sha256']) == 64 and a['size'] > 0 for a in m['assets']))


if __name__ == '__main__':
    unittest.main()
