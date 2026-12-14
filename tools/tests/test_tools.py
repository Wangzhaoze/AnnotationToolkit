import sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atk import check, docker, env  # noqa: E402


class CheckTest(unittest.TestCase):
    def test_problems(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = {
                'services/api/app/main.py': b'print(1)\n',
                'docs/images/view.jpg': b'x' * 1000,
                'services/datasets/radelft/calibration/Scene6/cache/motion_samples.npz': b'npz',
                'assets/manifest.json': b'{}', 'assets/README.md': b'#', '.env.example': b'A=1\n',
                'assets/checkpoints/openpcdet/a.pth': b'w',
                'services/workers/base/vendor/openpcdet/pcdet/ops/x_cuda.so': b'elf',
                'model.safetensors': b'w', 'data/frames.npy': b'a',
                '.env': b'A=1', 'local/projects/p/project.json': b'{}', 'storage/app_state/x.json': b'{}',
                'big.json': b'0' * (check.MAX_BYTES + 1),
                'config.py': b'TOKEN = "hf_' + b'a' * 34 + b'"\n',
            }
            for rel, data in files.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True); (root / rel).write_bytes(data)
            found = '\n'.join(check.problems(list(files) + ['deleted.py'], root))
            for ok in ('main.py', 'view.jpg', 'motion_samples.npz', 'assets/manifest.json', 'assets/README.md', '.env.example'):
                self.assertNotIn(ok, found)
            for bad in ('a.pth', 'x_cuda.so', 'model.safetensors', 'frames.npy', '.env:', 'project.json', 'storage/app_state',
                        'big.json', 'config.py'):
                self.assertIn(bad, found)

    def test_repository_is_clean(self):
        self.assertEqual(check.problems(check.files()), [])


class EnvTest(unittest.TestCase):
    def test_write_and_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            example, path = Path(tmp) / '.env.example', Path(tmp) / '.env'
            example.write_text('# comment\nA=./x\nB=\n# C=commented\n')
            self.assertEqual(env.write_env({'B': 'D:/data', 'NEW': '1'}, path, example), ['B', 'NEW'])
            self.assertEqual(env.read_env(path), {'A': './x', 'B': 'D:/data', 'NEW': '1'})
            env.write_env({'A': '"quoted value"'}, path, example)  # updates the existing .env, keeps the rest
            self.assertEqual(env.read_env(path), {'A': 'quoted value', 'B': 'D:/data', 'NEW': '1'})
            self.assertTrue(path.read_text().startswith('# comment\n'))


class DockerTest(unittest.TestCase):
    def test_deps_inputs_exist_and_hash_is_stable(self):
        inputs = docker.deps_inputs()
        self.assertGreaterEqual(len(inputs), 4)
        self.assertTrue(all(p.is_file() for p in inputs), inputs)
        self.assertEqual(docker.deps_hash(), docker.deps_hash())
        self.assertEqual(len(docker.deps_hash()), 16)

    def test_deps_hash_ignores_comments(self):
        text = b'# syntax=docker/dockerfile:1\n# a comment\nFROM x\n  # indented\nRUN echo 1 # not a comment line\n'
        self.assertEqual(docker.COMMENT.sub(b'', text), b'# syntax=docker/dockerfile:1\nFROM x\nRUN echo 1 # not a comment line\n')


if __name__ == '__main__':
    unittest.main()
