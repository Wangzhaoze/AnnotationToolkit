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
    def test_compose_builds_the_deps_layer(self):
        compose = (docker.ROOT / 'docker-compose.yml').read_text(encoding='utf-8')
        self.assertIn('worker-deps:\n    image: ' + docker.DEPS_IMAGE, compose)
        self.assertIn('dockerfile: docker/worker-deps/Dockerfile', compose)
        self.assertIn('worker-deps: ${ATK_WORKER_DEPS:-docker-image://' + docker.PREBUILT_DEPS + '}', compose)
        self.assertIn('profiles: [deps]', compose)
        worker = (docker.ROOT / 'services/workers/base/Dockerfile').read_text(encoding='utf-8')
        self.assertIn('\nFROM worker-deps\n', worker)

    def test_deps_inputs_exist(self):
        import re
        text = (docker.ROOT / 'docker/worker-deps/Dockerfile').read_text(encoding='utf-8')
        sources = re.findall(r'^COPY\s+(\S+)\s+\S+\s*$', text, flags=re.M)
        self.assertEqual(len(sources), 3)
        self.assertTrue(all((docker.ROOT / s).is_file() for s in sources), sources)

    def test_retrying(self):
        calls = []
        def step():
            calls.append(1); return 0 if len(calls) == 3 else 1
        self.assertEqual(docker.retrying(step, 5, out=lambda *_: None), 0); self.assertEqual(len(calls), 3)
        calls.clear()
        self.assertEqual(docker.retrying(lambda: calls.append(1) or 2, 1, out=lambda *_: None), 2); self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()
