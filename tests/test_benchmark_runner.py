import csv
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


RUNNER = Path(__file__).resolve().parents[1] / 'scripts' / '04_run_benchmarks.sh'
LEVELS = ('O0', 'O1', 'O2', 'O3')


@unittest.skipUnless(sys.platform.startswith('linux'), 'Benchmark runner requires GNU/Linux')
class BenchmarkRunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.binaries = self.root / 'binaries'
        self.binaries.mkdir()
        self.results = self.root / 'runtime_results.csv'
        (self.root / 'environment.txt').write_text(
            'compile_complete=1\nverify_output=1\nskip_invalid_output=1\n', encoding='utf-8'
        )
        (self.root / 'compile_results.csv').write_text(
            'program,opt_level,compile_time_s,code_size_bytes\n'
            + ''.join(f'{program},{level},1,100\n' for program in ('eligible', 'invalid') for level in LEVELS),
            encoding='utf-8',
        )
        (self.root / 'output_checks.csv').write_text(
            'program,opt_level,status,output_sha256\n'
            + ''.join(f'eligible,{level},pass,dummy\n' for level in LEVELS)
            + ''.join(f'invalid,{level},non_finite_output,\n' for level in LEVELS),
            encoding='utf-8',
        )
        for level in LEVELS:
            self.write_binary(level, "printf '0.001000\\n'\n")

    def write_binary(self, level, body):
        binary = self.binaries / f'eligible_{level}'
        binary.write_text('#!/bin/bash\n' + body, encoding='utf-8')
        binary.chmod(0o755)

    def run_benchmarks(self):
        return subprocess.run(
            ['bash', str(RUNNER)],
            env={**os.environ, 'BENCHMARK_OUTPUT_DIR': str(self.root), 'BENCHMARK_RUNS': '2'},
            text=True, capture_output=True, timeout=10,
        )

    def test_times_only_programs_that_passed_all_output_checks(self):
        run = self.run_benchmarks()
        self.assertEqual(run.returncode, 0, run.stderr)
        with self.results.open(newline='', encoding='utf-8') as stream:
            data = list(csv.DictReader(stream))
        self.assertEqual(len(data), 8)
        self.assertEqual({row['program'] for row in data}, {'eligible'})
        self.assertEqual({row['opt_level'] for row in data}, set(LEVELS))

    def test_failed_execution_is_not_recorded_as_a_timing(self):
        self.write_binary('O0', '''
printf '0.001000\n'
if [ -f "$0.warmed_up" ]; then
    exit 1
fi
touch "$0.warmed_up"
''')
        run = self.run_benchmarks()
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('failed or timed out on run 1', run.stderr)
        self.assertFalse(self.results.exists())


if __name__ == '__main__':
    unittest.main()
