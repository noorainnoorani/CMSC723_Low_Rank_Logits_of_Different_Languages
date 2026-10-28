"""Launcher control-flow regressions, with process/tmux commands simulated."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

FAKE_TOOLS = r'''
import json, os, pathlib, sys
p = pathlib.Path(os.environ['SCALE_LAUNCH_TEST_STATE'])
s = json.loads(p.read_text())
tool = pathlib.Path(sys.argv[0]).name
a = sys.argv[1:]
rc = 0
if tool == 'pgrep':
    if '-P' in a:
        rc = 1
    elif s.get('started') or s.get('existing_running'):
        print('4242')
    else:
        rc = 1
elif tool == 'readlink':
    print(os.environ['SCALE_LAUNCH_TEST_ROOT'])
elif tool == 'tmux':
    while a and a[0] in ('-L', '-f'):
        a = a[2:]
    cmd = a[0]
    s.setdefault('tmux_calls', []).append(a)
    if cmd == 'has-session':
        rc = 0 if s.get('has_session') else 1
    elif cmd == 'list-windows':
        print('gpu4')
    elif cmd == 'new-session':
        s['has_session'] = True
    elif cmd == 'respawn-pane':
        s['dead'] = False
    elif cmd == 'display-message':
        fmt = a[-1]
        if fmt == '#{pane_dead}':
            print('1' if s.get('dead') else '0')
        elif fmt == '#{pane_current_command}':
            print(s.get('pane_command', 'bash'))
        elif fmt == '#{pane_pid}':
            print('111')
    elif cmd == 'send-keys':
        if '-l' in a:
            s['submitted'] = a[-1]
        elif a[-1] == 'Enter' and s.get('submitted'):
            s['started'] = True
    elif cmd == 'capture-pane':
        print('mock pane output')
p.write_text(json.dumps(s))
sys.exit(rc)
'''


class LauncherTests(unittest.TestCase):
    def invoke(self, initial):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'scripts').mkdir()
            (root / '.venv/bin').mkdir(parents=True)
            (root / 'fake-bin').mkdir()
            shutil.copy(ROOT / 'scripts/start_scale_tmux.sh', root / 'scripts')
            py = root / '.venv/bin/python'
            py.write_text('#!/bin/sh\nexit 0\n')  # GPU preflight, not under test
            py.chmod(0o755)
            for name in ('tmux', 'pgrep', 'readlink'):
                path = root / 'fake-bin' / name
                path.write_text(f'#!{sys.executable}\n' + FAKE_TOOLS)
                path.chmod(0o755)
            state = root / 'state.json'
            state.write_text(json.dumps(initial))
            env = dict(os.environ, PATH=str(root / 'fake-bin') + os.pathsep + os.environ['PATH'],
                       SCALE_LAUNCH_TEST_STATE=str(state), SCALE_LAUNCH_TEST_ROOT=str(root))
            result = subprocess.run(['bash', str(root / 'scripts/start_scale_tmux.sh'), '4'],
                                    env=env, text=True, capture_output=True, timeout=15)
            return result, json.loads(state.read_text())

    def test_idle_existing_shell_gets_worker_command_and_pid_confirmation(self):
        result, state = self.invoke(dict(has_session=True))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Python worker started/resumed (PID 4242)', result.stdout)
        self.assertTrue(state['submitted'].startswith('exec /bin/bash '))
        self.assertTrue(state['submitted'].endswith('scale_tmux_worker.sh 4'))
        commands = [c[0] for c in state['tmux_calls']]
        self.assertEqual(commands.count('send-keys'), 2)
        self.assertNotIn('respawn-pane', commands)

    def test_existing_python_worker_is_not_started_twice(self):
        result, state = self.invoke(dict(has_session=True, existing_running=True))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Python worker is already running', result.stdout)
        self.assertNotIn('submitted', state)
        self.assertEqual(state.get('tmux_calls', []), [])

    def test_busy_nonworker_pane_is_left_untouched(self):
        result, state = self.invoke(dict(has_session=True, pane_command='vim'))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('left it untouched', result.stderr)
        self.assertNotIn('submitted', state)

    def test_new_session_gets_explicit_worker_command(self):
        result, state = self.invoke(dict(has_session=False))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(state['started'])
        self.assertIn('new-session', [c[0] for c in state['tmux_calls']])

    def test_dead_pane_is_respawned_then_started(self):
        result, state = self.invoke(dict(has_session=True, dead=True))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(state['started'])
        self.assertFalse(state['dead'])
        self.assertIn('respawn-pane', [c[0] for c in state['tmux_calls']])


if __name__ == '__main__':
    unittest.main()
