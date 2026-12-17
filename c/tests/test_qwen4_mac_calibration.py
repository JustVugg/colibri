"""Profile reuse, invalidation and correctness gates without Metal hardware."""
import importlib.util
import plistlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if sys.platform == 'win32':
    raise unittest.SkipTest('macOS calibration uses POSIX file locking')

source = Path(__file__).resolve().parents[1]/'tools/qwen4_mac_calibrate.py'
spec = importlib.util.spec_from_file_location('qwen4_mac_calibrate', source)
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ('qwen38','config.json','tokenizer.json','test-00001-of-00002.gguf','test-00002-of-00002.gguf'):
            (self.root/name).touch()
        (self.root/'gguf.json').write_text('{"gguf":"test-00001-of-00002.gguf"}')
        self.args = SimpleNamespace(cache=self.root/'cache',engine=self.root/'qwen38',model=self.root,cap=22,refresh=False)

    def test_three_priorities(self):
        rows = [dict(mode=m, tok_s=s, joules_token=j)
                for m, s, j in [('standard',4,.3), ('balanced',5,.2), ('keepalive',6,.7)]]
        self.assertEqual(cal.select_mode(rows, 'energy'), 'balanced')
        self.assertEqual(cal.select_mode(rows, 'speed'), 'keepalive')
        rows[0]['joules_token'] = None
        self.assertEqual(cal.select_mode(rows, 'energy'), 'standard')
        self.assertEqual(cal.select_mode(rows, 'balanced'), 'balanced')
        self.assertEqual(cal.policy_env('balanced'), dict(Q38_METAL_KEEPALIVE_MS='0',
                         Q38_METAL_POLL_US='3000', Q38_METAL_POLL_STEP_US='25'))

    def test_device_model_and_cache_cap(self):
        def key(machine):
            with patch.object(cal.subprocess,'check_output',return_value=plistlib.dumps([{'IOPlatformUUID':machine}])):
                return cal.profile_key(self.args.engine,self.root,self.args.cap,{},'no-such-meter')
        a = key('mac-a')
        self.assertNotEqual(a,key('mac-b'))
        self.assertEqual(a,key('mac-a'))
        self.args.cap += 1
        self.assertNotEqual(a,key('mac-a'))
        self.args.cap -= 1
        (self.root/'test-00002-of-00002.gguf').write_bytes(b'another quantization')
        self.assertNotEqual(a,key('mac-a'))

    def test_cache_hit_and_failed_refresh(self):
        def fake(engine, model, cap, env, prompt, keep, tokens, meter):
            return dict(mode=keep,tok_s=7,joules_token=.4,output='same')
        with patch.object(cal,'profile_key',return_value='key'), patch.object(cal,'trial',side_effect=fake) as trial:
            initial = cal.calibrate(self.args,{},'macmon')
            self.assertEqual(initial,cal.calibrate(self.args,{},'macmon'))
            self.assertEqual(trial.call_count,18)
            self.args.refresh = True
            trial.side_effect = lambda *a: dict(fake(*a),output=str(a[5]))
            with self.assertRaises(RuntimeError):
                cal.calibrate(self.args,{},'macmon')
            self.args.refresh = False
            self.assertEqual(initial,cal.calibrate(self.args,{},'macmon'))


if __name__ == '__main__':
    unittest.main()
