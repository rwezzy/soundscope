"""Preflight must describe configured geometry without touching sensors or networks."""
import copy
import unittest
from unittest import mock

import aim
import preflight


class Preflight(unittest.TestCase):
    def inspect(self, cfg):
        with mock.patch.object(aim, 'load_config', return_value=cfg), \
                mock.patch('socket.socket', side_effect=AssertionError('No network')):
            return preflight.inspect_setup(available=lambda name: True)

    def test_describes_above_camera_in_camera_coordinates(self):
        cfg = copy.deepcopy(aim.load_config())
        cfg['camera']['mount'] = 'base'
        cfg['camera']['base'].update(position_mm=[0, 0, 0], yaw_deg=0, pitch_deg=0)
        cfg['array'].update(position_mm=[12, -6, 128], mount='facing', front_yaw_deg=0)
        report = self.inspect(cfg)
        self.assertEqual(report['errors'], [])
        self.assertEqual(report['array_origin_camera_mm'], [6, -128, 12])
        self.assertIn('128.0 mm above', preflight.render(report))
        self.assertIn('6.0 mm right', preflight.render(report))
        self.assertFalse(report['physical_accuracy_verified'])
        self.assertEqual(report['model_calls'], 0)
        self.assertEqual(report['robot_commands'], 0)

    def test_wrong_environment_is_actionable_without_numpy_import(self):
        report = preflight.inspect_setup(available=lambda name: False)
        self.assertEqual(len(report['errors']), 4)
        self.assertNotIn('array_origin_camera_mm', report)
        text = preflight.render(report)
        self.assertIn('MISSING: numpy', text)
        self.assertNotIn('checks passed', text)

    def test_invalid_configuration_is_reported_not_accepted(self):
        cfg = copy.deepcopy(aim.load_config())
        cfg['array']['position_mm'] = [float('nan'), 0, 0]
        report = self.inspect(cfg)
        self.assertTrue(report['errors'])
        self.assertNotIn('checks passed', preflight.render(report))


if __name__ == '__main__':
    unittest.main()
