"""Inspect standalone setup without opening devices, calling models or connecting a robot.

python preflight.py
python preflight.py --rig-config measured_rig.json

Dependency checks find installed modules; the live check separately verifies that
their native libraries and physical devices actually work.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
REQUIRED = {'numpy': 'numpy', 'cv2': 'opencv-python',
            'sounddevice': 'sounddevice', 'pyorbbecsdk': 'pyorbbecsdk2==2.1.3'}


def inspect_setup(config_path=None, rig_path=None, *, available=None):
    available = available or (lambda name: importlib.util.find_spec(name) is not None)
    report = {'python': sys.executable, 'errors': [], 'warnings': [],
              'dependencies': {}, 'device_connections': 0, 'model_calls': 0,
              'robot_commands': 0, 'physical_accuracy_verified': False}
    for module, package in REQUIRED.items():
        try:
            found = bool(available(module))
        except (ImportError, ValueError, AttributeError):
            found = False
        report['dependencies'][package] = found
        if not found:
            report['errors'].append(f'Missing {package} in this Python environment.')
    # These helpers perform numerical geometry only and never open hardware.
    if not report['dependencies']['numpy']:
        return report
    try:
        import aim
        from rig_geometry import RigGeometry
        cfg = aim.load_config(config_path or HERE / 'arm_config.toml')
        rig = RigGeometry.load(rig_path) if rig_path else RigGeometry.from_legacy_config(cfg)
        report['array_origin_camera_mm'] = (rig.array_origin_camera_m * 1000).tolist()
        report['rig_mode'] = rig.mode
        report['array_mount'] = cfg['array'].get('mount', 'flat') if not rig_path else 'explicit transform'
        report['yaw_deg'] = cfg['array']['front_yaw_deg'] if not rig_path else None
        report['calibration'] = ('explicit rig; C calibration is disabled' if rig_path else
                                 'C calibration estimates yaw only, not position, tilt or roll')
        report['warnings'].append('Configured geometry is not a measurement of the mounted hardware. '
                                  'Check the offsets below after moving either sensor.')
        if cfg['safety']['live']:
            report['warnings'].append('arm_config.toml enables the separate arm follower. '
                                      'Standalone Studio and this check still send no robot commands.')
    except (Exception, SystemExit) as exc:
        report['errors'].append(f'Configuration: {exc}')
    return report


def render(report):
    lines = ['SoundScope standalone preflight', f"Python: {report['python']}",
             'No device connections, model calls or robot commands.']
    for package, found in report['dependencies'].items():
        lines.append(f"  {'FOUND' if found else 'MISSING'}: {package}")
    lines.append('FOUND means installed, not a successful hardware test. Viam SDK is optional for standalone.')
    offset = report.get('array_origin_camera_mm')
    if offset is not None:
        x, y, z = offset
        lines += [f"Rig: {report['rig_mode']}; array: {report['array_mount']}",
                  'CONFIGURED microphone centre relative to camera optical frame:',
                  f"  {abs(x):.1f} mm {'right' if x >= 0 else 'left'}, "
                  f"{abs(y):.1f} mm {'below' if y >= 0 else 'above'}, "
                  f"{abs(z):.1f} mm {'forward' if z >= 0 else 'behind'}.",
                  f"Calibration: {report['calibration']}."]
        if report.get('yaw_deg') is not None:
            lines.append(f"Configured array yaw: {report['yaw_deg']:+.2f} degrees.")
    lines.extend('CHECK: ' + warning for warning in report['warnings'])
    lines.extend('ERROR: ' + error for error in report['errors'])
    if not report['errors']:
        lines.append('Software/config checks passed. Physical fit and localization accuracy remain unverified.')
        lines.append('Next: close competing viewers, then run python live_check.py --seconds 30')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--rig-config', type=Path)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    report = inspect_setup(args.config, args.rig_config)
    print(json.dumps(report, indent=2) if args.json else render(report))
    return 1 if report['errors'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
