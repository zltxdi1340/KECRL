"""Current-pair prefix gate: strict model inputs, bounded unread RGB only."""
from __future__ import annotations

import numpy as np

CAMERAS = ['agentview_rgb', 'eye_in_hand_rgb']
POLICY = dict(reset='bitwise_exact', public_state_action_outcome='bitwise_exact',
    strict_RGB_frames='a-9..a_inclusive', bounded_RGB_frames='1..a-10_inclusive',
    maximum_absolute_channel_difference=1, maximum_differing_pixels_per_frame_per_camera=16,
    comparison='current_control_vs_candidate_only', warnings='all_changed_channel_coordinates_and_signed_delta')


def compare(reference, current, *, step, anchor):
    if type(step) is not int or type(anchor) is not int or not 10 <= anchor < 300 or not 0 <= step <= anchor:
        raise ValueError('invalid prefix gate frame')
    for key in ['joint_states', 'gripper_states', 'action']:
        a, b = reference[key], current[key]
        if a is None or b is None:
            if step != 0 or key != 'action' or a is not None or b is not None:
                raise ValueError('prefix action absent')
        elif a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
            raise ValueError('current pair public state/action differs')
    a, b = reference['outcome'], current['outcome']
    if (a is None) != (b is None) or (step == 0) != (a is None):
        raise ValueError('prefix outcome absent')
    if a is not None:
        if a.keys() != b.keys() or any(a[k] != b[k] for k in a) or np.float64(a['reward']).tobytes() != np.float64(b['reward']).tobytes():
            raise ValueError('current pair reward/done differs')
    strict = step == 0 or step >= anchor - 9
    record = dict(step=step, mode='strict' if strict else 'bounded_unread', cameras={})
    for key in CAMERAS:
        a, b = reference[key], current[key]
        if a.shape != (128, 128, 3) or b.shape != a.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
            raise ValueError('RGB schema differs')
        delta = b.astype(np.int16) - a.astype(np.int16)
        different = delta != 0
        coordinates = np.argwhere(different)
        pixels = int(np.any(different, axis=-1).sum())
        maximum = int(np.abs(delta).max())
        if (strict and maximum != 0) or maximum > 1 or pixels > 16:
            raise ValueError('current pair RGB exceeds segmented prefix gate')
        record['cameras'][key] = dict(maximum_absolute_channel_difference=maximum, differing_pixels=pixels,
            differing_channels=len(coordinates), coordinates=[[*map(int, xyz), int(delta[tuple(xyz)])] for xyz in coordinates])
    return record


def warning(record):
    return any(v['differing_pixels'] for v in record['cameras'].values())
