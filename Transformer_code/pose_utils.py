
import functools

import numpy as np


def rotation_to_euler(M, cy_thresh=None, seq="zyx"):
    """3x3 rotation matrix -> [z, y, x] angles in radians."""
    if seq != "zyx":
        raise ValueError("only seq='zyx' is used")
    M = np.asarray(M)
    if cy_thresh is None:
        try:
            cy_thresh = np.finfo(M.dtype).eps * 4
        except ValueError:
            cy_thresh = np.finfo(float).eps * 4.0
    r11, r12, r13, r21, r22, r23, r31, r32, r33 = M.flat
    cy = np.sqrt(r33 * r33 + r23 * r23)
    if cy > cy_thresh:                  # standard case
        z = np.arctan2(-r12, r11)
        y = np.arctan2(r13, cy)
        x = np.arctan2(-r23, r33)
    else:                               # cos(y) close to zero: gimbal lock, set x = 0
        z = np.arctan2(r21, r22)
        y = np.arctan2(r13, cy)
        x = 0.0
    return [z, y, x]


def _wrap(a):
    """Wrap an angle into [-pi, pi)."""
    while a < -np.pi:
        a += 2 * np.pi
    while a > np.pi:
        a -= 2 * np.pi
    return a


def euler_to_rotation(z=0, y=0, x=0, isRadian=True, seq="zyx"):
    """[z, y, x] angles -> 3x3 rotation matrix R = Rx @ Ry @ Rz."""
    if seq != "zyx":
        raise ValueError("only seq='zyx' is used")
    if not isRadian:
        z, y, x = np.pi / 180.0 * z, np.pi / 180.0 * y, np.pi / 180.0 * x
    z, y, x = _wrap(z), _wrap(y), _wrap(x)
    assert -np.pi <= z < np.pi, f"Inappropriate z: {z}"
    assert -np.pi <= y < np.pi, f"Inappropriate y: {y}"
    assert -np.pi <= x < np.pi, f"Inappropriate x: {x}"
    Ms = []
    if z:
        c, s = np.cos(z), np.sin(z)
        Ms.append(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    if y:
        c, s = np.cos(y), np.sin(y)
        Ms.append(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]))
    if x:
        c, s = np.cos(x), np.sin(x)
        Ms.append(np.array([[1, 0, 0], [0, c, -s], [0, s, c]]))
    if Ms:
        return functools.reduce(np.dot, Ms[::-1])
    return np.eye(3)
