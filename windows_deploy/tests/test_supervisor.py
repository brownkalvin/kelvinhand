import numpy as np
from kociemba.pykociemba.cubiecube import CubieCube
from run_real_solver import NORMALS, ROTATIONS, SOLVED, apply_move, cube_string, plan_reorientation


def test_bfs_raises_each_face():
    for face in NORMALS.values():
        result = np.asarray(face)
        for role in plan_reorientation(face):
            result = ROTATIONS[role] @ result
        assert tuple(result) == NORMALS["U"]


def test_symbolic_move_inverse():
    cube = CubieCube()
    for move in ("R", "U", "R'", "U'", "U", "R", "U'", "R'"):
        apply_move(cube, move)
    assert cube_string(cube) == SOLVED
