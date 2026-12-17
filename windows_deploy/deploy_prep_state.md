# Native Windows deployment

| Phase | Scope | Status | Files |
|---|---|---|---|
| 1 | Native environment | PASSED | config/hardware_config.yaml, requirements.txt, install_kociemba.py, win_env |
| 2 | NumPy policy | PASSED | policy/numpy_policy.py, tests/test_numpy_policy.py |
| 3 | Servo driver and SysID | PASSED | drivers/hand_driver.py, drivers/sysid_servos.py, tests/test_hand_driver.py |
| 4 | GAN BLE | PASSED | drivers/gan_i4_client.py, tests/test_gan_i4_client.py |
| 5 | Webcam | PASSED | vision/calibrate_webcam.py, vision/palm_xy_tracker.py, tests/test_vision.py |
| 6 | Supervisor | PASSED | project.py, run_real_solver.py, tests/test_supervisor.py, README_BRINGUP.md, verify_deploy.py |

Resume native PowerShell from `C:\kelvinhand_deploy`.

Next hardware command `.\win_env\Scripts\python.exe drivers/sysid_servos.py --scan`.

Physical hardware and the final Sprint 10 model files require Day-1 verification.

## Phase 1

Windows AMD64, Python 3.12.10. Imports verified. numpy 2.5.5, opencv-python 5.1.0.95, bleak 3.1.0, pyserial 3.5, kociemba 1.2.1, pyyaml 6.0.5, pytest 9.2.0. Kociemba uses its upstream pure-Python implementation because MSVC is unavailable.

## Phase 2

Actor mean 0.0469 ms
.
1 passed in 0.47s

## Phase 3

...                                                                      [100%]
3 passed in 1.29s
24 servo step measurements saved to C:\kelvinhand_deploy\logs\sysid_report.json
Maximum mock round trip 0.342 ms.

## Phase 4

....                                                                     [100%]
============================== warnings summary ===============================
tests/test_gan_i4_client.py::test_solved_facelet_frame
  C:\kelvinhand_deploy\win_env\Lib\site-packages\kociemba\__init__.py:21: SlowContextWarning: Native version of the package is not available. We have to fallback to pure-Python implementation of the algorithm, which is usually many times slower. If performance is important to you, check official project page for a native implementation: https://github.com/muodov/kociemba
    warnings.warn("Native version of the package is not available. "

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
4 passed, 1 warning in 1.23s

## Phase 5

{"errors_mm": [0.03374136158693301, 0.022241510478371276, 0.11729979357532738], "max_error_mm": 0.11729979357532738, "mean_processing_ms": 2.598033335784243}
..                                                                       [100%]
2 passed in 0.33s

## Phase 6

No module named 'kociemba.ckociembawrapper'
C:\kelvinhand_deploy\logs\real_solve_20261216_214118_393485.json
C:\kelvinhand_deploy\win_env\Lib\site-packages\kociemba\__init__.py:21: SlowContextWarning: Native version of the package is not available. We have to fallback to pure-Python implementation of the algorithm, which is usually many times slower. If performance is important to you, check official project page for a native implementation: https://github.com/muodov/kociemba
  warnings.warn("Native version of the package is not available. "
Mean period 50.001 ms, mean compute 0.496 ms, p95 jitter 0.447 ms, zero missed deadlines.
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0 -- C:\kelvinhand_deploy\win_env\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\kelvinhand_deploy
collecting ... collected 12 items

tests/test_gan_i4_client.py::test_frame_alignment_and_rezero PASSED      [  8%]
tests/test_gan_i4_client.py::test_mock_rate_and_event_queue PASSED       [ 16%]
tests/test_gan_i4_client.py::test_bcrypt_and_gen4 PASSED                 [ 25%]
tests/test_gan_i4_client.py::test_solved_facelet_frame PASSED            [ 33%]
tests/test_hand_driver.py::test_packet PASSED                            [ 41%]
tests/test_hand_driver.py::test_clamp_slew_and_stop PASSED               [ 50%]
tests/test_hand_driver.py::test_watchdog PASSED                          [ 58%]
tests/test_numpy_policy.py::test_policy PASSED                           [ 66%]
tests/test_supervisor.py::test_bfs_raises_each_face PASSED               [ 75%]
tests/test_supervisor.py::test_symbolic_move_inverse PASSED              [ 83%]
tests/test_vision.py::test_homography_correspondences PASSED             [ 91%]
tests/test_vision.py::test_synthetic_views PASSED                        [100%]

============================== warnings summary ===============================
win_env\Lib\site-packages\kociemba\__init__.py:21
  C:\kelvinhand_deploy\win_env\Lib\site-packages\kociemba\__init__.py:21: SlowContextWarning: Native version of the package is not available. We have to fallback to pure-Python implementation of the algorithm, which is usually many times slower. If performance is important to you, check official project page for a native implementation: https://github.com/muodov/kociemba
    warnings.warn("Native version of the package is not available. "

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================== 12 passed, 1 warning in 2.93s ========================

## Sprint 11 production-weight dry-run

Staged all three Sprint 11 actors and validation.json. Model SHA-256 digests match the export manifest. Configured max_recoveries = 3 for the Windows supervisor guards.

Native mock command: `.\win_env\Scripts\python.exe run_real_solver.py --mock --models models --scramble "R U R' U' F"`.

Telemetry: `logs/real_solve_20261217_000731_599559.json`. Solved with 0 missed deadlines, 1 recovery, and actor calls {'turn_u': 33, 'yaw': 33, 'roll': 42}. Mean period 50.002 ms and mean compute 0.311 ms. Native Windows pytest: 12 passed. Physical hardware verification is pending.
