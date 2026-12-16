import numpy as np
import pytest
from vision.palm_xy_tracker import homography, project, synthetic_test


def test_homography_correspondences():
    pixels = [[12, 8], [200, 15], [172, 150], [25, 161]]
    palm = [[60, -20], [110, -20], [110, 20], [60, 20]]
    matrix = homography(pixels, palm)
    np.testing.assert_allclose(project(pixels, matrix), palm, atol=.01)
    with pytest.raises(ValueError):
        homography([[0, 0]] * 4, palm)


def test_synthetic_views():
    result = synthetic_test()
    print(result)
    assert len(result["errors_mm"]) == 3
