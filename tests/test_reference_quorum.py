import numpy as np
import pytest
from harmonifl import dq


def test_reference_never_weakens_minimum_group_size():
    for count in (0, 1, 2):
        x = {str(i): np.array([8, 1]) for i in range(count)}
        with pytest.raises(ValueError, match="min_k"):
            dq.network_reference(x, dict.fromkeys(x, "West"), min_k=3)
