from pathlib import Path

import pytest
import scipy.io as sio

REFERENCE = Path(__file__).parent / "reference" / "matlab_reference.mat"


@pytest.fixture(scope="session")
def ref():
    """Outputs of the original MATLAB/MEX model (tools/make_matlab_reference.m)."""
    if not REFERENCE.exists():
        pytest.skip("MATLAB reference file not found")
    return sio.loadmat(str(REFERENCE), squeeze_me=True)
