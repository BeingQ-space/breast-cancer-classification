import matplotlib
import pytest

matplotlib.use("Agg")  # plots must never open windows during tests


@pytest.fixture(autouse=True)
def _close_figures():
    import matplotlib.pyplot as plt

    yield
    plt.close("all")
