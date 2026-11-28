import warnings
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("solo-tess")
except PackageNotFoundError:
    __version__ = "0.1.0"

__all__ = ["__version__"]

warnings.filterwarnings(
    "ignore",
    message="Warning: the tpfmodel submodule is not available",
    category=UserWarning,
)
