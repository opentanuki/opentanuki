from typing import Final
import numpy as np
from ._leaders import Selection

class Kernel:
    selection: Final[Selection | None]
    map: Final[str]
    implementation: Final[str]
    algorithm: Final[str]
    circuit: Final[str]
    artifact: Final[str]
    update: Final[str]
    dtype: Final[np.dtype]
    def kernel_for(self, batch_size: int, /) -> str: ...
    def __call__(self, *inputs: np.ndarray, out: np.ndarray | None = ...) -> np.ndarray: ...
