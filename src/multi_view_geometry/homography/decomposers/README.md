# decomposers

## Overview

Splits of calibrated homographies into relative poses and plane normals, one class per `HomographyDecompositionMethod`.

## Components

| Component | Description |
|---|---|
| [faugeras.py](faugeras.py) | `FaugerasHomographyDecomposer`: closed forms in the singular value decomposition of the homography |
| [malis_vargas.py](malis_vargas.py) | `MalisVargasHomographyDecomposer`: analytic formulas from the minors of `H^T H - I` |
