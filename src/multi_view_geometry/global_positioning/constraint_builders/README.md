# constraint_builders

## Overview

Implementations of `ConstraintBuilder`.

## Components

| Component | Description |
|---|---|
| [points.py](points.py) | `PointConstraintBuilder`: rays toward the points, GLOMAP's default |
| [cameras.py](cameras.py) | `CameraConstraintBuilder`: relative directions only, translation averaging |
| [points_and_cameras.py](points_and_cameras.py) | `PointAndCameraConstraintBuilder`: both, optionally balanced |
