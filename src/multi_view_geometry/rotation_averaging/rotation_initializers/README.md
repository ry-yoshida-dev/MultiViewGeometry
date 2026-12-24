# rotation_initializers

## Overview

Starts of the rotation averaging. Each fixes the smallest camera of every connected component to the identity and leaves cameras without measurements undetermined.

## Components

| Component | Description |
|---|---|
| [chordal.py](chordal.py) | `ChordalRotationInitializer`: least squares over all measurements in the chordal sense, projected onto rotations |
| [spanning_tree.py](spanning_tree.py) | `SpanningTreeRotationInitializer`: relative rotations chained along a maximum-weight spanning tree |
