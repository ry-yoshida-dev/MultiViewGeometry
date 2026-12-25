# position_initializers

## Overview

Starts of the direction solver: positions of every node and the scale of every measurement.

## Components

| Component | Description |
|---|---|
| [linear.py](linear.py) | `LinearPositionInitializer`: the ShapeFit objective by L1-reweighted linear solves |
| [random.py](random.py) | `RandomPositionInitializer`: uniform positions in a cube, as in GLOMAP |
| [warm_start.py](warm_start.py) | `WarmStartPositionInitializer`: given camera centers, with the points where their rays meet |
