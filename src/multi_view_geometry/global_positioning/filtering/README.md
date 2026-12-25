# filtering

## Overview

Rejection of inconsistent relative directions before positioning.

## Components

| Component | Description |
|---|---|
| [direction_outlier_filter.py](direction_outlier_filter.py) | `DirectionOutlierFilter`: 1DSfM's rejection of inconsistent directions by random 1D projections |
| [direction_ordering.py](direction_ordering.py) | `DirectionOrdering`: greedy or least absolute deviations order along each axis, with their measured trade-offs |
