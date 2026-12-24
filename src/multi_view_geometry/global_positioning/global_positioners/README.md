# global_positioners

## Overview

The positioning methods behind `GlobalPositioningMethod`.

## Components

| Component | Description |
|---|---|
| [joint.py](joint.py) | `JointGlobalPositioner`: cameras and points together from the observation rays |
| [translation_averaging.py](translation_averaging.py) | `TranslationAveragingGlobalPositioner`: cameras from relative directions, then points by triangulation |
