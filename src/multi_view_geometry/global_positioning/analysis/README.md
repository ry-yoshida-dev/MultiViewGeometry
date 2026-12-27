# analysis

## Overview

What a solution determines: the spread of the directions at each node, the parallel rigid components, and the gauge of each component.

## Components

| Component | Description |
|---|---|
| [positions_assembler.py](positions_assembler.py) | `PositionsAssembler`: determination, components, and gauge of a solution |
| [direction_spread.py](direction_spread.py) | `DirectionSpread`: angular spread of the directions at each node |
| [rigid_component_finder.py](rigid_component_finder.py) | `RigidComponentFinder`: parallel rigid components of a solution, by local rules and then a pivoted Cholesky factorization of what they leave apart |
| [rigid_components.py](rigid_components.py) | `RigidComponents`: the component of each kept node, and whether the analysis was exact |
| [rigid_body_finder.py](rigid_body_finder.py) | `RigidBodyFinder`: rigid bodies by rules of at most four nodes: triangles, non-coplanar quadrilaterals, nodes fixed by two body nodes, bodies sharing two nodes |
| [rigid_bodies.py](rigid_bodies.py) | `RigidBodies`: nodes of each body, and the directions they cover |
| [rigid_body_grower.py](rigid_body_grower.py) | `RigidBodyGrower`: growth of one body by the nodes two of its nodes fix |
| [body_registry.py](body_registry.py) | `BodyRegistry`: bodies found so far, merged by union-find |
| [body_constraints.py](body_constraints.py) | `BodyConstraints`: the directions between bodies, in the bodies' translations and scales, with free points eliminated |
| [position_normalizer.py](position_normalizer.py) | `PositionNormalizer`: centroid and scale fixed per component |
