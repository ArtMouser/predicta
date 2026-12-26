# The model-to-data conversion algorithm (M2DC)

The sub-models predict a rectangular zone from a fixed list of inputs. An architect's building model has rooms of any
plan shape, several windows on one wall, balconies drawn as they are and neighboring buildings around it. M2DC turns
every room of such a model into the inputs of its sub-model, for every candidate design of an optimization and without
intervention. It is implemented in `python_backend/m2dc.py`.

This document gives the algorithm in brief. The full description is in the paper named in `README.md`, and the ten geometric
steps of the simplification were published with the preceding study:

> Verkhovskiy, A., Yezioro, A., Capeluto, I. G. (2023). Exploring cross-project building performance prediction:
> creation and implementation of a zone-based surrogate model for building performance optimization. Building Simulation
> Conference Proceedings, IBPSA, pp. 877–884. https://doi.org/10.26868/25222708.2023.1330

## Four stages

1. **Division into zones.** The building model is a Honeybee model: a set of rooms whose faces are typed as floor, wall
   or ceiling and carry a boundary condition. Every room is one thermal zone. For each room the algorithm reads the plan
   from the floor face, the height, the walls with their boundary conditions and apertures, and the floor area. A wall
   whose boundary condition is the outdoors is an exterior wall; a wall adjacent to another room or marked adiabatic is
   an interior wall.
2. **Simplification to a rectangle.** The plan of each zone is simplified to a rectangle with the Appendix Distribution
   method: the area of a part of the plan that does not fit into the rectangle is distributed along the wall that this
   part adjoins. The properties of the original walls, the windows and the adjacency to other rooms, are transferred to
   the four sides of the rectangle.
3. **Measurement of the inputs.** For each zone: the width, length, height and rotation of the rectangle and, for each
   of its four sides, the five descriptors of the zone model (`zone-model.md`).
4. **Selection of the sub-model** by the exterior sides of the zone, the insulation thickness and the glazing type
   (`sub-models.md`).

## The descriptors of a side

The window-to-wall ratio and the adiabatic share are read from the room itself. The shade size, the context-to-sky ratio
and the sky view are measured by casting rays from the center of every window, 0.01 m in front of the glass, and are
averaged per side with the window areas as weights.

| Descriptor | How it is measured on the building |
|---|---|
| Window-to-wall ratio | the glazed share of the exterior wall area assigned to the side; if the rectangle side at this ratio would hold less than the original glazing area, the original glazing area is kept |
| Adiabatic share | one minus the fraction of the side length that is covered by the projections of its exterior walls |
| Shade size | one vertical ray upward from the window center; a shade that the ray meets at height h, extending by l in front of the window, is projected to the ceiling level: l/h times the distance from the window center to the ceiling; of several shades the one with the largest value is taken |
| Context-to-sky ratio | three horizontal rays, along the window normal and at 15° to either side, each lifted until it clears every obstruction; the ratio is the sine of the mean of the three obstruction angles |
| Sky view | rays toward the 145 directions of the sky dome, computed as in the zone model (`zone-model.md`) |

What can obstruct a window differs between the three descriptors. The shade size sees the shading elements of the
building only. The context-to-sky ratio sees the surroundings supplied as context and the faces of every other room of
the building, on the same story and on the other stories. The sky view sees the shading elements, the context, the
room's own walls and every other room and story. The shading elements and the surroundings are therefore supplied to
the plugin separately from the rooms.

## What the conversion does not capture

Each side of a zone carries one value of each descriptor, so the surroundings of a room are described by one obstruction
height and one visible sky share per side. A narrow court and an open street can therefore give similar values. The
simplification of the plan is not exact either: the deviation of the simplified zone from the original room, measured by
simulation on the 31 rooms of the two test buildings, is in `results/zone_verification/`.
