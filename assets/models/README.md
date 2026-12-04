# Robot display models

## Inspection robot graduation design

`inspection-robot.glb` was converted from the user's `总装图.SLDASM` assembly through a monolithic STEP AP214 export with source appearances. It uses the same native OpenCascade and glTF Transform pipeline described below.

- File size: 10,387,656 bytes (approximately 10.4 MB / 9.9 MiB).
- 88 meshes, 278 scene nodes, and 469,702 unique mesh triangles.
- Bounds: approximately 0.421 × 0.843 × 0.358 m.
- Units: meters. A root node rotates the assembly 180 degrees around Z to align the source's negative-Y vertical direction with glTF's positive-Y up direction. The sensor head is above the articulated neck and base.
- glTF Validator: zero errors and zero warnings.
- Intended for interactive visualization; it does not encode joint motion or engineering constraints. The original SolidWorks assembly and component files are not published.

## Volleyball robot

`volleyball-robot.glb` is a web display mesh converted from the user's SolidWorks STEP AP214 assembly. Dimensions use meters and the scene uses glTF's Y-up convention.

## Conversion

- Native OpenCascade 8.0.1 through cadquery-ocp 8.0.1.1.0.
- Tessellation: 0.5 mm absolute linear deflection, 0.35 rad angular deflection.
- glTF Transform 4.5.1: weld, deduplication, pruning, bounded simplification, and quantization (14-bit position and 10-bit normal).
- Source part placement, assembly hierarchy, and base color retained. PBR roughness and metalness added for browser lighting.
- No Draco or external decoder is needed; the GLB uses `KHR_mesh_quantization`.

## Output

- File size: 12,451,748 bytes (approximately 12.5 MB / 11.9 MiB).
- 87 meshes, 496 scene nodes, and 513,404 unique mesh triangles.
- Bounds: approximately 0.610 × 0.493 × 0.837 m.
- glTF Validator: zero errors and zero warnings.

This mesh is intended for visualization. It is not an editable engineering STEP model, and small geometric details are approximated during tessellation and optimization.
