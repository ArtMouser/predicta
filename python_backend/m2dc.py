"""
M2DC - Model to Data Conversion
Converts Honeybee models to simplified data format for ML prediction
"""

from honeybee.model import Model
from honeybee.room import Room
from honeybee.face import Face
from ladybug_geometry.geometry3d import Face3D
from ladybug_geometry.geometry3d import Ray3D
from ladybug_geometry.geometry3d.pointvector import Vector3D
from ladybug_geometry.geometry3d.pointvector import Point3D
from ladybug_geometry.geometry3d.plane import Plane
from ladybug_geometry.geometry3d.line import LineSegment3D
from ladybug_geometry.geometry2d.line import LineSegment2D
from ladybug_geometry.geometry2d.pointvector import Point2D
from ladybug_geometry.geometry2d.pointvector import Vector2D
from ladybug_geometry.geometry2d.polygon import Polygon2D
from ladybug_geometry.geometry2d.ray import Ray2D
from ladybug_geometry.bounding import bounding_rectangle
from ladybug_geometry.intersection2d import intersect_line2d
from ladybug_geometry.intersection2d import intersect_line2d_infinite
from honeybee.boundarycondition import Ground, Outdoors, Surface
from honeybee_energy.boundarycondition import Adiabatic
from honeybee.facetype import Floor
from honeybee.facetype import Wall
from ladybug.viewsphere import view_sphere

import math

# Weighting factor for opaque wall contributions to shading metrics
# Apertures get 100% weight, opaque walls get 10% weight
OPAQUE_WALL_WEIGHT = 0.1


def reMap(value, maxInput, minInput, maxOutput, minOutput):
    value = maxInput if value > maxInput else value
    value = minInput if value < minInput else value
    inputSpan = maxInput - minInput
    outputSpan = maxOutput - minOutput
    scaledThrust = float(value - minInput) / float(inputSpan)
    return minOutput + (scaledThrust * outputSpan)


def polygon_offset(polygon, distance):
    pts = list(polygon.vertices)[::-1] if polygon.is_clockwise else list(polygon.vertices)
    new_pts = []
    for i in range(len(pts)):
        forward_vector = Vector2D(pts[(i+1)%len(pts)].x - pts[i].x, pts[(i+1)%len(pts)].y - pts[i].y)
        rot_angle = (forward_vector.angle_counterclockwise(Vector2D(pts[i-1].x - pts[i].x, pts[i-1].y - pts[i].y)))/2
        move_vector = forward_vector.rotate(rot_angle)
        move_vector = Vector2D((move_vector.x / move_vector.magnitude) * distance, (move_vector.y / move_vector.magnitude) * distance)
        new_pts.append(pts[i].move(move_vector))
    new_pts = new_pts[::-1] if polygon.is_clockwise else new_pts
    return Polygon2D(new_pts)


def count_adiabatic_part(walls, boundary_line):
    tolerance = 0.001
    boundary_start_point = boundary_line.p1
    full_length = boundary_line.length
    outdoor_range = []
    final_ranges = []
    for wall in walls:
        if not (isinstance(wall["geometry"].boundary_condition, Adiabatic) or isinstance(wall["geometry"].boundary_condition, Surface)):
            points_on_boundary = [boundary_line.closest_point(p) for p in wall["base_vertices"]]
            relative_position = sorted([round(boundary_start_point.distance_to_point(p) / full_length, 6) for p in points_on_boundary])
            if (relative_position[0] < tolerance and relative_position[1] < tolerance) or (relative_position[0] > 1 - tolerance and relative_position[1] > 1 - tolerance): continue
            outdoor_range.append(relative_position)
    if len(outdoor_range) == 0: return 1
    if len(outdoor_range) == 1: return 1 - (outdoor_range[0][1] - outdoor_range[0][0])
    outdoor_range.sort(key = lambda a: a[0])
    for range in outdoor_range:
        if len(final_ranges) == 0 or final_ranges[-1][1] + tolerance < range[0]:
            final_ranges.append(range)
        else: final_ranges[-1][1] = max(final_ranges[-1][1], range[1])
    return 1 - sum([range[1] - range[0] for range in final_ranges])


def count_wwr(walls, boundary_wall, room_height):
    apertures_area = 0
    walls_area = 0
    for wall in walls:
        if isinstance(wall["geometry"].boundary_condition, Outdoors):
            apertures_area += wall["geometry"].aperture_area * wall["coefficient"]
            walls_area += wall["geometry"].area * wall["coefficient"]
    if apertures_area == 0 and walls_area == 0: return 0
    else: 
        wwr = apertures_area / walls_area
        boundary_wall_area = boundary_wall["base_line"].length * (1 - boundary_wall["adiabatic"]) * room_height
        if boundary_wall_area * wwr >= apertures_area: return wwr
        elif apertures_area >= boundary_wall_area: return 0.999
        else: return apertures_area / boundary_wall_area


def count_shade_size(aperture, shades, room_max):
    offset_dist = 0.01
    study_point = aperture.center
    to_ceiling = room_max - study_point.z
    normal = aperture.normal
    study_point = study_point.move(normal * offset_dist)
    ray_z = Ray3D(study_point, Vector3D(0,0,1))
    h = []
    l = []
    for shade in shades:
        intersection = shade.intersect_line_ray(ray_z)
        if intersection:
            h.append(intersection.distance_to_point(study_point))
            shade_boundary = shade.boundary_segments
            l_temp = []
            for line in shade_boundary:
                line = LineSegment2D(Point2D(line.p.x, line.p.y), Vector2D(line.v.x, line.v.y))
                l_int = line.intersect_line_ray(Ray2D(Point2D(intersection.x, intersection.y), Vector2D(normal.x, normal.y)))
                if l_int: l_temp.append(l_int.distance_to_point(intersection))
            l_temp.sort()   # 1.0.14: was `l_temp.sort` (no call): take the farthest boundary crossing, as intended
            l.append(l_temp[-1])
    if h:
        l_fin = []
        for i in range(len(h)):
            l_fin.append(math.tan(math.atan(l[i]/h[i]))*to_ceiling)
        l_fin.sort()    # 1.0.14: was `l_fin.sort` (no call): take the largest equivalent overhang = the nearest shade, as intended
        return l_fin[-1] + offset_dist
    else: return 0


def _context_intersections_legacy_unbounded(study_point, orig_ray, angle, context):
    ray = orig_ray.rotate(orig_ray.rotate_xy(math.radians(-90), study_point).v, angle + 0.05, study_point)
    r_l = []
    r_h = []
    for con in context:
        intersection = con.intersect_line_ray(ray)
        if intersection:
            h = con.max.z - study_point.z
            r_h.append(h)
            r_l.append(Point3D(intersection.x, intersection.y, intersection.z - h).distance_to_point(study_point))
    if r_l:
        r_angle = []
        for i in range(len(r_l)):
            r_angle.append(math.atan(r_h[i]/r_l[i]))
        r_angle.sort
        next_angle = _context_intersections_legacy_unbounded(study_point, orig_ray, r_angle[-1], context)
        if next_angle: return next_angle
        else: return r_angle[-1]
    else: return None



# =====================================================================================================================
# Self-shading fix (2026-10-09, thesis review `Thesis/05_reviews/predicta-fix/`)
#
#   * SELF_SHADING: every face of every room of the Honeybee model (walls, roofs, floors, attached shades) acts as an
#     obstruction for the sky-view and CSR descriptors of every room, in addition to the component's Shades and Context
#     inputs and the room's own walls (the only obstructions before the fix, lines `all_shades` below).
#   * The obstruction geometry is triangulated and indexed ONCE per process_model call (ObstructionIndex); per study
#     point only the triangles that can be hit are tested: exact culls (whole triangle below the study point, since every
#     test ray points upward; for the CSR rays also: all vertices behind or in the study plane) and an optional distance cutoff
#     (CONTEXT_CUTOFF_M; default 0 = disabled, every face is tested; 45 m would equal the training generator's dome radius).
#   * Ray tests are vectorised (Moller-Trumbore, numpy) instead of one ladybug intersection per face and ray.
#   * context_intersections (CSR) is replaced by a bounded search: it recursed to a fixed point for near/tall
#     obstructions and never returned (RecursionError). The new search raises the ray in 0.05 rad steps until it is
#     clear and refines the clear elevation by bisection to CSR_ANGLE_TOL. The unbounded original is kept as
#     _context_intersections_legacy_unbounded for the regression test only.
#   Switches: SELF_SHADING, CONTEXT_CUTOFF_M, FAST_RAYS, CSR_OWN_WALLS as `KEY=value` lines in %APPDATA%\\Predicta\\config.txt
#   or as environment variables PREDICTA_<KEY> (environment wins); defaults 1 / 0 / 1 / 1.
# =====================================================================================================================
import os
import numpy as np


def _setting(key, default):
    """Fix switches: environment variable PREDICTA_<KEY> overrides a `<KEY>=<value>` line in
    %APPDATA%\\Predicta\\config.txt (the plugin's own configuration file; lines starting with # are comments),
    which overrides the default. Read once at import."""
    env = os.environ.get("PREDICTA_" + key)
    if env is not None:
        return env.strip()
    try:
        cfg = os.path.join(os.environ.get("APPDATA", ""), "Predicta", "config.txt")
        if os.path.isfile(cfg):
            for line in open(cfg, encoding="utf-8", errors="replace"):
                line = line.strip()
                if line.startswith(key + "="):
                    return line[len(key) + 1:].strip()
    except Exception:
        pass
    return default


SELF_SHADING = _setting("SELF_SHADING", "1") != "0"          # other rooms/storeys of the model act as obstructions
CONTEXT_CUTOFF_M = float(_setting("CONTEXT_CUTOFF_M", "0"))  # metres; 0 = no cutoff (every face is tested)
USE_FAST_RAYS = _setting("FAST_RAYS", "1") != "0"            # vectorised ray tests; 0 = original ladybug loops (slow)
CSR_OWN_WALLS = _setting("CSR_OWN_WALLS", "1") != "0"        # CSR counts the room's own faces too (re-entrant own geometry)
SKY_BACKWARD = _setting("SKY_BACKWARD", "exact")           # "exact": backward dome directions tested against the room's own walls (original
                                                             # definition: grazing rays that miss the wall count as sky); "drop": backward directions
                                                             # counted as blocked without a test (faster, approximate)
CSR_ANGLE_TOL = 1e-3      # rad; bisection tolerance of the clear elevation in count_csr
CSR_STEP = 0.05           # rad; coarse step of the clear-elevation search (the original raised the ray by 0.05 too)
PLANE_TOL = 0.01          # m = model tolerance = sky-view offset: a face whose vertices are all within PLANE_TOL of the study plane
                          # (behind it or in it) cannot be hit by a ray leaving the plane; also the minimum hit distance of the CSR rays
                          # (they start on the opening itself; the opening's own wall, mm-rounded, must not count as an obstruction)
RAY_EPS = 1e-6            # m; minimum ray parameter of an accepted hit


class ObstructionIndex(object):
    """Triangulated obstruction set of one solve, with per-triangle bounding boxes for culling.

    owner: -1 component shades, -2 component context, >= 0 index of the room the face belongs to.
    kind: 0 shade input, 1 context input, 2 room face, 3 room-attached shade.
    """

    def __init__(self, model, shades_geom, context_geom, self_shading=None):
        self.self_shading = SELF_SHADING if self_shading is None else self_shading
        tri, owner, kind, faces = [], [], [], []

        def add(face3d, own, knd):
            try:
                mesh = face3d.triangulated_mesh3d
            except Exception:
                mesh = None
            if mesh is None or len(mesh.faces) == 0:
                return
            V = mesh.vertices
            for f in mesh.faces:
                idx = list(f)
                polys = [idx] if len(idx) == 3 else [[idx[0], idx[1], idx[2]], [idx[0], idx[2], idx[3]]]
                for t in polys:
                    tri.append([(V[i].x, V[i].y, V[i].z) for i in t]); owner.append(own); kind.append(knd)
            faces.append((face3d, own, knd))

        for g in shades_geom:
            add(g, -1, 0)
        for g in context_geom:
            add(g, -2, 1)
        if model is not None:                      # rooms are always indexed; self_shading only widens the queries
            for ri, room in enumerate(model.rooms):
                for face in room.faces:
                    add(face.geometry, ri, 2 if isinstance(face.type, Wall) else 4)   # 4 = roof/floor of a room
                for sh in room.outdoor_shades:
                    add(sh.geometry, ri, 3)
        self.n_rooms = len(model.rooms) if model is not None else 0
        self.faces = faces
        if tri:
            T = np.asarray(tri, dtype=np.float64)
        else:
            T = np.zeros((0, 3, 3))
        self.tri = T; self.owner = np.asarray(owner, dtype=np.int64); self.kind = np.asarray(kind, dtype=np.int64)
        self.A = T[:, 0, :]; self.E1 = T[:, 1, :] - T[:, 0, :]; self.E2 = T[:, 2, :] - T[:, 0, :]
        self.bmin = T.min(axis=1) if len(T) else np.zeros((0, 3)); self.bmax = T.max(axis=1) if len(T) else np.zeros((0, 3))
        self.stats = {"triangles": int(len(T)), "faces": len(faces), "rooms": self.n_rooms}
        self.last_candidates = []
        self.current_room = None        # set per room by process_model (owner id of the room being processed)
        self.csr_exclude_owner = None   # set per room by process_model: owner id whose faces CSR must ignore

    def allowed(self, mode):
        """Which triangles a descriptor may see, reproducing the original obstruction lists and adding the other
        rooms when self_shading: sky view = Shades + Context + own WALLS (+ other rooms' faces and attached shades);
        CSR = Context (+ other rooms' faces/attached shades; + own faces only with CSR_OWN_WALLS)."""
        cur = self.current_room
        others = (self.owner >= 0) & (self.owner != cur) if cur is not None else (self.owner >= 0)
        if mode == "sky":
            own = (self.owner == cur) & (self.kind == 2) if cur is not None else np.zeros(len(self.owner), dtype=bool)
            m = (self.owner == -1) | (self.owner == -2) | own
        else:
            own = (self.owner == cur) if (cur is not None and CSR_OWN_WALLS) else np.zeros(len(self.owner), dtype=bool)
            m = (self.owner == -2) | own
        if self.self_shading:
            m = m | others
        return m

    def candidates(self, origin, normal, cutoff=None, exclude_owner=None, front_cull=True, mode="sky"):
        """Boolean mask of triangles that can be hit by an upward test ray from `origin`.
        Exact culls: (b) max z of the triangle <= origin z (all test rays have a positive z component); (a) only with
        front_cull (CSR rays, which point into the half space of `normal`): all vertices at signed distance <= PLANE_TOL
        from the study plane. Approximate cull: (c) bounding box farther than `cutoff` from the origin
        (CONTEXT_CUTOFF_M; disabled when <= 0)."""
        if len(self.tri) == 0:
            return np.zeros(0, dtype=bool)
        o = np.asarray([origin.x, origin.y, origin.z]); n = np.asarray([normal.x, normal.y, normal.z])
        above = self.bmax[:, 2] > o[2]               # (b) exact: every test ray has a positive z component
        mask = above & self.allowed(mode)
        d = (self.tri - o) @ n                       # signed distance of each vertex to the study plane
        self._front = d.max(axis=1) > PLANE_TOL      # faces with a vertex in front of the study plane
        if front_cull:                               # (a) exact only when every test ray points into the half space of `normal` (CSR rays)
            mask &= self._front
        if exclude_owner is not None:
            mask &= self.owner != exclude_owner
        cutoff = CONTEXT_CUTOFF_M if cutoff is None else cutoff
        if cutoff and cutoff > 0:
            gap = np.maximum(self.bmin - o, 0) + np.maximum(o - self.bmax, 0)   # per-axis distance to the box
            mask &= (gap * gap).sum(axis=1) <= cutoff * cutoff                    # (c)
        self.last_candidates.append(int(mask.sum()))
        return mask

    def hit_any(self, origin, dirs, mask, t_min=RAY_EPS):
        """For each direction (n x 3) whether a ray from origin hits any triangle of `mask` at t > t_min."""
        dirs = np.asarray(dirs, dtype=np.float64)
        res = np.zeros(len(dirs), dtype=bool)
        if not mask.any() or len(dirs) == 0:
            return res
        a, e1, e2 = self.A[mask], self.E1[mask], self.E2[mask]
        o = np.asarray([origin.x, origin.y, origin.z])
        tvec = o - a
        q = np.cross(tvec, e1)
        t_num = np.einsum("ij,ij->i", e2, q)
        chunk = max(1, int(2e6 // max(1, len(a))))
        for i0 in range(0, len(dirs), chunk):
            d = dirs[i0:i0 + chunk]
            p = np.cross(d[:, None, :], e2[None, :, :])
            det = np.einsum("ij,kij->ki", e1, p)
            ok = np.abs(det) > 1e-12
            inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
            u = np.einsum("ij,kij->ki", tvec, p) * inv
            v = np.einsum("kj,ij->ki", d, q) * inv
            t = t_num[None, :] * inv
            h = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9) & (t > t_min)
            res[i0:i0 + chunk] = h.any(axis=1)
        return res


def _unit(v):
    return np.asarray([v.x, v.y, v.z], dtype=np.float64)


def calculate_sky_view_fast(aperture, index):
    """Same quantity as calculate_sky_view (145 dome patches, cosine weighting, offset 0.01 m along the normal;
    see NOTE on the original's semantics), computed against the ObstructionIndex with culling and vectorised ray
    tests."""
    resolution = 1
    offset_dist = 0.01
    normal = aperture.normal
    study_point = aperture.center.move(normal * offset_dist)
    patch_mesh, view_vecs = view_sphere.dome_patches(resolution)
    patch_wghts = view_sphere.dome_patch_weights(resolution)
    V = np.asarray([[v.x, v.y, v.z] for v in view_vecs])
    # NOTE (semantics of the original, reproduced on purpose): the original's "front hemisphere" filter compares
    # vec.angle(normal) -- radians -- with 90, which is always true, so ALL 145 upward dome directions are cast; the
    # directions pointing behind the study plane are blocked by the room's own wall (it is in the obstruction list),
    # which is why the result lies in 0..~50 and is remapped 0-50 -> 0-100 by side_sky_view. The training generator
    # (model_gen_function_EUI_TA.py) contains the same code, so the trained models expect this quantity. Hence no
    # front cull here (faces behind the plane can be hit by the backward directions) and weights aligned 1:1.
    mask = index.candidates(study_point, normal, front_cull=False, mode="sky")
    n = _unit(normal)
    # stage 1: the room's own walls (they block almost every backward direction); stage 2: the remaining forward
    # directions can only hit faces with a vertex in front of the plane (exact), the remaining backward directions
    # (escaped beside the wall) are tested against everything. Same hit set as a single pass, far fewer tests.
    if SKY_BACKWARD == "drop":
        # approximate: every backward direction counted as blocked (no test); forward directions vs front faces only
        hit = V @ n < 0
        fwd = ~hit
        hit[fwd] = index.hit_any(study_point, V[fwd], mask & index._front)
    else:
        own = mask & (index.owner == index.current_room) if index.current_room is not None else np.zeros(len(mask), dtype=bool)
        hit = index.hit_any(study_point, V, own)
        rest = mask & ~own
        fwd = (V @ n >= 0) & ~hit
        bwd = (V @ n < 0) & ~hit
        if fwd.any():
            hit[fwd] = index.hit_any(study_point, V[fwd], rest & index._front)
        if bwd.any():
            hit[bwd] = index.hit_any(study_point, V[bwd], rest)
    ang = np.arccos(np.clip(V[:, 2], -1, 1))
    w = np.asarray(patch_wghts)
    weight_result = float(((~hit) * 2.0 * np.cos(ang) * w).sum())
    return weight_result * 100 / len(view_vecs)


def _clear_elevation(study_point, ray_dir, is_blocked):
    """Smallest elevation (rad) at which the ray from study_point along the horizontal direction ray_dir, raised about
    the horizontal axis perpendicular to it, is not obstructed; None if the first test (CSR_STEP) is already clear.
    Coarse scan in CSR_STEP steps up to pi/2, then bisection to CSR_ANGLE_TOL. Bounded: at most 32 + 12 tests."""
    def raised(angle):   # as in the original: rotate about the horizontal axis perpendicular to the ray
        axis = ray_dir.rotate_xy(math.radians(-90), study_point).v
        return ray_dir.rotate(axis, angle, study_point)
    angle = CSR_STEP
    if not is_blocked(raised(angle)):
        return None
    lo = angle
    hi = None
    while angle < math.pi / 2:
        angle = min(angle + CSR_STEP, math.pi / 2)
        if not is_blocked(raised(angle)):
            hi = angle
            break
        lo = angle
    if hi is None:
        return math.pi / 2
    while hi - lo > CSR_ANGLE_TOL:
        mid = 0.5 * (lo + hi)
        if is_blocked(raised(mid)):
            lo = mid
        else:
            hi = mid
    return hi


def context_intersections(study_point, orig_ray, angle, context, plane_normal=None):
    """Terminating replacement of the original recursive search (kept name and call signature; `angle` is the
    starting elevation, 0 in count_csr). Returns the clear elevation in rad, or None when nothing obstructs the ray
    raised by CSR_STEP. Works on a list of Face3D (legacy ladybug intersection) or on an ObstructionIndex."""
    if isinstance(context, ObstructionIndex):
        # cull with the OPENING's plane (plane_normal), not the ray direction; ignore hits closer than PLANE_TOL
        # (the study point lies on the opening itself; its own mm-rounded wall must not count)
        mask = context.candidates(study_point, plane_normal if plane_normal is not None else orig_ray.v, exclude_owner=context.csr_exclude_owner, mode="csr")
        def blocked(ray):
            return bool(context.hit_any(study_point, _unit(ray.v)[None, :], mask, t_min=PLANE_TOL)[0])
    else:
        def blocked(ray):
            for con in context:
                pt = con.intersect_line_ray(ray)
                if pt and pt.distance_to_point(study_point) > PLANE_TOL:   # ignore hits on the opening itself (own coplanar wall)
                    return True
            return False
    base = Ray3D(study_point, orig_ray.v)
    res = _clear_elevation(study_point, base, blocked)
    if res is None:
        return None
    return max(res, angle)


def count_csr_fast(aperture, index):
    """count_csr against the ObstructionIndex (same three rays at -15/0/+15 deg, same sin() mapping)."""
    study_point = aperture.center
    normal = aperture.normal
    study_angles = [-15, 0, 15]
    study_rays = [Ray3D(study_point, normal).rotate_xy(math.radians(a), study_point) for a in study_angles]
    angles = []
    for ray in study_rays:
        a = context_intersections(study_point, ray, 0, index, plane_normal=normal)
        if a:
            angles.append(a)
    if angles:
        angle = sum(angles) / len(study_angles)
        return 1 - ((((4 * math.pi) / 2) - (2 * math.pi * math.sin(angle))) / ((4 * math.pi) / 2))
    return 0


def _side_descriptor_fast(walls, index, per_geometry):
    """Shared aggregation of side_csr / side_sky_view (apertures 100 %, opaque wall OPAQUE_WALL_WEIGHT, wall
    coefficients) for the fast per-geometry functions."""
    vals = []; wall_effective_area = []; wall_coefficient = []
    for wall in walls:
        if not isinstance(wall["geometry"].boundary_condition, Outdoors):
            continue
        studied = []; areas = []
        if wall["geometry"].apertures:
            for aperture in wall["geometry"].apertures:
                studied.append(per_geometry(aperture)); areas.append(aperture.area * 1.0)
        aperture_area = sum([ap.area for ap in wall["geometry"].apertures]) if wall["geometry"].apertures else 0
        opaque_area = wall["geometry"].area - aperture_area
        if opaque_area > 0:
            studied.append(per_geometry(wall["geometry"])); areas.append(opaque_area * OPAQUE_WALL_WEIGHT)
        total = sum(areas)
        if total > 0:
            vals.append(sum([studied[i] * (areas[i] / total) for i in range(len(studied))]))
            wall_effective_area.append(total); wall_coefficient.append(wall["coefficient"])
    if not vals:
        return 0
    shares = [wall_coefficient[i] * wall_effective_area[i] for i in range(len(wall_coefficient))]
    return sum([vals[i] * (shares[i] / sum(shares)) for i in range(len(vals))])


def _side_csr_fast(walls, index):
    return _side_descriptor_fast(walls, index, lambda g: count_csr_fast(g, index))


def _side_sky_view_fast(walls, index):
    return _side_descriptor_fast(walls, index, lambda g: reMap(calculate_sky_view_fast(g, index), 50, 0, 100, 0))
# ===================================================== end of fix block ==============================================


def count_csr(aperture, context):
    scaled_context = []
    for con in context: scaled_context.append(con.scale(1.001, con.center))
    study_point = aperture.center
    normal = aperture.normal
    study_angles = [-15, 0, 15]
    study_rays = [Ray3D(study_point, normal).rotate_xy(math.radians(angle), study_point) for angle in study_angles]
    angles = []
    for ray in study_rays:
        angle = context_intersections(study_point, ray, 0, scaled_context)
        if angle:
            angles.append(angle)
    if angles:
        angle = sum(angles)/len(study_angles)
        return 1 - ((((4 * math.pi) / 2) - (2 * math.pi * math.sin(angle))) / ((4 * math.pi) / 2))
    else: return 0


def side_shade_size(walls, shades, room_max):
    shade_size = []
    wall_effective_area = []
    wall_coefficient = []
    for wall in walls:
        if not isinstance(wall["geometry"].boundary_condition, Outdoors):
            continue
        
        studied_shade_sizes = []
        studied_effective_areas = []
        
        # Process each aperture separately (100% contribution)
        if wall["geometry"].apertures:
            for aperture in wall["geometry"].apertures:
                aperture_shade = count_shade_size(aperture, shades, room_max)
                studied_shade_sizes.append(aperture_shade)
                studied_effective_areas.append(aperture.area * 1.0)
        
        # Process opaque wall area (10% contribution)
        aperture_area = sum([ap.area for ap in wall["geometry"].apertures]) if wall["geometry"].apertures else 0
        opaque_area = wall["geometry"].area - aperture_area
        
        if opaque_area > 0:
            wall_shade = count_shade_size(wall["geometry"], shades, room_max)
            studied_shade_sizes.append(wall_shade)
            studied_effective_areas.append(opaque_area * OPAQUE_WALL_WEIGHT)
        
        # Calculate weighted average for this wall
        total_effective_area = sum(studied_effective_areas)
        if total_effective_area > 0:
            wall_avg_shade = sum([studied_shade_sizes[i] * (studied_effective_areas[i] / total_effective_area) 
                                  for i in range(len(studied_shade_sizes))])
            shade_size.append(wall_avg_shade)
            wall_effective_area.append(total_effective_area)
            wall_coefficient.append(wall["coefficient"])
    
    if not shade_size: return 0
    else:
        wall_shares = [wall_coefficient[i] * wall_effective_area[i] for i in range(len(wall_coefficient))]
        shade_size = sum([shade_size[i] * (wall_shares[i] / sum(wall_shares)) for i in range(len(shade_size))])
        return shade_size


def side_csr(walls, context):
    if isinstance(context, ObstructionIndex):
        return _side_csr_fast(walls, context)
    csr = []
    wall_effective_area = []
    wall_coefficient = []
    for wall in walls:
        if not isinstance(wall["geometry"].boundary_condition, Outdoors):
            continue
        
        studied_csr = []
        studied_effective_areas = []
        
        # Process each aperture separately (100% contribution)
        if wall["geometry"].apertures:
            for aperture in wall["geometry"].apertures:
                aperture_csr = count_csr(aperture, context)
                studied_csr.append(aperture_csr)
                studied_effective_areas.append(aperture.area * 1.0)
        
        # Process opaque wall area (10% contribution)
        aperture_area = sum([ap.area for ap in wall["geometry"].apertures]) if wall["geometry"].apertures else 0
        opaque_area = wall["geometry"].area - aperture_area
        
        if opaque_area > 0:
            wall_csr = count_csr(wall["geometry"], context)
            studied_csr.append(wall_csr)
            studied_effective_areas.append(opaque_area * OPAQUE_WALL_WEIGHT)
        
        # Calculate weighted average for this wall
        total_effective_area = sum(studied_effective_areas)
        if total_effective_area > 0:
            wall_avg_csr = sum([studied_csr[i] * (studied_effective_areas[i] / total_effective_area) 
                                for i in range(len(studied_csr))])
            csr.append(wall_avg_csr)
            wall_effective_area.append(total_effective_area)
            wall_coefficient.append(wall["coefficient"])
    
    if not csr: return 0
    else:
        wall_shares = [wall_coefficient[i] * wall_effective_area[i] for i in range(len(wall_coefficient))]
        csr = sum([csr[i] * (wall_shares[i] / sum(wall_shares)) for i in range(len(csr))])
        return csr


# NEW: Sky view calculation functions
def intersect_faces_rays(faces, point, vectors):
    """Helper function for sky view calculation"""
    int_list = []
    angles = []
    for vec in vectors:
        ray = Ray3D(point, vec)
        angles.append(vec.angle(Vector3D(0,0,1)))
        intersections = 0
        for face in faces:
            if face.intersect_line_ray(ray):
                intersections = 1
                int_list.append(0)
                break
        if intersections == 0:
            int_list.append(1)
    return int_list, angles


def calculate_sky_view(aperture, context):
    """Calculate sky view for a single aperture"""
    resolution = 1
    offset_dist = 0.01
    study_point = aperture.center
    normal = aperture.normal
    study_point = study_point.move(normal * offset_dist)
    patch_mesh, view_vecs = view_sphere.dome_patches(resolution)
    vec_filtered = []
    cont_filtered = []
    for vec in view_vecs:
        if vec.angle(normal) <= 90: vec_filtered.append(vec)
    for face in context:
        ver_count = 0
        for ver in face.vertices:
            if Vector3D(ver.x - aperture.center.x, ver.y - aperture.center.y, ver.z - aperture.center.z).angle(normal) <= 90:
                ver_count += 1
        if ver_count > 0: cont_filtered.append(face)
    patch_wghts = view_sphere.dome_patch_weights(resolution)
    int_list, angles = intersect_faces_rays(cont_filtered, study_point, vec_filtered)
    vec_count = len(view_vecs)
    w_res = (ival * 2 * math.cos(ang) for ival, ang in zip(int_list, angles))
    weight_result = sum(r * w for r, w in zip(w_res, patch_wghts))
    return weight_result * 100 / vec_count


def side_sky_view(walls, shades):
    """Calculate average sky view for walls on one side"""
    if isinstance(shades, ObstructionIndex):
        return _side_sky_view_fast(walls, shades)
    sky_view = []
    wall_effective_area = []
    wall_coefficient = []
    for wall in walls:
        if not isinstance(wall["geometry"].boundary_condition, Outdoors):
            continue
        
        studied_sky_view = []
        studied_effective_areas = []
        
        # Process each aperture separately (100% contribution)
        if wall["geometry"].apertures:
            for aperture in wall["geometry"].apertures:
                aperture_sky = calculate_sky_view(aperture, shades + [aperture.geometry])
                studied_sky_view.append(aperture_sky)
                studied_effective_areas.append(aperture.area * 1.0)
        
        # Process opaque wall area (10% contribution)
        aperture_area = sum([ap.area for ap in wall["geometry"].apertures]) if wall["geometry"].apertures else 0
        opaque_area = wall["geometry"].area - aperture_area
        
        if opaque_area > 0:
            wall_sky = calculate_sky_view(wall["geometry"], shades + [wall["geometry"].geometry])
            studied_sky_view.append(wall_sky)
            studied_effective_areas.append(opaque_area * OPAQUE_WALL_WEIGHT)
        
        # Calculate weighted average for this wall
        total_effective_area = sum(studied_effective_areas)
        if total_effective_area > 0:
            wall_avg_sky = sum([studied_sky_view[i] * (studied_effective_areas[i] / total_effective_area) 
                                for i in range(len(studied_sky_view))])
            # Keep 0-100 range to match training data (will be normalized by ModelManager)
            sky_view.append(reMap(wall_avg_sky, 50, 0, 100, 0))
            wall_effective_area.append(total_effective_area)
            wall_coefficient.append(wall["coefficient"])
    
    if not sky_view: return 0
    else:
        wall_shares = [wall_coefficient[i] * wall_effective_area[i] for i in range(len(wall_coefficient))]
        sky_view = sum([sky_view[i] * (wall_shares[i] / sum(wall_shares)) for i in range(len(sky_view))])
        return sky_view


def process_model(model, shades, context, insulation, glazing_type):
    """
    Main M2DC processing function
    
    Args:
        model: Honeybee Model object
        shades: List of Honeybee Shade objects
        context: List of Honeybee Shade objects (context buildings)
        insulation: float (0.02-0.06)
        glazing_type: int (0 or 1)
        
    Returns:
        List of zone data dictionaries
    """
    print(f"[M2DC] Starting process_model with {len(model.rooms)} rooms")
    
    ### INITIAL VARIABLES ###
    input_model = model
    tolerance = 0.05
    rooms = []
    
    ### COLLECT SHADING GEOMETRY ###
    shades_geom = [shade.geometry for shade in shades] if shades else []
    context_geom = [con.geometry for con in context] if context else []
    # Self-shading fix: one obstruction index per solve (component shades + context + every face of every room)
    obstruction_index = ObstructionIndex(input_model, shades_geom, context_geom) if USE_FAST_RAYS else None   # rooms' own faces are indexed in any case
    if obstruction_index is not None:
        print("[M2DC] Obstruction index: %d triangles from %d faces (%d rooms, self-shading %s, cutoff %s m)" % (
            obstruction_index.stats["triangles"], obstruction_index.stats["faces"], obstruction_index.stats["rooms"],
            SELF_SHADING, CONTEXT_CUTOFF_M))
    other_room_faces = []
    if SELF_SHADING and obstruction_index is None:   # legacy (non-vectorised) path with self-shading
        other_room_faces = [(ri, f.geometry) for ri, r in enumerate(input_model.rooms) for f in r.faces]
    
    ### CALCULATE ROOM DATA ###
    for room in input_model.rooms:
        # Data for each room represented as a library
        room_data = {
            "identifier": room.identifier,
            "area": room.floor_area,
            "width": None,
            "length": None,
            "height": None,
            "rotation": None,
            "north_wwr": None,
            "west_wwr": None,
            "south_wwr": None,
            "east_wwr": None,
            "north_shade_size": None,
            "north_csr": None,
            "west_shade_size": None,
            "west_csr": None,
            "south_shade_size": None,
            "south_csr": None,
            "east_shade_size": None,
            "east_csr": None,
            "north_sky_view": None,  # NEW
            "west_sky_view": None,   # NEW
            "south_sky_view": None,  # NEW
            "east_sky_view": None,   # NEW
            "north_adiabatic": None,
            "west_adiabatic": None,
            "south_adiabatic": None,
            "east_adiabatic": None,
            "insulation": insulation,
            "glazing_type": glazing_type
        }
        
        ### GET FLOOR VERTICES ###
        floor = [face for face in room._faces if isinstance(face.type, Floor)][0]
        floor = floor if floor.normal.z > 0 else Face(floor.identifier, floor.geometry.flip())
        floor.remove_colinear_vertices()
        floor_points = list(floor.upper_left_vertices)
        
        ### INITIAL VARIABLES FOR SEGMENTS ###
        current_point = 0
        join = 0
        to_join = []
        segment = {}
        segments = []
        joined_segments = []
        
        ### CREATE SEGMENTS ###
        for i in range(len(floor_points)):
            segment.update({
                "number": i,
                "start_point": Point2D(floor_points[i].x, floor_points[i].y),
                "end_point": Point2D(floor_points[(i + 1) % len(floor_points)].x, floor_points[(i + 1) % len(floor_points)].y),
                "additional_area": 0
            })
            segment.update({
                "geometry": LineSegment2D.from_end_points(segment["start_point"], segment["end_point"]),
                "forward_ray": Ray2D(segment["end_point"], Vector2D(segment["end_point"].x - segment["start_point"].x, segment["end_point"].y - segment["start_point"].y)),
                "back_ray": Ray2D(segment["start_point"], Vector2D(segment["start_point"].x - segment["end_point"].x, segment["start_point"].y - segment["end_point"].y))
            })
            segments.append(segment.copy())
            segment.clear()
        
        ### DETECT APPENDICES ###
        full_cycle = 0
        while full_cycle == 0:
            for i in range(len(segments)):
                current_shape = Polygon2D([segment["start_point"] for segment in segments])
                intersection_f = None
                intersection_b = None
                f_s = None
                b_s = None
                f_a = None
                b_a = None
                for j in range(2, len(segments)):
                    if segments[i]["forward_ray"].distance_to_point(segments[(i + j) % len(segments)]["end_point"]) < tolerance: intersection_f = segments[(i + j) % len(segments)]["end_point"]
                    else: intersection_f = segments[(i + j) % len(segments)]["geometry"].intersect_line_ray(segments[i]["forward_ray"])
                    if intersection_f != None: 
                        f_s = segments[(i + j) % len(segments)]["number"]
                        f_a = Polygon2D([segments[(k + 1) % len(segments)]["start_point"] for k in range(i, f_s if f_s > i else len(segments) + f_s)]+[intersection_f])
                        f_inside = current_shape.is_polygon_inside(polygon_offset(f_a, tolerance))
                        f_a = f_a.area
                        break
                for j in range(2, len(segments)):
                    if segments[i]["back_ray"].distance_to_point(segments[i + 1 - j]["start_point"]) < tolerance: intersection_f = segments[i + 1 - j]["start_point"]
                    else: intersection_b = segments[i + 1 - j]["geometry"].intersect_line_ray(segments[(i+1) % len(segments)]["back_ray"])
                    if intersection_b != None:
                        b_s = segments[i + 1 - j]["number"]
                        b_a = Polygon2D([intersection_b] + [segments[k % len(segments)]["end_point"] for k in range(b_s, i + 1 if i > b_s else len(segments) + i + 1)])
                        b_inside = current_shape.is_polygon_inside(polygon_offset(b_a, tolerance))
                        b_a = b_a.area
                        break
                if i == len(segments) - 1: full_cycle = 1
                if intersection_f == None or intersection_b == None or intersection_f == 0 or intersection_b == 0: continue
                if f_a < b_a:
                    if intersection_f.distance_to_point(segments[f_s]["end_point"]) >= tolerance:
                        additional_area = sum([segments[k % len(segments)]["additional_area"] for k in range(i, f_s if f_s > i else len(segments) + f_s)])
                        additional_area = additional_area + f_a if f_inside else additional_area - f_a
                        segments[i].update({
                            "end_point": intersection_f,
                            "additional_area": additional_area
                        })
                        segments[i].update({
                            "geometry": LineSegment2D.from_end_points(segments[i]["start_point"], segments[i]["end_point"]),
                            "forward_ray": Ray2D(segments[i]["end_point"], Vector2D(segments[i]["end_point"].x - segments[i]["start_point"].x, segments[i]["end_point"].y - segments[i]["start_point"].y)),
                            "back_ray": Ray2D(segments[i]["start_point"], Vector2D(segments[i]["start_point"].x - segments[i]["end_point"].x, segments[i]["start_point"].y - segments[i]["end_point"].y))
                        })
                        segments[f_s].update({"start_point": intersection_f})
                        segments[f_s].update({
                            "geometry": LineSegment2D.from_end_points(segments[f_s]["start_point"], segments[f_s]["end_point"]),
                            "forward_ray": Ray2D(segments[f_s]["end_point"], Vector2D(segments[f_s]["end_point"].x - segments[f_s]["start_point"].x, segments[f_s]["end_point"].y - segments[f_s]["start_point"].y)),
                            "back_ray": Ray2D(segments[f_s]["start_point"], Vector2D(segments[f_s]["start_point"].x - segments[f_s]["end_point"].x, segments[f_s]["start_point"].y - segments[f_s]["end_point"].y))
                        })
                        segments = [segments[j] for j in range(len(segments)) if segments[j]["number"] not in [k % len(segments) for k in range(i + 1, f_s if f_s > i else len(segments) + f_s)]]
                    elif segments[i]["forward_ray"].distance_to_point(segments[(f_s + 1) % len(segments)]["end_point"]) < tolerance:
                        additional_area = sum([segments[k % len(segments)]["additional_area"] for k in range(i, f_s + 2 if f_s > i else len(segments) + f_s + 2)])
                        additional_area = additional_area + f_a if f_inside else additional_area - f_a
                        segments[i].update({
                            "end_point": segments[(f_s + 1) % len(segments)]["end_point"],
                            "additional_area": additional_area
                        })
                        segments[i].update({
                            "geometry": LineSegment2D.from_end_points(segments[i]["start_point"], segments[i]["end_point"]),
                            "forward_ray": Ray2D(segments[i]["end_point"], Vector2D(segments[i]["end_point"].x - segments[i]["start_point"].x, segments[i]["end_point"].y - segments[i]["start_point"].y)),
                            "back_ray": Ray2D(segments[i]["start_point"], Vector2D(segments[i]["start_point"].x - segments[i]["end_point"].x, segments[i]["start_point"].y - segments[i]["end_point"].y))
                        })
                        segments = [segments[j] for j in range(len(segments)) if segments[j]["number"] not in [k % len(segments) for k in range(i + 1, f_s + 2 if f_s > i else len(segments) + f_s + 2)]]
                    else:
                        additional_area = sum([segments[k % len(segments)]["additional_area"] for k in range(i, f_s + 1 if f_s > i else len(segments) + f_s + 1)])
                        additional_area = additional_area + f_a if f_inside else additional_area - f_a
                        segments[i].update({
                            "end_point": segments[f_s]["end_point"],
                            "additional_area": additional_area
                        })
                        segments[i].update({
                            "geometry": LineSegment2D.from_end_points(segments[i]["start_point"], segments[i]["end_point"]),
                            "forward_ray": Ray2D(segments[i]["end_point"], Vector2D(segments[i]["end_point"].x - segments[i]["start_point"].x, segments[i]["end_point"].y - segments[i]["start_point"].y)),
                            "back_ray": Ray2D(segments[i]["start_point"], Vector2D(segments[i]["start_point"].x - segments[i]["end_point"].x, segments[i]["start_point"].y - segments[i]["end_point"].y))
                        })
                        segments = [segments[j] for j in range(len(segments)) if segments[j]["number"] not in [k % len(segments) for k in range(i + 1, f_s + 1 if f_s > i else len(segments) + f_s + 1)]]
                else:
                    if intersection_b.distance_to_point(segments[b_s]["start_point"]) >= tolerance:
                        additional_area = sum([segments[(k + 1) % len(segments)]["additional_area"] for k in range(b_s, i + 1 if i > b_s else len(segments) + i + 1)])
                        additional_area = additional_area + b_a if b_inside else additional_area - b_a
                        segments[b_s].update({"end_point": intersection_b})
                        segments[b_s].update({
                            "geometry": LineSegment2D.from_end_points(segments[b_s]["start_point"], segments[b_s]["end_point"]),
                            "forward_ray": Ray2D(segments[b_s]["end_point"], Vector2D(segments[b_s]["end_point"].x - segments[b_s]["start_point"].x, segments[b_s]["end_point"].y - segments[b_s]["start_point"].y)),
                            "back_ray": Ray2D(segments[b_s]["start_point"], Vector2D(segments[b_s]["start_point"].x - segments[b_s]["end_point"].x, segments[b_s]["start_point"].y - segments[b_s]["end_point"].y))
                        })
                        segments[(i+1) % len(segments)].update({
                            "start_point": intersection_b,
                            "additional_area": additional_area
                        })
                        segments[(i+1) % len(segments)].update({
                            "geometry": LineSegment2D.from_end_points(segments[(i+1) % len(segments)]["start_point"], segments[(i+1) % len(segments)]["end_point"]),
                            "forward_ray": Ray2D(segments[(i+1) % len(segments)]["end_point"], Vector2D(segments[(i+1) % len(segments)]["end_point"].x - segments[(i+1) % len(segments)]["start_point"].x, segments[(i+1) % len(segments)]["end_point"].y - segments[(i+1) % len(segments)]["start_point"].y)),
                            "back_ray": Ray2D(segments[(i+1) % len(segments)]["start_point"], Vector2D(segments[(i+1) % len(segments)]["start_point"].x - segments[(i+1) % len(segments)]["end_point"].x, segments[(i+1) % len(segments)]["start_point"].y - segments[(i+1) % len(segments)]["end_point"].y))
                        })
                        segments = [segments[j] for j in range(len(segments)) if segments[j]["number"] not in [k % len(segments) for k in range(b_s + 1, i + 1 if i > b_s else len(segments) + i + 1)]]
                    elif segments[(i+1) % len(segments)]["back_ray"].distance_to_point(segments[b_s - 1]["start_point"]) < tolerance:
                        additional_area = sum([segments[(k + 1) % len(segments)]["additional_area"] for k in range(b_s - 2, i + 1 if i > b_s else len(segments) + i + 1)])
                        additional_area = additional_area + b_a if b_inside else additional_area - b_a
                        segments[(i+1) % len(segments)].update({
                            "start_point": segments[b_s - 1]["start_point"],
                            "additional_area": additional_area
                        })
                        segments[(i+1) % len(segments)].update({
                            "geometry": LineSegment2D.from_end_points(segments[(i+1) % len(segments)]["start_point"], segments[(i+1) % len(segments)]["end_point"]),
                            "forward_ray": Ray2D(segments[(i+1) % len(segments)]["end_point"], Vector2D(segments[(i+1) % len(segments)]["end_point"].x - segments[(i+1) % len(segments)]["start_point"].x, segments[(i+1) % len(segments)]["end_point"].y - segments[(i+1) % len(segments)]["start_point"].y)),
                            "back_ray": Ray2D(segments[(i+1) % len(segments)]["start_point"], Vector2D(segments[(i+1) % len(segments)]["start_point"].x - segments[(i+1) % len(segments)]["end_point"].x, segments[(i+1) % len(segments)]["start_point"].y - segments[(i+1) % len(segments)]["end_point"].y))
                        })
                        segments = [segments[j] for j in range(len(segments)) if segments[j]["number"] not in [k % len(segments) for k in range(b_s - 1, i + 1 if i > b_s else len(segments) + i + 1)]]
                    else:
                        additional_area = sum([segments[(k + 1) % len(segments)]["additional_area"] for k in range(b_s - 1, i + 1 if i > b_s else len(segments) + i + 1)])
                        additional_area = additional_area + b_a if b_inside else additional_area - b_a
                        segments[(i+1) % len(segments)].update({
                            "start_point": segments[b_s]["start_point"],
                            "additional_area": additional_area
                        })
                        segments[(i+1) % len(segments)].update({
                            "geometry": LineSegment2D.from_end_points(segments[(i+1) % len(segments)]["start_point"], segments[(i+1) % len(segments)]["end_point"]),
                            "forward_ray": Ray2D(segments[(i+1) % len(segments)]["end_point"], Vector2D(segments[(i+1) % len(segments)]["end_point"].x - segments[(i+1) % len(segments)]["start_point"].x, segments[(i+1) % len(segments)]["end_point"].y - segments[(i+1) % len(segments)]["start_point"].y)),
                            "back_ray": Ray2D(segments[(i+1) % len(segments)]["start_point"], Vector2D(segments[(i+1) % len(segments)]["start_point"].x - segments[(i+1) % len(segments)]["end_point"].x, segments[(i+1) % len(segments)]["start_point"].y - segments[(i+1) % len(segments)]["end_point"].y))
                        })
                        segments = [segments[j] for j in range(len(segments)) if segments[j]["number"] not in [k % len(segments) for k in range(b_s, i + 1 if i > b_s else len(segments) + i + 1)]]
                for j in range(len(segments)): segments[j]["number"] = j
                break
        
        simplified_floor = Face(room.identifier, Face3D([Point3D(i["start_point"].x, i["start_point"].y, 0) for i in segments]))
        simplified_floor_points = list(simplified_floor.upper_left_vertices)
        
        ### CREATE A BOUNDING RECTANGLE ###
        angles = list(set([round(math.degrees(Vector2D(segment.v.x, segment.v.y).angle_clockwise(Vector2D(0,1)))%90,4) for segment in simplified_floor.geometry.boundary_segments]))
        bounding_p = [bounding_rectangle([simplified_floor.geometry], math.radians(angle)) for angle in angles]
        bounding_r = [Polygon2D([bounding_p[i][1], intersect_line2d_infinite(Ray2D(bounding_p[i][0], Vector2D(0, 1).rotate(math.radians(angles[i]))),Ray2D(bounding_p[i][1], Vector2D(1, 0).rotate(math.radians(angles[i])))), bounding_p[i][0], intersect_line2d_infinite(Ray2D(bounding_p[i][0], Vector2D(1, 0).rotate(math.radians(angles[i]))),Ray2D(bounding_p[i][1], Vector2D(0, 1).rotate(math.radians(angles[i]))))]) for i in range(len(angles))]
        bounding_f = [Face3D([Point3D(polygon.vertices[0].x, polygon.vertices[0].y, 0), Point3D(polygon.vertices[1].x, polygon.vertices[1].y, 0), Point3D(polygon.vertices[2].x, polygon.vertices[2].y, 0), Point3D(polygon.vertices[3].x, polygon.vertices[3].y, 0)]) for polygon in bounding_r]
        min_area = min([face.area for face in bounding_f])
        min_area_f = [face for face in bounding_f if face.area == min_area][0]
        
        original_rotation = [angles[i] for i in range(len(angles)) if bounding_f[i].area == min_area_f.area][0]
        north_oriented = True
        if original_rotation > 45:
            room_data["rotation"] = original_rotation - 90
            north_oriented = False
        else: room_data["rotation"] = original_rotation
        bounding = Face(room.identifier, min_area_f)
        bounding = bounding if bounding.normal.z > 0 else Face(bounding.identifier, bounding.geometry.flip())
        bounding_points = list(bounding.upper_left_vertices)
        bounding_lines = [LineSegment3D.from_end_points(bounding_points[0],bounding_points[1]), LineSegment3D.from_end_points(bounding_points[1],bounding_points[2]), LineSegment3D.from_end_points(bounding_points[2],bounding_points[3]), LineSegment3D.from_end_points(bounding_points[3],bounding_points[0])]
        
        ### SIMPLIFY ROOM PLAN TO SQUARE ###
        # (Cut detection and distribution logic - keeping original code)
        current_point = 0
        for point in simplified_floor_points:
            if bounding_lines[0].distance_to_point(point) < tolerance:
                break
            current_point += 1
        for i in range(current_point): simplified_floor_points.append(simplified_floor_points.pop(0))
        current_segment = 0
        current_point = 0
        out_points = []
        cut_points = []
        cut = {}
        cuts = []
        c_cut = 0
        
        for point in simplified_floor_points:
            if bounding_lines[(current_segment + 1) % len(bounding_lines)].distance_to_point(point) < tolerance:
                if len(cut_points) == 0:
                    if bounding_lines[(current_segment + 1) % len(bounding_lines)].distance_to_point(simplified_floor_points[current_point-1]) < tolerance:
                        current_point += 1
                        current_segment += 1
                        continue
                    elif bounding_lines[current_segment].distance_to_point(simplified_floor_points[current_point-1]) < tolerance and bounding_lines[current_segment].distance_to_point(simplified_floor_points[current_point]) < tolerance:
                        current_point += 1
                        current_segment += 1
                        continue
                    else:
                        if current_point != 0:
                            cut.update({
                                "identifier": c_cut,
                                "points":[simplified_floor_points[current_point-1], point],
                                "boundary_point": [bounding_lines[current_segment].p2],
                                "start_segment":current_segment,
                                "end_segment":(current_segment + 1) % len(bounding_lines)
                            })
                            c_cut += 1
                            cuts.append(cut.copy())
                            cut.clear()
                            if bounding_lines[(current_segment + 2) % len(bounding_lines)].distance_to_point(simplified_floor_points[current_point]) < tolerance: current_segment += 2
                            else: current_segment += 1
                            current_point += 1
                            continue
                        else:
                            current_point += 1
                            current_segment += 1
                            continue
                else:
                    if bounding_lines[current_segment].distance_to_point(simplified_floor_points[current_point]) < tolerance:
                        cut_points.append(point)
                        cut.update({
                            "points":list(cut_points),
                            "boundary_point": [],
                            "end_segment":current_segment
                        })
                        cuts.append(cut.copy())
                        del cut_points[:]
                        cut.clear()
                        current_point += 1
                        current_segment += 1
                        continue
                    else:
                        cut_points.append(point)
                        cut.update({
                            "points":list(cut_points),
                            "boundary_point": [bounding_lines[current_segment].p2],
                            "end_segment":(current_segment + 1) % len(bounding_lines)
                        })
                        cuts.append(cut.copy())
                        del cut_points[:]
                        cut.clear()
                        if bounding_lines[(current_segment + 2) % len(bounding_lines)].distance_to_point(simplified_floor_points[current_point]) < tolerance: current_segment += 2
                        else: current_segment += 1
                        current_point += 1
                        continue
            elif bounding_lines[current_segment].distance_to_point(point) < tolerance:
                if len(cut_points) == 0:
                    current_point += 1
                    continue
                else:
                    cut_points.append(point)
                    cut.update({
                        "points":list(cut_points),
                        "boundary_point": [],
                        "end_segment":current_segment
                    })
                    cuts.append(cut.copy())
                    del cut_points[:]
                    cut.clear()
                    current_point += 1
                    continue
            else:
                if len(cut_points) == 0:
                    cut.update({
                        "identifier": c_cut,
                        "start_segment":current_segment
                    })
                    c_cut += 1
                    cut_points.append(simplified_floor_points[current_point-1])
                cut_points.append(point)
                current_point += 1
                continue
        
        if bounding_lines[3].distance_to_point(simplified_floor_points[0]) < tolerance:
            if len(cut_points) != 0:
                cut_points.append(simplified_floor_points[0])
                cut.update({
                    "points":list(cut_points),
                    "end_segment":3
                })
                cuts.append(cut.copy())
                del cut_points[:]
                cut.clear()
            elif bounding_lines[3].distance_to_point(simplified_floor_points[-1]) >= tolerance:
                cut.update({
                    "identifier": c_cut,
                    "points":[simplified_floor_points[-1], simplified_floor_points[0]],
                    "boundary_point": [bounding_lines[3].p1],
                    "start_segment": 2,
                    "end_segment": 3
                })
                c_cut += 1
                cuts.append(cut.copy())
                cut.clear()
        else:
            if len(cut_points) != 0:
                cut_points.append(simplified_floor_points[0])
                cut.update({
                    "points":list(cut_points),
                    "boundary_point": [bounding_lines[3].p2],
                    "end_segment":0
                })
                cuts.append(cut.copy())
                del cut_points[:]
                cut.clear()
            else:
                cut.update({
                    "identifier": c_cut,
                    "points":[simplified_floor_points[-1], simplified_floor_points[0]],
                    "boundary_point": [bounding_lines[3].p2],
                    "start_segment": 3,
                    "end_segment": 0
                })
                c_cut += 1
                cuts.append(cut.copy())
                cut.clear()
        
        for cut in cuts:
            cut.update({"geometry": Face(room.identifier + str(cut["identifier"]), Face3D(cut["points"] + cut["boundary_point"]))})
            cut.update({
                "area": cut["geometry"].area,
                "cut_segments_length": [cut["points"][i].distance_to_point(cut["points"][i+1]) for i in range(len(cut["points"])-1)],
                "cut_segments_angle": [math.degrees(Vector2D(bounding_lines[cut["start_segment"]].p2.x - bounding_lines[cut["start_segment"]].p1.x, bounding_lines[cut["start_segment"]].p2.y - bounding_lines[cut["start_segment"]].p1.y).angle_counterclockwise(Vector2D(cut["points"][i+1].x - cut["points"][i].x, cut["points"][i+1].y - cut["points"][i].y))) for i in range(len(cut["points"])-1)]
            })
        
        ### DISTRIBUTE CUT AREA ###
        distributed_area = [0, 0, 0, 0]
        for i in range(4):
            for cut in cuts:
                total_length = sum(cut["cut_segments_length"])
                if cut["start_segment"] == i:
                    for j in range(len(cut["cut_segments_length"])):
                        if cut["cut_segments_angle"][j] <= 30:
                            distributed_area[i] = distributed_area[i] - (cut["area"] * (cut["cut_segments_length"][j]/total_length))
                        elif cut["cut_segments_angle"][j] < 60:
                            distributed_area[i] = distributed_area[i] - (cut["area"] * (cut["cut_segments_length"][j]/total_length) * 0.5)
                if cut["end_segment"] == i:
                    for j in range(len(cut["cut_segments_length"])):
                        if cut["cut_segments_angle"][j] >= 60:
                            distributed_area[i] = distributed_area[i] - (cut["area"] * (cut["cut_segments_length"][j]/total_length))
                        elif cut["cut_segments_angle"][j] > 30:
                            distributed_area[i] = distributed_area[i] - (cut["area"] * (cut["cut_segments_length"][j]/total_length) * 0.5)
        
        ### DISTRIBUTE APPENDICES AREA ###
        for segment in segments:
            segment.update({"normal": Vector2D(segment["end_point"].x - segment["start_point"].x, segment["end_point"].y - segment["start_point"].y).rotate(math.radians(-90))})
            distributed_area[int(math.floor(((math.degrees(Vector2D(-1,0).angle_counterclockwise(segment["normal"])) + 405) % 360)/90))] += segment["additional_area"]
        
        ### FINAL BOUNDING RECTANGLE SHAPE ###
        for i in range(4):
            move_vector = Vector3D(bounding_points[(i+1) % len(bounding_points)].x - bounding_points[i].x, bounding_points[(i+1) % len(bounding_points)].y - bounding_points[i].y, 0).rotate_xy(math.radians(-90))
            move_vector = move_vector.normalize()
            move_vector = move_vector.__mul__(distributed_area[i] / (bounding_points[i].distance_to_point(bounding_points[(i+1) % len(bounding_points)])))
            bounding_points[i] = bounding_points[i].move(move_vector)
            bounding_points[(i+1) % len(bounding_points)] = bounding_points[(i+1) % len(bounding_points)].move(move_vector)
        
        ### WALLS DATA ###
        room_faces = room._faces
        walls = [face for face in room_faces if isinstance(face.type, Wall)]
        room_max = room._calculate_max(room_faces).z
        room_height = round(room_max - room._calculate_min(room_faces).z,4)
        walls_north = []
        walls_west = []
        walls_south = []
        walls_east = []
        
        for face in walls:
            face.remove_colinear_vertices()
            face_vertices = face.vertices
            base_vertices = [Point2D(vertex.x, vertex.y) for vertex in face_vertices if vertex.z < sum([v.z for v in face_vertices]) / len(face_vertices)]
            orientation = round((((360 - face.azimuth) - room_data["rotation"]) + 360) % 360)
            if orientation == 0 or orientation == 360:
                walls_north.append({"geometry": face, "coefficient": 1, "base_vertices": base_vertices})
            elif orientation == 90:
                walls_west.append({"geometry": face, "coefficient": 1, "base_vertices": base_vertices})
            elif orientation == 180:
                walls_south.append({"geometry": face, "coefficient": 1, "base_vertices": base_vertices})
            elif orientation == 270:
                walls_east.append({"geometry": face, "coefficient": 1, "base_vertices": base_vertices})
            elif orientation > 0 and orientation < 90:
                coefficient = orientation/90
                walls_north.append({"geometry": face, "coefficient": 1 - coefficient, "base_vertices": base_vertices})
                walls_west.append({"geometry": face, "coefficient": coefficient, "base_vertices": base_vertices})
            elif orientation > 90 and orientation < 180:
                coefficient = (orientation - 90)/90
                walls_west.append({"geometry": face, "coefficient": 1 - coefficient, "base_vertices": base_vertices})
                walls_south.append({"geometry": face, "coefficient": coefficient, "base_vertices": base_vertices})
            elif orientation > 180 and orientation < 270:
                coefficient = (orientation - 180)/90
                walls_south.append({"geometry": face, "coefficient": 1 - coefficient, "base_vertices": base_vertices})
                walls_east.append({"geometry": face, "coefficient": coefficient, "base_vertices": base_vertices})
            else:
                coefficient = (orientation - 270)/90
                walls_east.append({"geometry": face, "coefficient": 1 - coefficient, "base_vertices": base_vertices})
                walls_north.append({"geometry": face, "coefficient": coefficient, "base_vertices": base_vertices})
        
        ### PREPARE SHADING GEOMETRY FOR SKY VIEW ###
        # Combine all shading geometry including room's own walls
        if obstruction_index is not None:
            all_shades = obstruction_index      # own walls, other rooms, shades and context are all in the index
            csr_context = obstruction_index
            obstruction_index.current_room = input_model.rooms.index(room)
            obstruction_index.csr_exclude_owner = None if CSR_OWN_WALLS else obstruction_index.current_room
        else:
            all_shades = []
            for shade in shades_geom:
                all_shades.append(shade)
            for con in context_geom:
                all_shades.append(con)
            for face in walls:
                all_shades.append(face.geometry)
            room_index = input_model.rooms.index(room)
            for ri, g in other_room_faces:      # legacy path: faces of the other rooms (not culled)
                if ri != room_index:
                    all_shades.append(g)
            csr_context = context_geom + [g for ri, g in other_room_faces if ri != room_index] + ([f.geometry for f in walls] if CSR_OWN_WALLS else [])
        
        ### CALCULATE SIMPLIFIED ROOM DATA ###
        boundary_wall_north = {"base_line": LineSegment2D.from_array([Point2D(bounding_points[-1].x, bounding_points[-1].y), Point2D(bounding_points[0].x, bounding_points[0].y)])}
        boundary_wall_north.update({
            "area": boundary_wall_north["base_line"].length * room_height,
            "adiabatic": count_adiabatic_part(walls_north, boundary_wall_north["base_line"])
        })
        boundary_wall_north.update({
            "wwr": count_wwr(walls_north, boundary_wall_north, room_height),
            "shade_size": side_shade_size(walls_north, shades_geom, room_max),
            "csr": side_csr(walls_north, csr_context),
            "sky_view": side_sky_view(walls_north, all_shades)
        })
        
        boundary_wall_west = {"base_line": LineSegment2D.from_array([Point2D(bounding_points[0].x, bounding_points[0].y), Point2D(bounding_points[1].x, bounding_points[1].y)])}
        boundary_wall_west.update({
            "area": boundary_wall_west["base_line"].length * room_height,
            "adiabatic": count_adiabatic_part(walls_west, boundary_wall_west["base_line"])
        })
        boundary_wall_west.update({
            "wwr": count_wwr(walls_west, boundary_wall_west, room_height),
            "shade_size": side_shade_size(walls_west, shades_geom, room_max),
            "csr": side_csr(walls_west, csr_context),
            "sky_view": side_sky_view(walls_west, all_shades)
        })
        
        boundary_wall_south = {"base_line": LineSegment2D.from_array([Point2D(bounding_points[1].x, bounding_points[1].y), Point2D(bounding_points[2].x, bounding_points[2].y)])}
        boundary_wall_south.update({
            "area": boundary_wall_south["base_line"].length * room_height,
            "adiabatic": count_adiabatic_part(walls_south, boundary_wall_south["base_line"])
        })
        boundary_wall_south.update({
            "wwr": count_wwr(walls_south, boundary_wall_south, room_height),
            "shade_size": side_shade_size(walls_south, shades_geom, room_max),
            "csr": side_csr(walls_south, csr_context),
            "sky_view": side_sky_view(walls_south, all_shades)
        })
        
        boundary_wall_east = {"base_line": LineSegment2D.from_array([Point2D(bounding_points[2].x, bounding_points[2].y), Point2D(bounding_points[3].x, bounding_points[3].y)])}
        boundary_wall_east.update({
            "area": boundary_wall_east["base_line"].length * room_height,
            "adiabatic": count_adiabatic_part(walls_east, boundary_wall_east["base_line"])
        })
        boundary_wall_east.update({
            "wwr": count_wwr(walls_east, boundary_wall_east, room_height),
            "shade_size": side_shade_size(walls_east, shades_geom, room_max),
            "csr": side_csr(walls_east, csr_context),
            "sky_view": side_sky_view(walls_east, all_shades)
        })
        
        ### ASSIGN CALCULATED DATA TO ROOM LIBRARY ###
        room_data["width"] = round(boundary_wall_north["base_line"].length,4)
        room_data["length"] = round(boundary_wall_west["base_line"].length,4)
        room_data["height"] = round(room_height,4)
        room_data["north_adiabatic"] = round(boundary_wall_north["adiabatic"],4)
        room_data["west_adiabatic"] = round(boundary_wall_west["adiabatic"],4)
        room_data["south_adiabatic"] = round(boundary_wall_south["adiabatic"],4)
        room_data["east_adiabatic"] = round(boundary_wall_east["adiabatic"],4)
        room_data["north_wwr"] = round(boundary_wall_north["wwr"],4)
        room_data["west_wwr"] = round(boundary_wall_west["wwr"],4)
        room_data["south_wwr"] = round(boundary_wall_south["wwr"],4)
        room_data["east_wwr"] = round(boundary_wall_east["wwr"],4)
        room_data["north_shade_size"] = round(boundary_wall_north["shade_size"],4)
        room_data["west_shade_size"] = round(boundary_wall_west["shade_size"],4)
        room_data["south_shade_size"] = round(boundary_wall_south["shade_size"],4)
        room_data["east_shade_size"] = round(boundary_wall_east["shade_size"],4)
        room_data["north_csr"] = round(boundary_wall_north["csr"],4)
        room_data["west_csr"] = round(boundary_wall_west["csr"],4)
        room_data["south_csr"] = round(boundary_wall_south["csr"],4)
        room_data["east_csr"] = round(boundary_wall_east["csr"],4)
        room_data["north_sky_view"] = round(boundary_wall_north["sky_view"],4)
        room_data["west_sky_view"] = round(boundary_wall_west["sky_view"],4)
        room_data["south_sky_view"] = round(boundary_wall_south["sky_view"],4)
        room_data["east_sky_view"] = round(boundary_wall_east["sky_view"],4)
        
        rooms.append(room_data)
    
    print(f"[M2DC] Finished processing. Returning {len(rooms)} zone data entries")
    return rooms

