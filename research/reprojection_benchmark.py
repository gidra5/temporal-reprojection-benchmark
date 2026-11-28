"""Reference measurements for the temporal reprojection benchmark. Requires NumPy."""
import math

import numpy as np


# Normalized coordinates and triangle order from src/testModels.ts.
VERTICES = np.array([
    [1, 1, 1], [-1, 1, 1], [-1, -1, 1], [1, -1, 1],
    [1, 1, -1], [-1, 1, -1], [-1, -1, -1], [1, -1, -1],
])
TRIANGLES = [
    [0, 1, 2], [2, 3, 0], [5, 4, 6], [7, 6, 4], [0, 4, 1], [5, 1, 4],
    [6, 2, 5], [5, 2, 1], [7, 3, 6], [6, 3, 2], [0, 3, 7], [7, 4, 0],
]
STAR_FACE = 18  # Facet joining +x, +y and the (+1,+1,-1) tip.
RADIUS = 4
TANGENT_YAW = math.degrees(math.asin(1 / RADIUS))
OFFSETS = (-15, -2, -0.5, 0, 0.5, 2, 14)


def camera(offset):
    yaw = math.radians(TANGENT_YAW + offset)
    outward = np.array([math.sin(yaw), 0, math.cos(yaw)])
    right = np.array([math.cos(yaw), 0, -math.sin(yaw)])
    return RADIUS * outward, -outward, right


def trace_layers(size, offset, vertices, triangles, count, min_separation=0, view=None,
                 layer_points=False):
    width, height = (size, size) if isinstance(size, int) else size
    stack = np.empty((count, height, width), dtype=int)
    positions = np.empty((count if layer_points else 1, height, width, 3))
    for start in range(0, height, 64):
        rows = slice(start, min(start + 64, height))
        stack[:, rows], positions[:, rows] = trace_rows(width, height, rows, offset, vertices,
                                                       triangles, count, min_separation, view,
                                                       layer_points)
    return stack, positions if layer_points else positions[0]


def trace_rows(width, height, rows, offset, vertices, triangles, count, min_separation, view=None,
               layer_points=False):
    origin, forward, right = camera(offset) if view is None else view
    up = np.cross(right, forward)
    grid = 2 * (np.arange(width) + 0.5) / width - 1
    vertical = (height - 2 * (np.arange(rows.start, rows.stop) + 0.5)) / width
    x, y = np.meshgrid(grid, vertical)
    rays = forward + x[..., None] * right + y[..., None] * up
    depths = np.full((*x.shape, len(triangles)), np.inf)
    for index, tri in enumerate(triangles):
        a, b, c = vertices[tri]
        edge1, edge2 = b - a, c - a
        h = np.cross(rays, edge2)
        det = h @ edge1
        # A face coplanar with the eye projects to a line.
        if abs((origin - a) @ np.cross(edge1, edge2)) < 1e-12:
            continue
        reciprocal = np.divide(1, det, out=np.zeros_like(det), where=abs(det) > 1e-12)
        q = np.cross(origin - a, edge1)
        u = (h @ (origin - a)) * reciprocal
        v = (rays @ q) * reciprocal
        t = (edge2 @ q) * reciprocal
        hit = (t > 0) & (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1 + 1e-12)
        depths[..., index] = np.where(hit, np.round(t, 12), np.inf)
    first = depths.min(axis=2)
    stack = []
    positions = []
    for _ in range(count):
        depth = depths.min(axis=2)
        if layer_points:
            positions.append(origin + rays * np.where(np.isfinite(depth), depth, 0)[..., None])
        stack.append(np.where(np.isfinite(depth), depths.argmin(axis=2), -1))
        # Rays have unit forward component, so t is linear camera-space depth.
        eligible = (depths > depth[..., None] + 1e-10) & (depths >= depth[..., None] + min_separation)
        depths = np.where(eligible, depths, np.inf)
    points = origin + rays * np.where(np.isfinite(first), first, 0)[..., None]
    return np.asarray(stack), np.asarray(positions) if layer_points else points


def cube_blocks_segment(origin, points):
    """Intersect the open segment from an exterior point to each receiver with the cube interior."""
    direction = points - origin
    parallel = direction == 0
    inv = np.divide(1.0, direction, out=np.zeros_like(direction), where=~parallel)
    a, b = (-1-origin)*inv, (1-origin)*inv
    enter = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=1)
    leave = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=1)
    return (np.maximum(enter, 0) < np.minimum(leave, 1)) & ~np.any(parallel & (np.abs(origin) >= 1), axis=1)


def room_intensity(points, ids):
    light = np.array([1., 1.5, 2.])
    normals = np.array([[0,0,-1], [0,0,1], [0,-1,0], [1,0,0], [0,1,0], [-1,0,0]])
    delta = light - points
    distance2 = np.sum(delta*delta, axis=1)
    cosine_term = np.sum(normals[(ids-12)//2]*delta, axis=1)
    return np.maximum(cosine_term, 0) / distance2**1.5 * ~cube_blocks_segment(light, points)


def enclosed_orbit(size, offsets):
    vertices = np.vstack((VERTICES, VERTICES * [6, 2, 6]))
    triangles = TRIANGLES + [(np.asarray(tri)[::-1]+8).tolist() for tri in TRIANGLES]
    (current,), points = trace_layers(size, 15, vertices, triangles, 1)
    height, width = current.shape
    for offset in offsets:
        previous, old_points = trace_layers(size, offset, vertices, triangles, 3, layer_points=True)
        origin, forward, right = camera(offset)
        # Per wall group: total, outside, blocked, visible, first-layer and three-layer matches.
        counts = np.zeros((3, 6), dtype=int)
        intensity_error = 0.
        accepted_room = 0
        for start in range(0, height, 48):
            ids = current[start:start+48].ravel()
            p = points[start:start+48].reshape(-1, 3)
            room = ids >= 12
            ids, p = ids[room], p[room]
            if not len(ids):
                continue
            delta = p-origin
            z = delta @ forward
            scale = width / (2*np.where(z > 0, z, 1))
            uv = np.column_stack((delta @ right, -delta[:,1]))*scale[:,None] + [width/2-.5,height/2-.5]
            inside = (z > 0) & (uv[:,0] >= -.5) & (uv[:,0] < width-.5) & (uv[:,1] >= -.5) & (uv[:,1] < height-.5)
            blocked = inside & cube_blocks_segment(origin, p)
            eligible = np.zeros((3,len(ids)),dtype=bool)
            base = np.floor(uv).astype(int)
            for dy in range(-2,3):
                for dx in range(-2,3):
                    x, y = (base+[dx,dy]).T
                    ok = inside & (x>=0) & (x<width) & (y>=0) & (y<height)
                    eye, direction, _ = camera(15)
                    radius = 2 * ((p[ok]-eye) @ direction) / width
                    close = np.linalg.norm(old_points[:,y[ok],x[ok]]-p[ok],axis=-1) <= radius
                    eligible[:,ok] |= (previous[:,y[ok],x[ok]] == ids[ok]) & close
            faces = (ids-12)//2
            for i,mask in enumerate((~np.isin(faces,[2,4]), faces==4, faces==2)):
                for j,test in enumerate((np.ones_like(inside),~inside,blocked,inside & ~blocked,
                                          eligible[0],eligible.any(axis=0))):
                    counts[i,j] += np.count_nonzero(mask & test)
            x,y = np.floor(uv[inside]+.5).astype(int).T
            match = previous[0,y,x] == ids[inside]
            eye, direction, _ = camera(15)
            match &= np.linalg.norm(old_points[0,y,x]-p[inside],axis=1) <= 2*((p[inside]-eye) @ direction)/width
            old = room_intensity(old_points[0,y[match],x[match]],ids[inside][match])
            fresh = room_intensity(p[inside][match],ids[inside][match])
            intensity_error += np.abs(old-fresh).sum()
            accepted_room += int(match.sum())
        yield offset, counts, accepted_room, intensity_error/counts[:,0].sum()


def frame_coverage(mesh, size, previous_offset, current_offset=15, gap=0, multiview=False):
    """Count same-triangle matches across every pixel of an enclosed frame."""
    found = frame_match_masks(mesh, size, previous_offset, current_offset, gap, multiview)
    return found[0].size, found.sum(axis=(1, 2))


def frame_match_masks(mesh, size, previous_offset, current_offset=15, gap=0, multiview=False,
                      spatial_pixels=1):
    """Return current-frame match masks for each cumulative layer budget."""
    vertices, triangles = mesh
    vertices_room = np.vstack((vertices, VERTICES * [6, 2, 6]))
    triangles_room = list(triangles) + [(np.asarray(t)[::-1] + len(vertices)).tolist() for t in TRIANGLES]
    (current,), points = trace_layers(size, current_offset, vertices_room, triangles_room, 1)
    tolerance = None
    if spatial_pixels is not None:
        if spatial_pixels < 0 or not np.isfinite(spatial_pixels):
            raise ValueError("Spatial tolerance must be finite and nonnegative.")
        eye, direction, _ = camera(current_offset)
        tolerance = spatial_pixels * 2 * ((points-eye) @ direction) / current.shape[1]
    origin, forward, right = camera(previous_offset)
    up = np.cross(right, forward)
    views = [(forward, right, size)]
    if multiview:
        width = current.shape[1]
        if current.shape[0] != width:
            views.append((forward, right, width))
        views.extend((f, r, width) for f, r in ((right, -forward), (-right, forward),
                     (-forward, -right), (up, right), (-up, right)))
    found = np.zeros((3, *current.shape), dtype=bool)
    assert np.all(current >= 0)
    for direction, horizontal, history_size in views:
        view = origin, direction, horizontal
        prior, history_points = trace_layers(history_size, previous_offset, vertices_room, triangles_room,
                                             3, gap, view=view, layer_points=tolerance is not None)
        accumulate_matches(found, current, points, prior, view, history_points, tolerance)
    return found


def temporal_coverage(degrees_per_frame, size=128, current_offset=15):
    """Search stored primary views directly, counting each current pixel once."""
    schedules = {
        "consecutive": (1, 2, 3, 4),
        "latest plus spaced": (1, 16, 31, 46),
        "spaced only": (15, 30, 45, 60),
    }
    masks = {}
    for name, ages in schedules.items():
        covered = np.zeros((3, size, size), dtype=bool)
        for age in ages:
            if age not in masks:
                previous_offset = current_offset - age * degrees_per_frame
                masks[age] = frame_match_masks((VERTICES, TRIANGLES), size, previous_offset,
                                              current_offset)
            covered |= masks[age]
            yield name, age, covered.mean(axis=(1, 2)) * 100


def checkpoint_coverage(offsets, size=128, interval=15):
    """Score single-layer primary histories before storing the current frame."""
    vertices = np.vstack((VERTICES, VERTICES * [6, 2, 6]))
    triangles = TRIANGLES + [(np.asarray(t)[::-1] + len(VERTICES)).tolist() for t in TRIANGLES]
    recent = []
    checkpoint = None
    for frame, offset in enumerate(offsets):
        current, points = trace_layers(size, offset, vertices, triangles, 1)
        if len(recent) == 2:
            masks = {}
            eye, direction, _ = camera(offset)
            tolerance = 2 * ((points-eye) @ direction) / current.shape[2]
            for index, history, view, old_points in [*recent, checkpoint]:
                if index not in masks:
                    mask = np.zeros_like(current, dtype=bool)
                    accumulate_matches(mask, current[0], points, history, view, old_points[None], tolerance)
                    masks[index] = mask
            short = masks[frame - 1]
            yield frame, [np.count_nonzero(m) for m in
                          (short, short | masks[frame - 2], short | masks[checkpoint[0]])]
        entry = (frame, current, camera(offset), points)
        recent = [*recent[-1:], entry]
        if frame % interval == 0:
            checkpoint = entry


def accumulate_matches(coverage, current, points, prior, view, history_points=None, tolerance=None):
    origin, forward, right = view
    up = np.cross(right, forward)
    height, width = current.shape
    _, history_height, history_width = prior.shape
    for start in range(0, height, 48):
        ids = current[start:start+48].ravel()
        delta = points[start:start+48].reshape(-1, 3) - origin
        z = delta @ forward
        scale = history_width / (2 * np.where(z > 0, z, 1))
        uv = np.column_stack((delta @ right, -(delta @ up))) * scale[:, None] + [history_width/2-.5, history_height/2-.5]
        valid_center = (z > 0) & (uv[:,0] >= -.5) & (uv[:,0] < history_width-.5) & (uv[:,1] >= -.5) & (uv[:,1] < history_height-.5)
        base = np.floor(uv).astype(int)
        found = np.zeros((len(prior),len(ids)), dtype=bool)
        for dx in range(-2,3):
            for dy in range(-2,3):
                x,y = (base+[dx,dy]).T
                valid = valid_center & (x>=0) & (x<history_width) & (y>=0) & (y<history_height)
                match = prior[:,y[valid],x[valid]] == ids[valid]
                if tolerance is not None:
                    target = points[start:start+48].reshape(-1, 3)[valid]
                    error = history_points[:,y[valid],x[valid]] - target
                    radius = tolerance[start:start+48].ravel()[valid]
                    match &= np.sum(error * error, axis=-1) <= radius * radius
                found[:,valid] |= match
        coverage[:, start:start+48] |= np.logical_or.accumulate(found).reshape(
            len(prior), -1, width)


def star_mesh():
    # An octahedral core with a pyramid on each of its eight faces.
    vertices = list(np.vstack((np.eye(3), -np.eye(3))))
    triangles = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                signs = (sx, sy, sz)
                base = [axis if sign > 0 else axis + 3 for axis, sign in enumerate(signs)]
                apex = len(vertices)
                vertices.append(np.array(signs, dtype=float))
                for k in range(3):
                    i, j = base[k], base[(k+1) % 3]
                    if sx * sy * sz < 0:
                        i, j = j, i
                    center = len(vertices)
                    vertices.append((vertices[i] + vertices[j] + vertices[apex]) / 3)
                    triangles.extend([[i,j,center], [j,apex,center], [apex,i,center]])
    return np.asarray(vertices), triangles


def channel_mesh():
    outline = [(-1,-1),(1,-1),(1,1),(.5,1),(.5,-.5),(-.5,-.5),(-.5,1),(-1,1)]
    quads = []
    for (x,z),(u,v) in zip(outline, outline[1:] + outline[:1]):
        quads.append([(x,-1,z),(u,-1,v),(u,1,v),(x,1,z)])
    for y in (-1,1):
        for left,right,near,far in [(-1,1,-1,-.5),(-1,-.5,-.5,1),(.5,1,-.5,1)]:
            quads.append([(left,y,near),(right,y,near),(right,y,far),(left,y,far)])
    triangles = [[i+j for j in tri] for i in range(0,4*len(quads),4)
                 for tri in ((0,1,2),(0,2,3))]
    return np.asarray(quads).reshape(-1,3), triangles


def orbit_measurement(size, offset, mesh, face, all_visible, triangles_per_face=2,
                      current_offset=15, min_separation=0):
    (current,), positions = trace_layers(size, current_offset, *mesh, 1)
    stack, old_points = trace_layers(size, offset, *mesh, 4, min_separation, layer_points=True)
    front = stack[0]
    target = current >= 0 if all_visible else current // triangles_per_face == face
    points, ids = positions[target], current[target]
    origin, forward, right = camera(offset)
    delta = points - origin
    ndc = np.column_stack((delta @ right, -delta[:, 1])) / (delta @ forward)[:, None]
    height, width = current.shape
    uv = ndc * width / 2 + np.array([width, height]) / 2 - 0.5
    base = np.floor(uv).astype(int)
    x, y = np.floor(uv + 0.5).astype(int).T
    in_bounds = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    sampled = np.full_like(ids, -1)
    eye, direction, _ = camera(current_offset)
    radius = 2 * ((points-eye) @ direction) / width
    good = in_bounds.copy()
    good[in_bounds] &= np.linalg.norm(old_points[0,y[in_bounds],x[in_bounds]]-points[in_bounds],axis=1) <= radius[in_bounds]
    sampled[good] = front[y[good], x[good]]
    nearest = sampled == ids
    wrong = (sampled >= 0) & ~nearest
    bilinear = np.zeros_like(nearest)
    near = np.zeros(len(ids), dtype=bool)
    matches = np.zeros((len(stack), len(ids)), dtype=bool)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            x, y = (base + [dx, dy]).T
            valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            close = np.linalg.norm(old_points[:,y[valid],x[valid]]-points[valid],axis=-1) <= radius[valid]
            matched = (front[y[valid], x[valid]] == ids[valid]) & close[0]
            near[valid] |= matched
            if dx in (0, 1) and dy in (0, 1):
                weight = np.maximum(0, 1 - np.abs(uv[valid] - np.column_stack((x[valid], y[valid])))).prod(axis=1)
                bilinear[valid] |= matched & (weight > 0)
            matches[:, valid] |= (stack[:, y[valid], x[valid]] == ids[valid]) & close
    truth = ids // triangles_per_face == face
    output = np.where(sampled < 0, truth, sampled // triangles_per_face == face)
    cumulative = np.logical_or.accumulate(matches)
    coverage = (offset, len(ids), int(near.sum()), int(cumulative[1].sum()),
                int(nearest.sum()), int(wrong.sum()), int((sampled < 0).sum()),
                int(bilinear.sum()), np.mean(output != truth))
    same_panel = sampled // triangles_per_face == ids // triangles_per_face
    policy = []
    for accepted in (sampled >= 0, same_panel, nearest):
        error = np.where(accepted, output != truth, .1)
        policy.append((int(accepted.sum()), int(np.sum(accepted & (output != truth))), error.mean()))
    maps = []
    for values in (truth, cumulative[2] & ~cumulative[1], same_panel & ~nearest):
        raster = np.full(current.shape, np.nan)
        raster[target] = values
        maps.append(raster)
    return coverage, cumulative.sum(axis=1), policy, maps


def cube_coverage(size, all_visible=False):
    for offset in OFFSETS:
        yield orbit_measurement(size, offset, (VERTICES, TRIANGLES), 5, all_visible)[0]


def previous_material_points(points, ids, current_vertices):
    """Map current hits to the same barycentric point on the undeformed cube."""
    indices = np.asarray(TRIANGLES)[ids]
    a, b, c = current_vertices[indices].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    norm2 = np.sum(normal * normal, axis=1)
    u = np.sum(np.cross(points - a, c - a) * normal, axis=1) / norm2
    v = np.sum(np.cross(b - a, points - a) * normal, axis=1) / norm2
    weights = np.column_stack((1 - u - v, u, v))
    return np.einsum("ij,ijk->ik", weights, VERTICES[indices])


def animated_cube(motion, previous_offset, current_offset, size=128):
    vertices = VERTICES.astype(float)
    if motion == "translation":
        vertices[:, 0] += 0.4
    elif motion == "rotation":
        angle = math.radians(20)
        c, s = math.cos(angle), math.sin(angle)
        vertices = vertices @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    elif motion == "bend":
        top = vertices[:, 1] > 0
        vertices[top, 0] += 0.6
        vertices[top, 2] -= 0.25
    elif motion != "static":
        raise ValueError(f"Unknown motion: {motion}")
    (old_ids,), old_points = trace_layers(size, previous_offset, VERTICES, TRIANGLES, 1)
    (current_ids,), positions = trace_layers(size, current_offset, vertices, TRIANGLES, 1)
    visible = current_ids >= 0
    ids, points = current_ids[visible], positions[visible]
    material = previous_material_points(points, ids, vertices)
    origin, forward, right = camera(previous_offset)

    def project_relative(delta):
        ndc = np.column_stack((delta @ right, -delta[:, 1])) / (delta @ forward)[:, None]
        return ndc * width/2 + np.array([width,height])/2 - 0.5

    height,width = current_ids.shape
    eye, direction, _ = camera(current_offset)
    radius = 2 * ((points-eye) @ direction) / width
    reference_uv = project_relative(material-origin)
    truth = (material[:, 0] + 1) / 2
    for label in ("camera only", "material point"):
        # Cancel the current projection residual at the known generating pixel center.
        cy, cx = np.where(visible)
        now = (points-eye).astype(np.float32).astype(float)
        current_uv = np.column_stack((now @ camera(current_offset)[2], -now[:, 1]))
        current_uv *= (width / 2 / (now @ direction))[:, None]
        current_uv += np.array([width, height])/2 - .5
        query = points if label == "camera only" else material
        uv = project_relative((query-eye).astype(np.float32).astype(float) + (eye-origin)).astype(np.float32) - (
            current_uv.astype(np.float32) - np.column_stack((cx, cy)))
        base = np.floor(uv).astype(int)
        fx, fy = (uv-base).T
        total = np.zeros(len(ids))
        accumulated = np.zeros_like(material)
        for dx, dy in ((0,0), (1,0), (0,1), (1,1)):
            x, y = (base + [dx,dy]).T
            inside = (x>=0)&(x<width)&(y>=0)&(y<height)
            x, y = np.clip(x,0,width-1), np.clip(y,0,height-1)
            keep = inside & (old_ids[y,x]==ids)
            q = (old_points[y[keep],x[keep]]-origin).astype(np.float32).astype(float)
            w = ((fx if dx else 1-fx)*(fy if dy else 1-fy))[keep]
            total[keep] += w
            accumulated[keep] += w[:,None]*q
        q = accumulated / np.where(total>0,total,1)[:,None]
        accepted = (total>0)&(np.linalg.norm(q-(material-origin),axis=1)<=radius)&np.all(
            (uv>=-.5)&(uv<np.array([width,height])-.5),axis=1)
        output = truth.copy()
        output[accepted] = (q[accepted,0]+origin[0]+1)/2
        yield (label, len(ids), int(accepted.sum()), np.linalg.norm(uv-reference_uv, axis=1).mean(),
               np.abs(output-truth).mean())


def edge_weights(signal, kernel, offset, split_ids):
    pixels = np.arange(8)
    distance = pixels[None, :] - pixels[:, None]
    separation = abs(distance - offset)
    if kernel == "nearest":
        weights = (separation < 0.5).astype(float)
    elif kernel == "bilinear":
        weights = np.maximum(0, 1 - separation)
    elif kernel == "gaussian":
        weights = np.exp(-0.5 * separation ** 2) * (abs(distance - math.floor(offset)) <= 2)
    else:
        raise ValueError(f"Unknown kernel: {kernel}")
    if split_ids:
        weights *= signal[None, :] == signal[:, None]
    weights /= weights.sum(axis=1, keepdims=True)
    return weights


def edge_profiles(split_ids=False, kernel="gaussian", falcor_blend=False, *,
                  ema=None, window=None, jitter=False, clamp=False):
    if sum([ema is not None, window is not None, falcor_blend]) > 1:
        raise ValueError("Choose one temporal blend")
    signal = (np.arange(8) >= 4).astype(float)
    profile = signal.copy()
    history = [signal.copy()]
    padded = np.pad(signal, 1, mode="edge")
    neighbors = np.lib.stride_tricks.sliding_window_view(padded, 3)
    for t in range(33):
        if t in (0, 1, 2, 4, 8, 16, 32):
            yield t, profile[4] - profile[3], np.abs(profile - signal).mean()
        # Phases -0.25, +0.25; the history coordinate includes current minus previous phase.
        phase_delta = (0.5 if t % 2 == 0 else -0.5) if jitter else 0
        weights = edge_weights(signal, kernel, 0.2 + phase_delta, split_ids)
        if window is not None:
            # Carry the individual surviving observations, then drop the oldest.
            history = [weights @ sample for sample in history[-(window-1):]] if window > 1 else []
            history.append(signal.copy())
            profile = np.mean(history, axis=0)
            continue
        previous = weights @ profile
        if clamp:
            previous = np.clip(previous, neighbors.min(axis=1), neighbors.max(axis=1))
        fresh = 1 / (t + 2) if ema is None else ema
        if falcor_blend:
            # Falcor SVGF illumination blend only, with the default alpha floor.
            fresh = max(0.05, 1 / min(32, t + 2))
        profile = (1 - fresh) * previous + fresh * signal


def moving_shadow(receiver_speed, light_speed, alpha=0.2, width=1920):
    """Direct-light visibility along a 64-unit orthographic crop, invariant across rows."""
    pixel_width = 64 / width
    pixels = (np.arange(width) + 0.5) * pixel_width - 32
    histories = {}
    for t in range(21):
        step = min(t, 12)
        # Receiver z=0, opaque strip z=1, point light z=2. Test the light ray at z=1.
        x_light = step * light_speed
        truth = (np.abs((pixels + x_light) / 2) > 2).astype(float)
        for rule, velocity in (("screen", 0), ("surface", receiver_speed), ("shadow", -light_speed)):
            if t == 0:
                histories[rule] = truth.copy()
            else:
                shift = velocity if t <= 12 else 0
                previous = np.interp(pixels - shift, pixels, histories[rule], left=np.nan, right=np.nan)
                material_shift = receiver_speed if t <= 12 else 0
                invalid = np.isnan(previous) | (abs(shift-material_shift) > pixel_width)
                histories[rule] = np.where(invalid, truth, alpha * truth + (1-alpha) * previous)
            if t in (12, 16, 20):
                yield t, rule, float(np.mean(np.abs(histories[rule] - truth)))


if __name__ == "__main__":
    for speed in (0.25, 1):
        for schedule, age, rates in temporal_coverage(speed):
            print("Temporal coverage", speed, "degrees/frame", schedule, "through age", age,
                  "whole-frame % at 1, 2, 3 layers", rates.tolist())
    for offset in OFFSETS:
        for multiview, view in ((False, "Primary"), (True, "Cubemap")):
            for gap in (0, 1):
                total, matches = frame_coverage((VERTICES, TRIANGLES), 128, offset,
                                                gap=gap, multiview=multiview)
                print(view, "yaw change", 15-offset, "depth gap", gap,
                      "matches at 1, 2, 3 layers", matches.tolist(), "of", total)
                strict = frame_match_masks((VERTICES, TRIANGLES), 128, offset, gap=gap,
                                          multiview=multiview, spatial_pixels=1)
                print(view, "yaw change", 15-offset, "depth gap", gap,
                      "within one current pixel width (%)", 100 * strict.mean(axis=(1, 2)))
    for name,mesh,prev,curr in (("cube",(VERTICES,TRIANGLES),-15,15),
                                ("star",star_mesh(),-15,15),
                                ("channel",channel_mesh(),45-TANGENT_YAW,-TANGENT_YAW)):
        for gap in (0,1):
            print("Whole frame",name,"gap",gap,frame_coverage(mesh,128,prev,curr,gap))
    for size, offsets in ((128, OFFSETS), ((1920, 1080), (-15, 15))):
        for offset, counts, accepted, mae in enclosed_orbit(size, offsets):
            print("Enclosed orbit", size, offset, "walls/floor/ceiling:", counts.tolist(),
                  "nearest accepted:", accepted, "room MAE:", mae)
    for label, speeds in (("static", (0, 0)), ("moving receiver", (1, 0)),
                          ("moving light", (0, 1)), ("both moving", (1, 1))):
        print(label, "frame, lookup, visibility MAE")
        for row in moving_shadow(*speeds):
            print(*row)
    for motion in ("static", "translation", "rotation", "bend"):
        for offsets in ((15, 15), (-15, 15)):
            print("Animated cube:", motion, offsets, "visible, eligible, mean endpoint error (px), MAE")
            for measurement in animated_cube(motion, *offsets):
                print(*measurement)
    print("Two-layer separation: model, gap, matches/visible, matches/target; unrestricted layer counts")
    for name,mesh,face,group,prev,curr in [
        ("cube", (VERTICES, TRIANGLES), 5, 2, -15, 15),
        ("star", star_mesh(), STAR_FACE, 3, -15, 15),
        ("channel", channel_mesh(), 4, 2, 45-TANGENT_YAW, -TANGENT_YAW),
    ]:
        for gap in (0, .25, .5, 1):
            for all_visible in (True, False):
                row,counts,_,_ = orbit_measurement(128, prev, mesh, face, all_visible,
                                                   group, curr, gap)
                print(name, gap, "all" if all_visible else "target", row[3], row[1],
                      counts if gap == 0 else "")
    for size in (64, 128):
        for offset in OFFSETS:
            for all_visible in (False, True):
                row, counts, policies, _ = orbit_measurement(size, offset, star_mesh(), STAR_FACE, all_visible, 3)
                print("Star", size, "all visible" if all_visible else "target", row, counts, policies)
    for size in (64, 128, (1920, 1080)):
        width, height = (size, size) if isinstance(size, int) else size
        print(f"Cube {width} x {height}: yaw offset, targets, 5x5 front, 5x5 either layer, "
              "nearest front correct, wrong, empty, validated bilinear front")
        for all_visible in (False, True):
            print("All visible" if all_visible else "Positive-x face", "(last column: unchecked output MAE)")
            for row in cube_coverage(size, all_visible):
                print(*row)
