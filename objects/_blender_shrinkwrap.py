"""
Merge every mesh in a USD file into a single outward-facing collision mesh.

Runs INSIDE Blender's bundled Python via `bpy` — invoked headlessly by
objects/simplify_collision.py, never imported directly. Do not import pxr/
Isaac Sim modules here; this process has no access to that environment.

Usage (called via subprocess, not run manually):
    blender --background --factory-startup --python objects/_blender_shrinkwrap.py -- \\
        --usd_in <path> --out <path> --method {voxel,shrinkwrap} --voxel-size <float> \\
        --import-scale <float>

Pipeline (--method voxel, the default):
    1. Import the USD (fresh, factory-startup scene — no default cube).
    2. Solidify + voxel-remesh each part INDIVIDUALLY, then boolean-union the
       already-solid, already-watertight results together (see
       solidify_and_remesh_each_part_then_union()). NOT "join everything, then
       voxel-remesh the joined mesh" — Blender's VOXEL Remesh modifier
       (OpenVDB mesh->volume) is prone to blowing up to tens of GB of real RSS
       within ~1-2s whenever its input has more than one disconnected mesh
       island, *regardless* of voxel_size,
       solidify_thickness, topology cleanliness (even a clean boolean union of
       the raw parts still triggers it), or mesh attributes — confirmed by
       direct experiment on a real multi-part asset that reliably reproduced
       the blowup. Each part alone never does. Remeshing per-part sidesteps
       that failure mode entirely while still discarding each part's own
       concealed interior detail (e.g. a drawer cavity) by construction, the
       same way a single joined remesh would.

Pipeline (--method shrinkwrap):
    Join all parts, then wrap a low-poly icosphere over the joined mesh from
    the outside. Not affected by the voxel multi-island issue (no SDF grid
    involved) but gives a coarser, more convex-looking proxy — kept as an
    escape hatch (see collision_proxy.py's automatic fallback) for objects
    where even the per-part-remesh-then-union voxel pipeline fails.
"""
import sys
import argparse

import bpy
from mathutils import Vector


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--usd_in", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--method", choices=["voxel", "shrinkwrap"], default="voxel")
    parser.add_argument("--voxel-size", type=float, default=0.01)
    parser.add_argument("--solidify-thickness", type=float, default=0.01)
    parser.add_argument(
        "--import-scale", type=float, default=1.0,
        help="Extra scale applied on top of Blender's own metersPerUnit conversion during "
             "import, to correct assets whose transform hierarchy already bakes that same "
             "factor in (see collision_proxy.py's blender_import_scale()). 1.0 = no correction.",
    )
    return parser.parse_args(argv)


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)


def import_parts(usd_in: str, import_scale: float = 1.0):
    """Import `usd_in` and return every mesh object, transform-applied (so each
    part's own geometry is in world space and later modifiers — solidify,
    remesh, boolean — all operate in the same frame)."""
    bpy.ops.wm.usd_import(filepath=usd_in, scale=import_scale)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        print(f"[ERROR] no mesh objects found in {usd_in}", file=sys.stderr)
        sys.exit(1)

    for o in meshes:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.select_all(action="DESELECT")
    return meshes


def solidify_part(obj, thickness: float):
    """Furniture parts are usually open shells (thin panels with no back face),
    not closed volumes — almost every edge can be non-manifold. Voxel remesh's
    inside/outside SDF fill falls apart on that input and fragments into many
    tiny disconnected blobs instead of one solid. Giving the part real
    thickness first fixes this at the source."""
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    mod = obj.modifiers.new(name="Solidify", type="SOLIDIFY")
    mod.thickness = thickness
    mod.offset = 0.0
    bpy.ops.object.modifier_apply(modifier=mod.name)


def print_extent(obj, voxel_size: float, label: str = "joined mesh"):
    """Print `obj`'s world-space bounding box and the voxel grid `voxel_size`
    implies for it, right before a remesh runs. Blender's REMESH modifier
    allocates roughly dx/voxel_size * dy/voxel_size * dz/voxel_size cells, so
    this is the number to check if a remesh's memory looks wrong — e.g. a
    mismatched --import-scale (see collision_proxy.py's blender_import_scale())
    can leave the mesh 1/meters_per_unit times too big here even though
    voxel_size itself looks reasonable. NOTE: a reasonable cell count here does
    NOT rule out the multi-island voxel blowup described in this file's module
    docstring — that one is independent of grid size."""
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs, ys, zs = zip(*[(c.x, c.y, c.z) for c in corners])
    dx, dy, dz = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
    nx, ny, nz = dx / voxel_size, dy / voxel_size, dz / voxel_size
    print(
        f"[EXTENT] {label} bbox = {dx:.4f} x {dy:.4f} x {dz:.4f} m, "
        f"voxel_size = {voxel_size:g} m -> grid ~= {nx:.0f} x {ny:.0f} x {nz:.0f} "
        f"(~{nx * ny * nz:,.0f} cells)",
        flush=True,
    )


def remesh_shrinkwrap(obj, voxel_size: float):
    """Wrap a low-poly icosphere proxy over the joined mesh from the outside."""
    bounds = [obj.matrix_world @ v.co for v in obj.data.vertices]
    if not bounds:
        print("[ERROR] joined mesh has no vertices", file=sys.stderr)
        sys.exit(1)
    xs, ys, zs = zip(*bounds)
    cx, cy, cz = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, (min(zs) + max(zs)) / 2
    radius = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)) / 2 * 1.05

    bpy.ops.mesh.primitive_ico_sphere_add(
        subdivisions=4, radius=max(radius, 1e-4), location=(cx, cy, cz)
    )
    proxy = bpy.context.active_object

    mod = proxy.modifiers.new(name="Shrinkwrap", type="SHRINKWRAP")
    mod.wrap_method = "PROJECT"
    mod.use_negative_direction = True
    mod.use_positive_direction = True
    mod.target = obj
    bpy.context.view_layer.objects.active = proxy
    bpy.ops.object.modifier_apply(modifier=mod.name)

    # Remove the now-unused joined source mesh; keep only the wrapped proxy.
    bpy.data.objects.remove(obj, do_unlink=True)
    proxy.name = "CollisionProxy"
    return proxy


def solidify_and_remesh_each_part_then_union(usd_in: str, voxel_size: float, solidify_thickness: float,
                                              import_scale: float):
    """Solidify + voxel-remesh each part fully, one part at a time, then
    boolean-union the results — see module docstring for why NOT to join
    first and voxel-remesh the joined multi-island mesh directly.

    Deliberately one flat function (not decomposed into import/solidify/remesh
    helpers called per-object from main()) — an earlier, more "structured"
    version of this same sequence of operations reproduced the exact multi-GB
    blowup this function exists to avoid, on the very first part, even though
    every individual operation was identical; the cause was never pinned down
    (tried: matching object-selection state, matching solidify/remesh
    interleaving order — neither alone fixed it). This flat form is the one
    that was actually verified not to blow up, by direct experiment, so it's
    kept exactly as tested rather than risking round-tripping through the
    same refactor again.
    """
    bpy.ops.wm.usd_import(filepath=usd_in, scale=import_scale)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        print(f"[ERROR] no mesh objects found in {usd_in}", file=sys.stderr)
        sys.exit(1)

    remeshed = []
    for o in meshes:
        bpy.context.view_layer.objects.active = o
        o.select_set(True)
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

        mod = o.modifiers.new(name="Solidify", type="SOLIDIFY")
        mod.thickness = solidify_thickness
        mod.offset = 0.0
        bpy.ops.object.modifier_apply(modifier=mod.name)

        print_extent(o, voxel_size, label=f"part {o.name!r}")
        mod = o.modifiers.new(name="Remesh", type="REMESH")
        mod.mode = "VOXEL"
        mod.voxel_size = voxel_size
        mod.use_remove_disconnected = True
        bpy.ops.object.modifier_apply(modifier=mod.name)
        print(f"[PART] {o.name} remeshed -> verts={len(o.data.vertices)} polys={len(o.data.polygons)}",
              flush=True)
        remeshed.append(o)

    if len(remeshed) == 1:
        return remeshed[0]

    base = remeshed[0]
    for other in remeshed[1:]:
        mod = base.modifiers.new(name="Union", type="BOOLEAN")
        mod.operation = "UNION"
        mod.solver = "EXACT"
        mod.object = other
        bpy.context.view_layer.objects.active = base
        result = bpy.ops.object.modifier_apply(modifier=mod.name)
        if "FINISHED" not in result:
            print(f"[WARN] EXACT boolean union of {other.name} into {base.name} didn't finish "
                  f"cleanly, retrying with FAST solver", file=sys.stderr)
            base.modifiers.remove(mod)
            mod = base.modifiers.new(name="Union", type="BOOLEAN")
            mod.operation = "UNION"
            mod.solver = "FAST"
            mod.object = other
            bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.data.objects.remove(other, do_unlink=True)
    return base


def main():
    args = parse_args()
    clear_scene()

    if args.method == "voxel":
        result = solidify_and_remesh_each_part_then_union(
            args.usd_in, args.voxel_size, args.solidify_thickness, args.import_scale,
        )
    else:
        parts = import_parts(args.usd_in, args.import_scale)
        for o in parts:
            solidify_part(o, args.solidify_thickness)
        bpy.ops.object.select_all(action="DESELECT")
        for o in parts:
            o.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        if len(parts) > 1:
            bpy.ops.object.join()
        joined = bpy.context.view_layer.objects.active
        print_extent(joined, args.voxel_size, label="joined mesh")
        result = remesh_shrinkwrap(joined, args.voxel_size)

    if len(result.data.polygons) == 0:
        print("[ERROR] remesh produced an empty mesh", file=sys.stderr)
        sys.exit(1)

    bpy.ops.object.select_all(action="DESELECT")
    result.select_set(True)
    bpy.context.view_layer.objects.active = result

    if args.out.endswith(".usd") or args.out.endswith(".usdc") or args.out.endswith(".usda"):
        bpy.ops.wm.usd_export(filepath=args.out, selected_objects_only=True)
    else:
        bpy.ops.wm.obj_export(filepath=args.out, export_selected_objects=True)

    print(f"[OK] wrote {args.out} ({len(result.data.polygons)} polys)")


if __name__ == "__main__":
    main()
