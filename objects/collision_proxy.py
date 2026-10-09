"""
Build rigid-body + convex-decomposition collision for a prepped object USD.

Called from objects/prep_usd.py when --collision is passed. Stays entirely in
plain pxr.Usd/UsdPhysics (no PhysxSchema, no AppLauncher/omni.usd) — the same
"no Isaac Sim app" constraint objects/prep_usd.py already documents — plus a
headless Blender subprocess for the merge+interior-cleanup step. Do not import
pxr here in a way that requires the app to be running.

add_rigid_body() runs only steps 1-2 below (RigidBodyAPI + mass, no Blender,
no proxy) for objects/prep_usd.py's --rigid-body mode.

Pipeline per object (see add_collision()):
    1. get_existing_mass() / compute_reference_mass() — if the top-level prim
       already has an authored MassAPI mass (hand-tuned, or from an earlier
       prep run), that value is kept as-is; otherwise mass is derived from
       the sum of per-mesh convex-hull volumes of the *render* meshes, in
       world space, times density. Computed before any collision geometry
       changes so an object's mass doesn't drift when its collision proxy is
       swapped in for something smaller/simpler.
    2. apply_rigid_body()        — RigidBodyAPI + an explicit MassAPI mass on
       the top-level prim only (explicit mass overrides PhysX's density x
       collision-volume computation, so it stays correct regardless of what
       the collision proxy's own volume happens to be).
    3. build_collision_mesh()    — subprocess out to Blender's
       _blender_shrinkwrap.py, which joins every render mesh into one and
       voxel-remeshes it into a single watertight outer shell, discarding
       concealed interior detail (drawer/microwave cavities, cushion creases)
       by construction. This one Blender call is both the "merge as a copy"
       and the "remove interior geometry" step. Skipped entirely when the
       object has exactly one render mesh (see add_collision()) — there's
       nothing to join or strip between parts, so the proxy is built from
       that mesh's own geometry instead, untouched by solidify/voxel-remesh.
    4. write_collision_proxy()   — imports that mesh back in as a new
       invisible (purpose=guide) sibling prim with convexDecomposition
       collision. Render meshes are left untouched (still fully detailed,
       still visible); any collision APIs already on them are stripped so
       only the proxy contributes collision.

Convex-decomposition tuning (hull count, error %, min thickness) lives on
PhysxSchema.PhysxConvexDecompositionCollisionAPI, which needs the app running
to *import* — out of scope here. errorPercentage and maxConvexHulls are the
two knobs we still tune: their applied-schema token and namespaced attributes
are authored by hand (see write_collision_proxy()), matching what PhysxSchema
would author, so the app is never required. Everything else on that schema
keeps PhysX's defaults.
"""
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BLENDER_SCRIPT = Path(__file__).resolve().parent / "_blender_shrinkwrap.py"

DEFAULT_DENSITY = 1000.0  # kg/m^3, matches the old preprocess_objects.py's default
DEFAULT_ERROR_PERCENTAGE = 0.25  # PhysxConvexDecompositionCollisionAPI default is 10
DEFAULT_MAX_CONVEX_HULLS = 64  # PhysxConvexDecompositionCollisionAPI default is 32
DEFAULT_MAX_MEMORY_GB = 40.0  # cap on the blender subprocess's virtual memory, see build_collision_mesh()
PROXY_NAME = "CollisionProxy"


def _limit_memory(max_memory_gb: float):
    """Return a preexec_fn that caps the child process's address space (RLIMIT_AS)
    to `max_memory_gb`, applied via subprocess.run(preexec_fn=...) right after fork,
    before Blender's exec — so a remesh on an unexpectedly heavy mesh fails with a
    clean MemoryError/allocation failure in the child instead of the OS OOM-killer
    reclaiming RAM from the rest of the machine (and killing this process with an
    unhelpful SIGKILL/-9 in the process).
    """
    max_bytes = int(max_memory_gb * (1024 ** 3))

    def _set_limit():
        resource.setrlimit(resource.RLIMIT_AS, (max_bytes, max_bytes))

    return _set_limit


def find_top_level_prim(stage):
    """Return the object's single root prim (excludes /physicsScene), matching
    the convention already used throughout the old preprocess_objects.py."""
    default_prim = stage.GetDefaultPrim()
    if default_prim and default_prim.IsValid():
        return default_prim
    root_children = [p for p in stage.GetPseudoRoot().GetChildren() if p.GetName() != "physicsScene"]
    return root_children[0] if root_children else None


def _already_in_metres(xform: np.ndarray, meters_per_unit: float) -> bool:
    """True if `xform` (a prim's local-to-world matrix) already bakes in a Scale
    xformOp equal to `meters_per_unit` — some export tools do this *in addition*
    to authoring the stage's real metersPerUnit, so world-space points computed
    from the transform alone (no further scaling) already land in true metres;
    multiplying by meters_per_unit again would double-apply the conversion and
    shrink the object by another factor of meters_per_unit on top of correct.
    Shared by _world_points() (so mass/extent stay correct) and
    blender_import_scale() (so the Blender remesh subprocess sees the same
    real-world size, rather than re-deriving it independently and disagreeing)."""
    matrix_scale = np.linalg.norm(xform[0, :3])
    return meters_per_unit < 1.0 and np.isclose(matrix_scale, meters_per_unit, atol=1e-3)


def _world_points(prim, meters_per_unit: float, time_code):
    """World-space points for a single mesh prim, in metres. Mirrors the
    unit-handling in the old preprocess_objects.py's compute_dimensions()."""
    from pxr import UsdGeom

    pts_attr = UsdGeom.PointBased(prim).GetPointsAttr().Get(time_code)
    if not pts_attr:
        return None
    xform = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time_code))
    pts = np.array(pts_attr)
    pts_w = (np.column_stack((pts, np.ones(len(pts)))) @ xform)[:, :3]
    if not _already_in_metres(xform, meters_per_unit):
        pts_w = pts_w * meters_per_unit  # matrix not already in metres
    return pts_w


def blender_import_scale(top_prim, meters_per_unit: float) -> float:
    """Correction factor for Blender's `wm.usd_import(..., scale=...)` so the
    mesh Blender remeshes lands at the same true-world-metres size _world_points()
    already computes for mass/extent, instead of Blender silently disagreeing.

    Blender's own `apply_unit_conversion_scale` (on by default) always multiplies
    the imported geometry by the stage's metersPerUnit — correct *unless* the
    asset already bakes that same factor into an explicit Scale xformOp in its
    prim hierarchy (see _already_in_metres()), in which case Blender double-applies
    it and imports the object 1/meters_per_unit times too small (e.g. a real
    ~0.5m object with metersPerUnit=0.01 comes in at ~5mm). That mismatch doesn't
    just mis-scale the result — solidify_thickness/voxel_size are specified in
    real metres, so applying them to a mesh that's 100x too small produces
    self-intersecting, wildly-oversized-relative-to-the-mesh geometry that can
    blow up the voxel remesh's memory use.
    """
    from pxr import Usd, UsdGeom

    xform = np.array(UsdGeom.Xformable(top_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    if _already_in_metres(xform, meters_per_unit):
        return 1.0 / meters_per_unit
    return 1.0


def find_render_meshes(top_prim):
    """Return every render mesh prim under `top_prim` (excludes the collision
    proxy itself, if one already exists from a prior run). Shared by the
    single-mesh-skip check in add_collision() and compute_reference_mass()'s
    volume summation."""
    from pxr import Usd, UsdGeom

    return [
        p for p in Usd.PrimRange(top_prim, Usd.TraverseInstanceProxies())
        if p.IsA(UsdGeom.Mesh) and p.GetName() != PROXY_NAME
    ]


def _mesh_world_data(prim, meters_per_unit: float, time_code):
    """World-space (points, face_vertex_counts, face_vertex_indices) for a
    single mesh prim, in metres — the same proxy_data shape build_collision_mesh()
    returns from Blender, so it can be written by write_collision_proxy() either way."""
    from pxr import UsdGeom

    pts_w = _world_points(prim, meters_per_unit, time_code)
    if pts_w is None:
        return None
    mesh = UsdGeom.Mesh(prim)
    counts = list(mesh.GetFaceVertexCountsAttr().Get(time_code) or [])
    indices = list(mesh.GetFaceVertexIndicesAttr().Get(time_code) or [])
    return pts_w, counts, indices


def compute_reference_mass(stage, top_prim, density: float = DEFAULT_DENSITY) -> float:
    """Sum convex-hull volumes of every render mesh under `top_prim` (world
    space, metres) and multiply by density. This approximates what PhysX
    would previously have derived from per-mesh convexHull collision, so
    authoring an explicit mass from this keeps mass stable even after the
    collision geometry is later replaced with a simplified proxy.
    """
    from pxr import Usd, UsdGeom
    import trimesh

    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    time_code = Usd.TimeCode.Default()

    total_volume = 0.0
    for prim in find_render_meshes(top_prim):
        pts = _world_points(prim, meters_per_unit, time_code)
        if pts is None or len(pts) < 4:
            continue
        try:
            total_volume += trimesh.PointCloud(pts).convex_hull.volume
        except Exception as exc:
            print(f"   [WARN] convex hull failed for {prim.GetPath()}: {exc}")

    existing_density = None
    if top_prim.HasAttribute("physics:density"):
        val = top_prim.GetAttribute("physics:density").Get()
        if val:
            existing_density = float(val)

    return total_volume * (existing_density if existing_density else density)


def get_existing_mass(top_prim) -> float | None:
    """Return `top_prim`'s already-authored physics:mass, if any (from a prior
    MassAPI application — hand-tuned or from an earlier prep run), else None.
    Mirrors the physics:density check in compute_reference_mass()."""
    from pxr import UsdPhysics

    if not top_prim.HasAPI(UsdPhysics.MassAPI):
        return None
    val = UsdPhysics.MassAPI(top_prim).GetMassAttr().Get()
    return float(val) if val else None


def apply_rigid_body(stage, top_prim, mass: float, dry_run: bool = True):
    """Strip stray RigidBodyAPI from descendants, then apply RigidBodyAPI and
    an explicit mass to `top_prim` only. An authored mass overrides PhysX's
    density x collision-volume computation, so it survives collision changes.
    """
    from pxr import Usd, UsdPhysics

    stripped = []
    for prim in Usd.PrimRange(top_prim):
        if prim == top_prim:
            continue
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            stripped.append(str(prim.GetPath()))
            if not dry_run:
                prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
    if stripped:
        print(f"   [RIGID BODY] stripped stray RigidBodyAPI from: {stripped}")

    verb = "would apply" if dry_run else "applying"
    print(f"   [RIGID BODY] {verb} RigidBodyAPI + explicit mass={mass:.4f}kg to {top_prim.GetPath()}")
    if not dry_run:
        UsdPhysics.RigidBodyAPI.Apply(top_prim)
        UsdPhysics.MassAPI.Apply(top_prim).CreateMassAttr(mass)


def resolve_mass(stage, top_prim, density: float = DEFAULT_DENSITY,
                 max_mass: float = None) -> float:
    """Settle the kg value to author on `top_prim`: an already-authored mass wins
    (hand-tuned, or from an earlier prep run), else it's derived from render-mesh
    volume x density; either way `max_mass`, if given, caps it.

    Shared by add_collision() and add_rigid_body() so both modes put the same
    number on the same object — the mass doesn't depend on whether a collision
    proxy was built in the same run.
    """
    existing_mass = get_existing_mass(top_prim)
    if existing_mass:
        mass = existing_mass
        print(f"  [MASS] using existing authored mass: {mass:.4f} kg")
    else:
        mass = compute_reference_mass(stage, top_prim, density=density)
        print(f"  [MASS] reference mass from render meshes: {mass:.4f} kg")
    if max_mass is not None and mass > max_mass:
        print(f"  [MASS] capping {mass:.4f} kg to --max-mass={max_mass:.4f} kg")
        mass = max_mass
    return mass


def add_rigid_body(
    usd_path: str,
    dry_run: bool = True,
    density: float = DEFAULT_DENSITY,
    max_mass: float = None,
) -> tuple[str, float | None]:
    """Add RigidBodyAPI + an explicit mass to a single object USD's top-level
    prim, and nothing else — steps 1-2 of add_collision()'s pipeline without
    step 3-4's Blender remesh and collision proxy. Same contract as
    add_collision(): writes back to `usd_path` itself, doesn't write under
    --dry-run, returns `(usd_path, mass)` with `mass` None only on the
    early-outs where the stage/prim couldn't be read.

    This is what objects/prep_usd.py's --rigid-body runs. It exists because
    without it, a prep run that isn't --collision authors no physics at all:
    an asset that's already clean (nothing for clean_stage()/
    remove_articulations() to strip) comes out byte-identical to its backup,
    so it spawns in Isaac Sim as static geometry that never falls or reacts.
    Needs no Blender, so it's also the way to make a heavy or awkward asset
    dynamic when its collision proxy build is too expensive or still untuned.

    Collision already on the render meshes (the asset's own, or a proxy from an
    earlier --collision run) is deliberately left alone — a rigid body with no
    collision geometry at all just falls through the ground plane, so unlike
    write_collision_proxy(), this mode has no better collision to replace it
    with. Objects that have none to begin with get a warning here; they need a
    --collision run to be usable.

    (`apply_rigid_body()` above is the stage-level helper this wraps — it
    mutates an open stage; this opens, computes the mass, and exports.)
    """
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    if not stage:
        print(f"  [skip] could not open: {usd_path}")
        return usd_path, None

    top_prim = find_top_level_prim(stage)
    if not top_prim:
        print(f"  [skip] no top-level prim found: {usd_path}")
        return usd_path, None

    mass = resolve_mass(stage, top_prim, density=density, max_mass=max_mass)
    apply_rigid_body(stage, top_prim, mass, dry_run=dry_run)

    if not any(prim.HasAPI(UsdPhysics.CollisionAPI) for prim in Usd.PrimRange(top_prim)):
        print(f"   [WARN] {top_prim.GetPath()} has no collision geometry anywhere — as a rigid "
              f"body with nothing to collide with it will fall through the ground. Run with "
              f"--collision to build a proxy for it.")

    if dry_run:
        print(f"  [RIGID BODY] no collision proxy written (--rigid-body, not --collision)")
        return usd_path, mass

    stage.GetRootLayer().Export(usd_path)
    print(f"  saved \u2192 {usd_path}")
    return usd_path, mass


def find_blender(blender_bin: str = None) -> str:
    candidate = blender_bin or shutil.which("blender")
    if not candidate:
        raise RuntimeError(
            "Could not find a `blender` executable. Install Blender or pass --blender-bin "
            "explicitly (this repo has been tested against /snap/bin/blender)."
        )
    return candidate


def build_collision_mesh(usd_path: str, blender_bin: str, voxel_size: float, method: str = "voxel",
                          solidify_thickness: float = None, max_memory_gb: float = DEFAULT_MAX_MEMORY_GB,
                          import_scale: float = 1.0):
    """Subprocess out to _blender_shrinkwrap.py to merge every render mesh in
    `usd_path` and voxel-remesh (or shrinkwrap) it into one watertight outer
    shell. Returns (world_space_points, face_vertex_counts, face_vertex_indices)
    for the resulting single mesh.

    `solidify_thickness` defaults to `voxel_size` when not given: it must
    stay roughly >= voxel_size, since (1) making it much smaller than the
    remesh's own grid resolution buys nothing — voxel remesh rounds any
    thinner feature back up to ~voxel_size anyway — and (2) too small can
    let thin, open (non-manifold) parts fragment during voxel remesh again,
    which solidifying into a closed volume first is there to prevent (see
    import_and_join()'s comment in _blender_shrinkwrap.py).

    `max_memory_gb` caps the blender subprocess's address space (see
    _limit_memory()) — without it, an object with an unexpectedly heavy mesh
    (or a voxel_size too small for its scale) lets Blender's voxel remesh
    grow unbounded and can pressure the whole machine's RAM instead of just
    failing this one object.

    `import_scale` corrects Blender's own unit conversion so the mesh it
    remeshes lands at the same true-world-metres size the rest of this
    pipeline uses — see blender_import_scale().
    """
    from pxr import Usd, UsdGeom

    if solidify_thickness is None:
        solidify_thickness = voxel_size

    with tempfile.TemporaryDirectory(prefix="collision_proxy_") as tmpdir:
        out_path = str(Path(tmpdir) / "proxy.usd")
        cmd = [
            blender_bin, "--background", "--factory-startup", "--python", str(BLENDER_SCRIPT), "--",
            "--usd_in", usd_path, "--out", out_path,
            "--method", method, "--voxel-size", str(voxel_size),
            "--solidify-thickness", str(solidify_thickness),
            "--import-scale", str(import_scale),
        ]
        print(f"   [PROXY] running blender {method} remesh "
              f"(voxel_size={voxel_size}, solidify_thickness={solidify_thickness}, "
              f"import_scale={import_scale:g}, max_memory={max_memory_gb:g}GB)...")
        result = subprocess.run(cmd, capture_output=True, text=True, preexec_fn=_limit_memory(max_memory_gb))
        if result.returncode != 0:
            print(result.stdout)
            print(result.stderr, file=sys.stderr)
            if result.returncode < 0:
                sig = -result.returncode
                hint = " — likely hit the memory cap (raise --max-memory-gb if this object " \
                       "genuinely needs more) or was OOM-killed" if sig in (9, 11) else ""
                raise RuntimeError(
                    f"Blender collision-proxy build failed for {usd_path}: "
                    f"killed by signal {sig}{hint}"
                )
            raise RuntimeError(f"Blender collision-proxy build failed for {usd_path}")

        proxy_stage = Usd.Stage.Open(out_path)
        if not proxy_stage:
            raise RuntimeError(f"Could not open blender output: {out_path}")
        mesh_prim = next((p for p in proxy_stage.Traverse() if p.IsA(UsdGeom.Mesh)), None)
        if not mesh_prim:
            raise RuntimeError(f"No mesh found in blender output: {out_path}")

        mesh = UsdGeom.Mesh(mesh_prim)
        time_code = Usd.TimeCode.Default()
        xform = np.array(UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(time_code))
        pts = np.array(mesh.GetPointsAttr().Get(time_code))
        pts_w = (np.column_stack((pts, np.ones(len(pts)))) @ xform)[:, :3]
        counts = list(mesh.GetFaceVertexCountsAttr().Get(time_code))
        indices = list(mesh.GetFaceVertexIndicesAttr().Get(time_code))
        print(f"   [PROXY] blender produced {len(counts)} faces / {len(pts_w)} verts")
        return pts_w, counts, indices


def write_collision_proxy(
    stage, top_prim, proxy_data, dry_run: bool = True,
    error_percentage: float = DEFAULT_ERROR_PERCENTAGE,
    max_convex_hulls: int = DEFAULT_MAX_CONVEX_HULLS,
):
    """Author the merged/cleaned mesh as an invisible (purpose=guide) sibling
    of `top_prim` with convexDecomposition collision, and strip any collision
    APIs off the original render meshes so only the proxy collides.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    proxy_path = top_prim.GetPath().AppendChild(PROXY_NAME)

    stripped = []
    for prim in Usd.PrimRange(top_prim):
        if not prim.IsA(UsdGeom.Mesh) or prim.GetPath() == proxy_path:
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.MeshCollisionAPI):
            stripped.append(str(prim.GetPath()))
            if not dry_run:
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    prim.RemoveAPI(UsdPhysics.CollisionAPI)
                if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    prim.RemoveAPI(UsdPhysics.MeshCollisionAPI)
    if stripped:
        print(f"   [PROXY] stripped collision from render meshes: {stripped}")

    if dry_run:
        print(
            f"   [PROXY] would write invisible collision mesh at {proxy_path} "
            f"(convexDecomposition, errorPercentage={error_percentage}, maxConvexHulls={max_convex_hulls})"
        )
        return

    points, counts, indices = proxy_data

    # Author points relative to top_prim's own world transform, since the
    # proxy is a plain child of top_prim with no xform of its own.
    time_code = Usd.TimeCode.Default()
    top_world = np.array(UsdGeom.Xformable(top_prim).ComputeLocalToWorldTransform(time_code))
    top_world_inv = np.linalg.inv(top_world)
    pts_h = np.column_stack((points, np.ones(len(points))))
    local_pts = (pts_h @ top_world_inv)[:, :3]

    mesh = UsdGeom.Mesh.Define(stage, proxy_path)
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in local_pts])
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(mesh.ComputeExtent(mesh.GetPointsAttr().Get()))
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdGeom.Imageable(mesh).CreateVisibilityAttr(UsdGeom.Tokens.invisible)

    proxy_prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(proxy_prim)
    UsdPhysics.MeshCollisionAPI.Apply(proxy_prim).CreateApproximationAttr().Set(UsdPhysics.Tokens.convexDecomposition)

    # PhysxConvexDecompositionCollisionAPI's errorPercentage/maxConvexHulls,
    # authored by hand (applied-schema token + namespaced attributes) so this
    # stays importable without PhysxSchema / the app running — see module
    # docstring.
    proxy_prim.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
    proxy_prim.CreateAttribute(
        "physxConvexDecompositionCollision:errorPercentage", Sdf.ValueTypeNames.Float
    ).Set(error_percentage)
    proxy_prim.CreateAttribute(
        "physxConvexDecompositionCollision:maxConvexHulls", Sdf.ValueTypeNames.Int
    ).Set(max_convex_hulls)

    print(
        f"   [PROXY] wrote {proxy_path} ({len(counts)} faces, convexDecomposition, "
        f"errorPercentage={error_percentage}, maxConvexHulls={max_convex_hulls})"
    )


def add_collision(
    usd_path: str,
    dry_run: bool = True,
    voxel_size: float = 0.01,
    density: float = DEFAULT_DENSITY,
    blender_bin: str = None,
    method: str = "voxel",
    error_percentage: float = DEFAULT_ERROR_PERCENTAGE,
    solidify_thickness: float = None,
    max_convex_hulls: int = DEFAULT_MAX_CONVEX_HULLS,
    max_memory_gb: float = DEFAULT_MAX_MEMORY_GB,
    max_mass: float = None,
) -> tuple[str, float | None]:
    """Add RigidBodyAPI + explicit mass + an invisible convex-decomposition
    collision proxy to a single object USD. Always writes back to `usd_path`
    itself (so the prepped file keeps the original name — see
    objects/prep_usd.py's module docstring); doesn't write under --dry-run.

    Returns `(usd_path, mass)` — `usd_path` unchanged, and `mass` the kg
    value authored (or that would be authored, under --dry-run — it's
    computed up front, before any write). `mass` is None on the early-out
    paths where the stage/prim/mesh couldn't even be read, so no mass was
    ever computed.

    `max_mass`, if given, caps the mass actually authored (whether it came
    from an existing authored mass or was derived from render-mesh volume x
    density) — so a single implausibly heavy/dense asset doesn't get an
    outsized mass.

    When the object has exactly one render mesh, the join+solidify+voxel-remesh
    pipeline (see _blender_shrinkwrap.py) is skipped entirely — there's nothing
    to join and no concealed interior between separate parts to strip, so
    running it would only risk fattening thin features (e.g. a handle) for no
    benefit. The proxy is built directly from that mesh's own geometry instead.
    """
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(usd_path)
    if not stage:
        print(f"  [skip] could not open: {usd_path}")
        return usd_path, None

    top_prim = find_top_level_prim(stage)
    if not top_prim:
        print(f"  [skip] no top-level prim found: {usd_path}")
        return usd_path, None

    meters_per_unit = UsdGeom.GetStageMetersPerUnit(stage)
    import_scale = blender_import_scale(top_prim, meters_per_unit)
    if import_scale != 1.0:
        print(f"  [UNITS] {top_prim.GetPath()} already bakes metersPerUnit={meters_per_unit:g} into its "
              f"own transform — correcting blender's import by {import_scale:g}x so voxel_size/"
              f"solidify_thickness apply at the object's real size")

    mass = resolve_mass(stage, top_prim, density=density, max_mass=max_mass)
    apply_rigid_body(stage, top_prim, mass, dry_run=dry_run)

    render_meshes = find_render_meshes(top_prim)
    skip_remesh = len(render_meshes) == 1
    resolved_solidify_thickness = solidify_thickness if solidify_thickness is not None else voxel_size

    if skip_remesh:
        print(f"  [PROXY] single mesh found ({render_meshes[0].GetPath()}) — skipping remesh, "
              f"using its geometry directly")

    if dry_run:
        write_collision_proxy(stage, top_prim, proxy_data=None, dry_run=True,
                               error_percentage=error_percentage, max_convex_hulls=max_convex_hulls)
        if not skip_remesh:
            print(f"  [PROXY] would run blender {method} remesh (voxel_size={voxel_size}, "
                  f"solidify_thickness={resolved_solidify_thickness}) on {usd_path}")
        return usd_path, mass

    if skip_remesh:
        proxy_data = _mesh_world_data(render_meshes[0], meters_per_unit, Usd.TimeCode.Default())
        if proxy_data is None:
            print(f"  [skip] single mesh has no points: {render_meshes[0].GetPath()}")
            return usd_path, mass
    else:
        resolved_blender = find_blender(blender_bin)
        try:
            proxy_data = build_collision_mesh(usd_path, resolved_blender, voxel_size, method=method,
                                               solidify_thickness=resolved_solidify_thickness,
                                               max_memory_gb=max_memory_gb, import_scale=import_scale)
        except RuntimeError as e:
            # _blender_shrinkwrap.py's voxel path already remeshes each part individually
            # and unions the results, specifically to avoid the multi-GB blowup Blender's
            # VOXEL Remesh modifier is prone to on multi-island input (see that file's module
            # docstring) — so this should rarely trigger now. Kept as a last-resort net for
            # whatever else can still go wrong (e.g. a part so degenerate even its own
            # individual remesh or the boolean union fails). Shrinkwrap raycasts an icosphere
            # onto the mesh instead of building an SDF grid, so it isn't exposed to voxel's
            # failure modes at all — at the cost of a coarser, more convex-looking proxy.
            if method != "voxel":
                raise
            print(f"  [PROXY] voxel remesh failed ({e}); retrying with --remesh-method shrinkwrap "
                  f"(coarser proxy, but immune to voxel's memory blowup on this geometry)")
            proxy_data = build_collision_mesh(usd_path, resolved_blender, voxel_size, method="shrinkwrap",
                                               solidify_thickness=resolved_solidify_thickness,
                                               max_memory_gb=max_memory_gb, import_scale=import_scale)

    write_collision_proxy(stage, top_prim, proxy_data, dry_run=False,
                           error_percentage=error_percentage, max_convex_hulls=max_convex_hulls)

    stage.GetRootLayer().Export(usd_path)
    print(f"  saved → {usd_path}")
    return usd_path, mass
