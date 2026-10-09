"""
Prepare USD assets for use in Isaac Sim.

Resolves --objs to one or more USD files (a direct path, an object category
looked up in obj_lookup_table.jsonl, or "all" for every category in
CATEGORY_COLLISION_TUNING), then runs the prep pipeline on
each: backing up the original (see backup_usd()), cleaning conflicting prims
(see clean_stage()), removing articulations (see remove_articulations()), and
then whichever physics mode was asked for: --collision adds rigid-body +
convex-decomposition collision (see collision_proxy.add_collision()), while
--rigid-body adds only the RigidBodyAPI + mass part of that, with no Blender
remesh and no collision proxy (see collision_proxy.add_rigid_body()). Each
step's output feeds the next, so the final file reflects every step that ran,
not just the last one.

With neither flag, the run only strips prims — and on an asset that has
nothing to strip that means it's left byte-identical to its backup, no
physics authored, i.e. static geometry in Isaac Sim. main() says so
explicitly at the end of such a run rather than letting it look like the
object was prepped.

The collision step's three cost/quality knobs — maxConvexHulls, the remesh
voxel size, and the mass cap — have no single value that suits every asset, so
they are tuned per object category in CATEGORY_COLLISION_TUNING and can be
overridden per run on the command line (see resolve_tuning()).

Every step writes back to `usd_path` itself — the prepped file always keeps
the original name, so obj_lookup_table.jsonl (and anything else that points
at that name) keeps resolving to the right USD. The untouched original is
preserved as a `backup_<name>` sibling (see backup_usd()), not the other way
around.

Once an object is prepped, its obj_lookup_table.jsonl entry is flagged
`preprocessed: true` (see mark_preprocessed()), the same flag
the old preprocess_objects.py — the older, Isaac-Sim-app-based prep script —
sets. Both scripts prep an asset for simulation, so anything reading that
flag to decide whether an object is ready sees a true answer regardless of
which one did the work. The whole jsonl is rewritten once at the end of the
run, not per object.

Usage:
    # Single USD file
    conda run -n env_isaaclab python objects/prep_usd.py --objs path/to/object.usd

    # All objects in a category
    conda run -n env_isaaclab python objects/prep_usd.py --objs chair

    # Every category that has tuned settings in CATEGORY_COLLISION_TUNING
    conda run -n env_isaaclab python objects/prep_usd.py --objs all --collision

    # Dry-run (just print what would change)
    conda run -n env_isaaclab python objects/prep_usd.py --objs chair --dry-run

    # Skip objects already prepped in a previous run (backup_<name> exists)
    conda run -n env_isaaclab python objects/prep_usd.py --objs chair --skip-existing

    # Rigid body + mass only, no collision proxy (no blender needed) — e.g. for a
    # category with no tuned collision settings yet, or an asset whose proxy is
    # too expensive to build
    conda run -n env_isaaclab python objects/prep_usd.py --objs sofa --rigid-body

    # Also add rigid-body + convex-decomposition collision (needs `blender`
    # on PATH; see objects/collision_proxy.py and objects/_blender_shrinkwrap.py)
    conda run -n env_isaaclab python objects/prep_usd.py --objs chair --collision

    # Override one tuned knob for a run; the rest still come from the category
    conda run -n env_isaaclab python objects/prep_usd.py --objs table --collision --voxel-size 0.006

Note: `conda run -n env_isaaclab` is shown for brevity, but env_isaaclab's activate
hook prompts for a GPU on stdin, which blocks a non-interactive run. Calling that
env's interpreter directly skips activation entirely:
    python objects/prep_usd.py --objs all --collision
"""

import argparse
import shutil
from pathlib import Path

from obj_database import ObjectDatabase
from collision_proxy import (
    add_collision, add_rigid_body, find_top_level_prim, get_existing_mass,
    DEFAULT_DENSITY, DEFAULT_ERROR_PERCENTAGE, DEFAULT_MAX_CONVEX_HULLS, DEFAULT_MAX_MEMORY_GB,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
JSONL_PATH = REPO_ROOT / "objects" / "obj_lookup_table.jsonl"

PRIMS_TO_STRIP = ["/physicsScene", "/Render", "/RenderSettings", "/PhysicsScene"]
BACKUP_PREFIX = "backup_"

# --objs value that expands to every category in CATEGORY_COLLISION_TUNING below.
ALL_CATEGORIES = "all"

# Per-category collision tuning: category -> (max_convex_hulls, voxel_size [m], max_mass [kg]).
#
# Only consulted for --collision runs, and only as a DEFAULT: an explicitly passed
# --max-convex-hulls / --voxel-size / --max-mass always wins, and a category absent
# from here (or with None in that slot) falls back to DEFAULT_MAX_CONVEX_HULLS /
# DEFAULT_VOXEL_SIZE / no cap at all. See resolve_tuning(). It applies to a direct
# --objs <path> too, via that USD's database entry.
#
# max_mass caps what add_collision() authors. Mass is derived as render-mesh volume x
# --density (1000 kg/m^3, i.e. solid water) whenever the asset doesn't author its own,
# so anything hollow or thin-walled -- a plastic flamingo, a pan, a vase -- comes out
# as though cast solid, tens of kg for something you'd lift with two fingers. These
# caps are a plausible upper bound for the heaviest real object of each class; they
# only ever clamp down, so an asset with a sane authored mass is untouched.
#
# Why per category: voxel_size is an absolute length in the object's real metres
# (collision_proxy.add_collision() corrects blender's import scale so it stays that
# regardless of the asset's authored units), so no single value fits the whole
# database -- fine enough to resolve a plate's rim explodes the remesh grid on a 1.9m
# table, since cost grows with (longest_dim / voxel_size)^3. Rules of thumb: keep
# voxel_size around shortest_dim/10 to /20 so the thinnest feature survives, keep
# longest_dim / voxel_size under a few hundred cells so the remesh stays inside
# --max-memory-gb, and raise the hull count for concave classes (a bowl or a slatted
# bench fills in with too few; a broom handle needs very few).
#
# The dimensions in the comments are measured off the actual assets in each category
# (bbox after unit correction) -- re-measure before reusing them on a new asset drop.
CATEGORY_COLLISION_TUNING = {
    # category:           (hulls, voxel, max_mass_kg)  longest dim    shortest dim   meshes
    "bench":             (48, 0.01, 40.0),  # 0.95 - 1.77 m    0.36 - 0.66 m    2-6
    "cookware":          (32, 0.001, 5.0),  # 0.18 - 0.55 m    0.03 - 0.10 m    1-3
    "decor":             (64, 0.001, 5.0),  # 0.06 - 0.73 m    0.04 - 0.51 m    1-12
    "dinnerware":        (32, 0.001, 2.0),  # 0.09 - 0.45 m    0.02 - 0.25 m    1-3
    "kitchen_accessory": (32, 0.001, 5.0),  # 0.20 - 0.67 m    0.09 - 0.44 m    1-9
    "kitchen_tool":      (32, 0.001, 1.0),  # 0.13 - 0.62 m    0.06 - 0.26 m    1-7
    "outdoor_decor":     (32, 0.01, 15.0),  # 0.27 - 0.91 m    0.10 - 0.32 m    1-2
    "statue":            (48, 0.01, 20.0),  # 0.24 - 0.52 m    0.07 - 0.27 m    1-34
    "table":             (32, 0.01, 50.0),  # 0.02 - 1.88 m    0.01 - 0.76 m    1-15
    "tool":              (32, 0.001, 10.0),  # 0.58 - 2.02 m    0.08 - 0.39 m    2-4
}

DEFAULT_VOXEL_SIZE = 0.001  # fallback for categories absent from CATEGORY_COLLISION_TUNING


def clean_stage(usd_path: str, dry_run: bool = True) -> str:
    """Remove conflicting prims from a USD file. Returns the path to read from
    for the next pipeline step (`usd_path`, since this always writes back to
    the file it read from — see module docstring)."""
    from pxr import Usd

    stage = Usd.Stage.Open(usd_path)
    if not stage:
        print(f"  [skip] could not open: {usd_path}")
        return usd_path

    removed = []
    for path in PRIMS_TO_STRIP:
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            removed.append(path)
            if not dry_run:
                stage.RemovePrim(path)

    if removed and not dry_run:
        stage.GetRootLayer().Export(usd_path)
        print(f"  saved → {usd_path}  (removed: {removed})")
    elif removed:
        print(f"  would remove: {removed}  from {usd_path}")
    else:
        print(f"  clean (nothing to remove): {usd_path}")

    return usd_path


def remove_articulations(usd_path: str, dry_run: bool = True) -> str:
    """Remove articulation APIs and joint prims from a USD file. Returns the
    path to read from for the next pipeline step (`usd_path`, since this
    always writes back to the file it read from — see module docstring).

    Uses only plain pxr.Usd/UsdPhysics (no PhysxSchema import) so this stays usable
    without launching the full Isaac Sim app — PhysxSchema is an Omniverse kit
    extension that's only importable once AppLauncher has started the app (see
    the old preprocess_objects.py). The applied-schema-name string check below covers
    PhysxArticulationAPI removal without needing that import.
    """
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    if not stage:
        print(f"  [skip] could not open: {usd_path}")
        return usd_path

    removed = []
    joints_to_remove = []

    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        prim_removed = []
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim_removed.append("UsdPhysics.ArticulationRootAPI")
            if not dry_run:
                prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        for schema_name in ("PhysicsArticulationRootAPI", "PhysxArticulationAPI"):
            if schema_name in prim.GetAppliedSchemas() and schema_name not in prim_removed:
                prim_removed.append(schema_name)
                if not dry_run:
                    prim.RemoveAppliedSchema(schema_name)

        if prim_removed:
            removed.append(f"{prim.GetPath()} [{', '.join(prim_removed)}]")

        if prim.IsA(UsdPhysics.Joint):
            joints_to_remove.append(prim.GetPath())

    for joint_path in joints_to_remove:
        removed.append(f"{joint_path} [Joint prim]")
        if not dry_run:
            stage.RemovePrim(joint_path)

    if removed and not dry_run:
        stage.GetRootLayer().Export(usd_path)
        print(f"  saved → {usd_path}  (removed: {removed})")
    elif removed:
        print(f"  would remove: {removed}  from {usd_path}")
    else:
        print(f"  clean (nothing to remove): {usd_path}")

    return usd_path


def backup_usd(usd_path: Path, dry_run: bool) -> Path:
    """Copy the original USD file to a `backup_<name>` sibling in the same folder,
    if not already present. This is the only copy of the pristine, un-prepped
    asset — every prep step writes back to `usd_path` itself so its name (and
    obj_lookup_table.jsonl's reference to it) never changes.

    If the backup already exists, `usd_path` is assumed to be a previously
    prepped file (possibly re-run with different flags), so it's restored
    from the backup before the pipeline runs again — reruns always start
    from the pristine original, not from whatever prep left behind."""
    backup_path = usd_path.with_name(BACKUP_PREFIX + usd_path.name)

    if backup_path.exists():
        if dry_run:
            print(f"  backup exists, would restore original from → {backup_path}")
        else:
            shutil.copy2(backup_path, usd_path)
            print(f"  restored original from → {backup_path}")
        return backup_path

    if dry_run:
        print(f"  would back up → {backup_path}")
    else:
        shutil.copy2(usd_path, backup_path)
        print(f"  backed up → {backup_path}")

    return backup_path


def resolve_objs(objs: str, db: ObjectDatabase) -> list[Path]:
    """Resolve --objs to a list of USD file paths, using `db` for category lookups
    (the caller owns the ObjectDatabase so the Ignore flags written here and the
    `preprocessed` flags written by mark_preprocessed() land in the same instance,
    and so one final write_back() persists both).

    If `objs` points to an existing USD file, returns just that file. The literal
    "all" expands to every category in CATEGORY_COLLISION_TUNING (not every category
    in the database) — those are the ones with tuned collision settings, so it's the
    set that a --collision run can process meaningfully in one go, and it leaves
    already-prepped categories alone unless they're listed there. Otherwise `objs` is
    treated as a single category name and looked up in obj_lookup_table.jsonl.

    Entries whose usd_path doesn't actually exist on disk are flagged
    Ignore=true in obj_lookup_table.jsonl (so future runs skip them too)
    and left out of the returned list, rather than failing the whole run.
    """
    direct_path = Path(objs)
    if direct_path.is_file() and direct_path.suffix in (".usd", ".usda", ".usdc"):
        return [direct_path.resolve()]

    if objs == ALL_CATEGORIES:
        categories = list(CATEGORY_COLLISION_TUNING)
        print(f"'{ALL_CATEGORIES}' → {len(categories)} tuned categories: {', '.join(categories)}")
    else:
        categories = [objs]

    entries = []
    seen = set()
    for category in categories:
        found = db.get_by_category(category)
        if not found and category != ALL_CATEGORIES:
            available = ", ".join(db.list_categories())
            raise ValueError(
                f"'{category}' is neither an existing USD file nor a known category. "
                f"Available categories: {available}"
            )
        for entry in found:
            # An object can only be in one category, but dedupe anyway so a repeated
            # key in CATEGORY_COLLISION_TUNING can never prep the same USD twice --
            # the second pass would restore from backup and redo the first's work.
            if entry["name"] not in seen:
                seen.add(entry["name"])
                entries.append(entry)

    usd_paths = []
    newly_ignored = []
    for entry in entries:
        usd_path = (REPO_ROOT / entry["usd_path"]).resolve()
        if usd_path.is_file():
            usd_paths.append(usd_path)
        else:
            entry["Ignore"] = True  # `entry` is the same dict db indexes by name, so this persists below
            newly_ignored.append(entry)

    if newly_ignored:
        for entry in newly_ignored:
            print(f"  [ignore] usd not found, marking Ignore=true: {entry['name']} ({entry['usd_path']})")
        db.write_back()

    return usd_paths


def resolve_tuning(category: str | None, cli_hulls: int | None, cli_voxel: float | None,
                   cli_max_mass: float | None) -> tuple[int, float, float | None]:
    """Settle (max_convex_hulls, voxel_size, max_mass) for one object.

    Precedence is CLI flag > CATEGORY_COLLISION_TUNING[category] > module default, per
    field independently — so `--voxel-size 0.004` on a category run keeps that category's
    tuned hull count instead of silently reverting it to DEFAULT_MAX_CONVEX_HULLS.

    `cli_*` are None when the flag wasn't passed (that's what their argparse defaults are
    for); `category` is None for a USD with no database entry. A None max_mass — no CLI
    flag and no tuned value — means no cap, which is add_collision()'s own default.
    """
    tuned_hulls, tuned_voxel, tuned_mass = CATEGORY_COLLISION_TUNING.get(
        category, (None, None, None))

    hulls = cli_hulls if cli_hulls is not None else (
        tuned_hulls if tuned_hulls is not None else DEFAULT_MAX_CONVEX_HULLS)
    voxel = cli_voxel if cli_voxel is not None else (
        tuned_voxel if tuned_voxel is not None else DEFAULT_VOXEL_SIZE)
    max_mass = cli_max_mass if cli_max_mass is not None else tuned_mass
    return hulls, voxel, max_mass


def mark_preprocessed(db: ObjectDatabase, name: str | None, dry_run: bool) -> bool:
    """Flag `name`'s obj_lookup_table.jsonl entry `preprocessed: true` in `db`, and
    report whether that actually changed anything (so main() can skip the jsonl
    rewrite when no flag moved).

    Only mutates the in-memory entry — the caller writes the whole jsonl back once,
    after every object, rather than paying a full rewrite per object the way
    ObjectDatabase.set_preprocessed_flag() would.

    `name` is None for a USD that isn't in the database at all (a --objs path
    pointing outside it); there is no entry to flag, so that's a no-op, not an error.
    """
    if name is None:
        return False

    entry = db.by_name.get(name)
    if entry is None or entry.get("preprocessed"):
        return False

    if dry_run:
        print(f"  would set preprocessed=true for {name}")
        return False

    entry["preprocessed"] = True
    return True


def read_mass(usd_path: str) -> float | None:
    """Read back whatever physics:mass is currently authored on `usd_path`'s
    top-level prim, if any — e.g. from a previous --collision run. Used to
    fill in the end-of-run mass overview for objects this run didn't (re)run
    add_collision() on."""
    from pxr import Usd

    stage = Usd.Stage.Open(usd_path)
    if not stage:
        return None
    top_prim = find_top_level_prim(stage)
    if not top_prim:
        return None
    return get_existing_mass(top_prim)


def prep_usd(usd_path: Path, dry_run: bool, collision: bool = False,
             rigid_body: bool = False,
             voxel_size: float = DEFAULT_VOXEL_SIZE, density: float = DEFAULT_DENSITY,
             blender_bin: str = None, remesh_method: str = "voxel",
             error_percentage: float = DEFAULT_ERROR_PERCENTAGE,
             solidify_thickness: float = None,
             max_convex_hulls: int = DEFAULT_MAX_CONVEX_HULLS,
             max_memory_gb: float = DEFAULT_MAX_MEMORY_GB,
             max_mass: float = None,
             skip_existing: bool = False) -> float | None:
    """Runs the prep pipeline on `usd_path` (see module docstring). `collision`
    and `rigid_body` pick the physics step: `collision` wins if both are set,
    since it authors the rigid body too.

    Returns the object's mass in kg for the end-of-run overview in main() —
    read back from whatever add_collision()/add_rigid_body() authored, or from
    a prior run's authored mass otherwise/on skip — or None if no mass has
    ever been authored on it."""
    backup_path = usd_path.with_name(BACKUP_PREFIX + usd_path.name)
    if skip_existing and backup_path.exists():
        print(f"\n[prep] {usd_path}\n  [skip] backup already exists → {backup_path}")
        return read_mass(str(usd_path))

    print(f"\n[prep] {usd_path}")
    backup_usd(usd_path, dry_run=dry_run)

    # Every step writes back to usd_path itself, so the prepped file always
    # keeps the original name (see module docstring).
    current_path = str(usd_path)
    current_path = clean_stage(current_path, dry_run=dry_run)
    current_path = remove_articulations(current_path, dry_run=dry_run)

    if collision:
        _, mass = add_collision(
            current_path, dry_run=dry_run,
            voxel_size=voxel_size, density=density,
            blender_bin=blender_bin, method=remesh_method,
            error_percentage=error_percentage,
            solidify_thickness=solidify_thickness,
            max_convex_hulls=max_convex_hulls,
            max_memory_gb=max_memory_gb,
            max_mass=max_mass,
        )
        return mass

    if rigid_body:
        _, mass = add_rigid_body(
            current_path, dry_run=dry_run, density=density, max_mass=max_mass)
        return mass

    return read_mass(current_path)


def main():
    parser = argparse.ArgumentParser(description="Prepare USD assets for Isaac Sim")
    parser.add_argument(
        "--objs", required=True,
        help=f"Path to a single USD file, an object category name from obj_lookup_table.jsonl, "
             f"or '{ALL_CATEGORIES}' for every category in CATEGORY_COLLISION_TUNING "
             f"({', '.join(CATEGORY_COLLISION_TUNING)}).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only print what would change")
    parser.add_argument(
        "--skip-existing", action="store_true",
        help="Skip objects that already have a `backup_<name>` sibling (i.e. were already "
             "prepped by a previous run), instead of restoring the original and re-running "
             "the pipeline on them.",
    )
    parser.add_argument(
        "--collision", action="store_true",
        help="Also add RigidBodyAPI + explicit mass + an invisible convex-decomposition "
             "collision proxy (see objects/collision_proxy.py). Requires `blender` on PATH.",
    )
    parser.add_argument(
        "--rigid-body", action="store_true",
        help="Add RigidBodyAPI + explicit mass to the top-level prim, without building a "
             "collision proxy (no blender needed). This is the rigid-body half of --collision; "
             "passing both is the same as passing --collision alone. Without either flag the run "
             "only strips prims and authors no physics at all, so an already-clean asset comes "
             "out unchanged and stays static in Isaac Sim.",
    )
    parser.add_argument(
        "--voxel-size", type=float, default=None,
        help="Voxel size [m] for the Blender remesh used to build the collision proxy (--collision "
             "only). Overrides the object category's tuned value; defaults to that value when the "
             f"category has one in CATEGORY_COLLISION_TUNING, else {DEFAULT_VOXEL_SIZE}.",
    )
    parser.add_argument(
        "--solidify-thickness", type=float, default=None,
        help="Thickness [m] given to each render-mesh part before it's joined and voxel-remeshed, so "
             "open/non-manifold parts (thin panels with no back face) don't fragment during remesh "
             "(--collision only, and only when the object has more than one render mesh — see "
             "objects/collision_proxy.py's add_collision()). Defaults to the voxel size actually used "
             "for that object (the CLI value, or its category's tuned one): pushing it much "
             "below that buys nothing, since voxel remesh can't resolve anything thinner than its own "
             "grid cell anyway, and risks reintroducing the fragmentation this thickness is meant to "
             "prevent. Going above --voxel-size visibly fattens thin features (e.g. a handle).",
    )
    parser.add_argument(
        "--density", type=float, default=DEFAULT_DENSITY,
        help="Density [kg/m^3] used to derive mass from render-mesh volume, if the object "
             "doesn't already author physics:density (--collision / --rigid-body only).",
    )
    parser.add_argument(
        "--max-mass", type=float, default=None,
        help="Cap [kg] on the mass actually authored (--collision / --rigid-body only). Applies whether the "
             "mass came from an existing authored physics:mass or was derived from render-mesh "
             "volume x --density — if it exceeds this cap, it's clamped down to it. Overrides "
             "the object category's tuned cap; defaults to that cap when the category has one "
             "in CATEGORY_COLLISION_TUNING, else no cap.",
    )
    parser.add_argument(
        "--remesh-method", choices=["voxel", "shrinkwrap"], default="voxel",
        help="Blender remesh method for the collision proxy (--collision only).",
    )
    parser.add_argument(
        "--error-percentage", type=float, default=DEFAULT_ERROR_PERCENTAGE,
        help="PhysxConvexDecompositionCollisionAPI errorPercentage tolerance for the "
             "collision proxy's convex decomposition (--collision only).",
    )
    parser.add_argument(
        "--max-convex-hulls", type=int, default=None,
        help="PhysxConvexDecompositionCollisionAPI maxConvexHulls cap for the collision proxy's "
             "convex decomposition (--collision only). Overrides the object category's tuned "
             "value; defaults to that value when the category has one in "
             f"CATEGORY_COLLISION_TUNING, else {DEFAULT_MAX_CONVEX_HULLS}.",
    )
    parser.add_argument(
        "--blender-bin", type=str, default=None,
        help="Path to the blender executable. Defaults to whatever `blender` resolves to on PATH.",
    )
    parser.add_argument(
        "--max-memory-gb", type=float, default=DEFAULT_MAX_MEMORY_GB,
        help="Cap on the Blender subprocess's memory (address space) used for the collision-proxy "
             "remesh, in GB (--collision only). If Blender hits this cap it fails that one object "
             "with a clean error instead of pressuring the whole machine's RAM. Raise this if a "
             "legitimately heavy object needs more.",
    )
    args = parser.parse_args()

    db = ObjectDatabase(str(JSONL_PATH))
    usd_paths = resolve_objs(args.objs, db)
    print(f"Resolved '{args.objs}' to {len(usd_paths)} USD file(s).")

    # Resolved USD path -> database name, so an object prepped via a direct --objs
    # path gets its `preprocessed` flag set too, not just one reached by category.
    # Built over by_name (not get_by_category) so Ignore=true entries still resolve.
    name_by_path = {
        (REPO_ROOT / entry["usd_path"]).resolve(): entry["name"]
        for entry in db.by_name.values()
    }

    flagged = 0
    masses = []  # [(name, mass_kg | None), ...], in resolution order, for the overview below
    for usd_path in usd_paths:
        name = name_by_path.get(usd_path)
        entry = db.by_name.get(name) if name else None
        category = entry.get("category") if entry else None
        hulls, voxel, max_mass = resolve_tuning(
            category, args.max_convex_hulls, args.voxel_size, args.max_mass)
        if args.collision:
            print(f"\n[tuning] {usd_path.name} (category={category or 'unknown'}): "
                  f"max_convex_hulls={hulls} voxel_size={voxel} "
                  f"max_mass={max_mass if max_mass is not None else 'uncapped'}")
        elif args.rigid_body:
            # No proxy is built, so only the mass cap out of resolve_tuning() applies.
            print(f"\n[tuning] {usd_path.name} (category={category or 'unknown'}): "
                  f"max_mass={max_mass if max_mass is not None else 'uncapped'}")

        mass = prep_usd(
            usd_path, dry_run=args.dry_run, collision=args.collision,
            rigid_body=args.rigid_body,
            voxel_size=voxel, density=args.density,
            blender_bin=args.blender_bin, remesh_method=args.remesh_method,
            error_percentage=args.error_percentage,
            solidify_thickness=args.solidify_thickness,
            max_convex_hulls=hulls,
            max_memory_gb=args.max_memory_gb,
            max_mass=max_mass,
            skip_existing=args.skip_existing,
        )
        masses.append((usd_path.name, mass))
        # Reached only if prep_usd() returned without raising, so a failed object
        # (e.g. add_collision blowing up) is left unflagged for the next run.
        # --skip-existing objects are flagged as well: that skip means a previous
        # run already prepped them, which is exactly what the flag records.
        flagged += mark_preprocessed(db, name, args.dry_run)

    if flagged:
        db.write_back()
        print(f"\nFlagged {flagged} object(s) preprocessed=true in {JSONL_PATH.name}.")

    print("\n--- Mass overview ---")
    name_width = max((len(name) for name, _ in masses), default=0)
    for name, mass in masses:
        mass_str = f"{mass:.4f} kg" if mass is not None else "unknown (no --collision/--rigid-body run yet)"
        print(f"  {name:<{name_width}}  {mass_str}")

    if not args.collision and not args.rigid_body:
        # Easy to miss otherwise: on an asset with nothing to strip, this run wrote
        # nothing at all, yet still flagged it preprocessed=true.
        print("\n[note] neither --collision nor --rigid-body was passed, so no RigidBodyAPI, "
              "mass or collision proxy was authored — objects that had nothing to strip are "
              "unchanged and will be static geometry in Isaac Sim.")

    print("\nDone.")

if __name__ == "__main__":
    main()
