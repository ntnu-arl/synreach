"""USD -> Open3D mesh, used by contact_loop.py to size an object's contact target."""
import os

import numpy as np
import open3d as o3d
from pxr import Usd, UsdGeom


def usd_to_open3d(usd_file_path, database):
    """Merge every mesh prim of a USD (world-transformed, fan-triangulated) into one Open3D mesh.

    If the path doesn't open, the object is looked up by file name in `database`.
    """
    try:
        stage = Usd.Stage.Open(usd_file_path)
    except Exception:
        basename = os.path.splitext(os.path.basename(usd_file_path))[0]
        stage = Usd.Stage.Open(database.get_by_name(basename)["usd_path"])

    combined_mesh = o3d.geometry.TriangleMesh()
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh_geom = UsdGeom.Mesh(prim)
        points = mesh_geom.GetPointsAttr().Get()
        face_indices = mesh_geom.GetFaceVertexIndicesAttr().Get()
        face_counts = mesh_geom.GetFaceVertexCountsAttr().Get()
        if not (points and face_indices and face_counts):
            continue

        triangles = []
        idx = 0
        for count in face_counts:
            face = face_indices[idx:idx + count]
            for i in range(1, count - 1):
                triangles.append([face[0], face[i], face[i + 1]])
            idx += count

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(np.array(points).astype(np.float64))
        mesh.triangles = o3d.utility.Vector3iVector(np.array(triangles).astype(np.int32))
        xf = mesh_geom.ComputeLocalToWorldTransform(Usd.TimeCode.EarliestTime())
        mesh.transform(np.array(xf).T)
        combined_mesh += mesh
    return combined_mesh
