"""Create the collision-ready static warehouse USD used by Isaac Lab training.

Run with Isaac Lab so that Isaac Sim's USD and PhysX plugins are initialized::

    isaaclab.bat -p create_isaac_warehouse_scene.py --headless \
        --output C:\\IsaacSim_RL\\warehouse_rl\\assets\\warehouse_scene.usd
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Build a static, collision-ready warehouse USD.")
parser.add_argument("--output", type=Path, required=True, help="Destination USD path.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def add_static_box(stage, path: str, size: tuple[float, float, float], position: tuple[float, float, float], color):
    """Author one visible static collider as a USD cube."""
    from pxr import Gf, UsdGeom, UsdPhysics

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*position))
    cube.AddScaleOp().Set(Gf.Vec3f(*size))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    prim = cube.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    return prim


def main() -> None:
    from pxr import Usd, UsdGeom, PhysxSchema
    from warehouse_layout import layout

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    warehouse = UsdGeom.Xform.Define(stage, "/Warehouse")
    stage.SetDefaultPrim(warehouse.GetPrim())
    stage.SetMetadata("metersPerUnit", 1.0)
    stage.SetMetadata("upAxis", "Z")

    from pxr import UsdPhysics
    for box in layout():
        prim = add_static_box(stage, '/Warehouse/'+box.name, box.size, box.xyz, box.color)
        if not box.collision:
            prim.RemoveAPI(UsdPhysics.CollisionAPI)
        else:
            contact = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            contact.CreateContactOffsetAttr(.005)
            contact.CreateRestOffsetAttr(0.)
        if box.name.endswith('Collision'):
            UsdGeom.Imageable(prim).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'], False, True)
    for box in layout():
        actual = bounds.ComputeWorldBound(stage.GetPrimAtPath('/Warehouse/'+box.name)).ComputeAlignedBox()
        for values, sign in ((actual.GetMin(), -1), (actual.GetMax(), 1)):
            assert max(abs(a-(p+sign*s/2)) for a,p,s in zip(values,box.xyz,box.size)) < 1e-5, box.name
    stage.GetRootLayer().Save()
    print(f"SUCCESS: {len(layout())} verified boxes; floor top z=0; USD={output}")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
