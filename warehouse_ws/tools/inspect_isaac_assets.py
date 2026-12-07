"""Print composed bounds including instance-proxy collision geometry."""
import argparse
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app
try:
    from pxr import Usd, UsdGeom, UsdPhysics
    for filename in ('warehouse_scene.usd', 'warehouse_bot.usd'):
        stage = Usd.Stage.Open('C:/IsaacSim_RL/warehouse_rl/assets/' + filename)
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'], False, True)
        print('ASSET', filename, flush=True)
        for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                box = bounds.ComputeWorldBound(prim).ComputeAlignedBox()
                print('COLLISION', prim.GetPath(), 'min=', box.GetMin(), 'max=', box.GetMax(), flush=True)
                print('DETAIL', prim.GetTypeName(), [(a.GetName(), str(a.Get())[:150]) for a in prim.GetAttributes() if a.HasAuthoredValueOpinion()], flush=True)
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                print('JOINT', prim.GetPath(), joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets(), flush=True)
finally:
    app.close()
