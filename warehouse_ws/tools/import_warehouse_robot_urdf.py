"""Import the warehouse robot URDF into a driveable Isaac Sim USD asset.

Execute through Isaac Lab's Python launcher so the bundled URDF Importer
extension is loaded before the converter is instantiated.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description="Convert the warehouse robot URDF to USD.")
parser.add_argument("--input", type=Path, required=True, help="Input plain URDF file.")
parser.add_argument("--output", type=Path, required=True, help="Destination USD file.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app


def main() -> None:
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    input_path = args.input.resolve()
    output_path = args.output.resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Isaac Lab 0.54 requires an explicit drive-gain configuration.  The
    # trainer replaces these drives with its own velocity actuators, while
    # retaining the named wheel joints in the imported articulation.
    wheel_drive = UrdfConverterCfg.JointDriveCfg(
        drive_type="force",
        target_type="velocity",
        gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=5.0),
    )
    config = UrdfConverterCfg(
        asset_path=str(input_path),
        usd_dir=str(output_path.parent),
        usd_file_name=output_path.name,
        fix_base=False,
        merge_fixed_joints=True,
        collision_from_visuals=False,
        joint_drive=wheel_drive,
        force_usd_conversion=True,
        make_instanceable=False,
    )
    converter = UrdfConverter(config)
    # Gazebo mu tags are not imported. Explicit per-shape PhysX materials are
    # essential: fixed spherical casters must slide while driven tires grip.
    from pxr import Usd, UsdPhysics, UsdShade, PhysxSchema
    stage = Usd.Stage.Open(converter.usd_path)
    # Material overrides must be editable even when the importer instances geometry.
    for prim in stage.Traverse():
        if prim.IsInstance():
            prim.SetInstanceable(False)
    materials = {}
    for name, friction in (("Tire", 1.0), ("Caster", 0.02), ("Chassis", 0.5)):
        material = UsdShade.Material.Define(stage, f"/warehouse_bot/PhysicsMaterials/{name}")
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(friction)
        api.CreateDynamicFrictionAttr(friction)
        api.CreateRestitutionAttr(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("min")
        materials[name] = material
    collider_count = 0
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            path = str(prim.GetPath())
            kind = "Tire" if "wheel_link" in path else "Caster" if prim.GetTypeName() == "Sphere" else "Chassis"
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[kind], materialPurpose="physics")
            contact = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            contact.CreateContactOffsetAttr(0.005)
            contact.CreateRestOffsetAttr(0.0)
            collider_count += 1
    if collider_count != 6:
        raise RuntimeError(f"Expected six primitive robot colliders, got {collider_count}")
    stage.GetRootLayer().Save()
    print(f"Bound explicit PhysX materials to {collider_count} primitive colliders", flush=True)
    print(f"Created robot USD: {converter.usd_path}")


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
