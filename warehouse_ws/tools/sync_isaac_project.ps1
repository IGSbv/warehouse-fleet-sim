[CmdletBinding()]
param(
    [string]$TargetRoot = 'C:\IsaacSim_RL\warehouse_rl',
    [switch]$RebuildAssets
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$workspaceRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$sourceRoot = Join-Path $workspaceRoot 'isaac'
$isaacLabRoot = 'C:\IsaacSim_RL\IsaacLab'
$isaacPython = 'C:\IsaacSim_RL\isaac_env\Scripts\python.exe'
$sourceFiles = @(
    'robot_cfg.py', 'env_cfg.py', 'warehouse_env.py', 'train_ppo.py',
    'export_checkpoint_to_onnx.py', 'evaluate_policy.py', 'transplant_weights.py',
    'visualize_policy_rollout.py', 'extract_onnx_mlp.py',
    'test_physics_rollout.py', 'test_goal_rollout.py', 'test_obstacle_rollout.py',
    'test_reference_controller.py', 'test_sensor_observability.py'
)

New-Item -ItemType Directory -Force -Path $TargetRoot | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $TargetRoot 'assets') | Out-Null
foreach ($name in $sourceFiles) {
    Copy-Item -LiteralPath (Join-Path $sourceRoot $name) -Destination (Join-Path $TargetRoot $name) -Force
}
$shieldSource = Join-Path $workspaceRoot 'src\warehouse_rl\warehouse_rl\safety_shield.py'
Copy-Item -LiteralPath $shieldSource -Destination (Join-Path $TargetRoot 'safety_shield.py') -Force
Write-Host "Synchronized $($sourceFiles.Count + 1) Isaac/shared sources to $TargetRoot"

if (-not $RebuildAssets) {
    return
}

& $isaacPython (Join-Path $PSScriptRoot 'generate_warehouse_assets.py')
if ($LASTEXITCODE -ne 0) { throw 'Warehouse SDF/URDF generation failed.' }

$xacroCommand = @'
source /opt/ros/humble/setup.bash
xacro /mnt/c/Users/SBV/Documents/ChatGPT/aiml/warehouse_ws/src/warehouse_description/urdf/warehouse_bot.urdf.xacro robot_name:=warehouse_bot robot_namespace:='' tf_prefix:='' -o /mnt/c/IsaacSim_RL/warehouse_rl/assets/warehouse_bot.urdf
check_urdf /mnt/c/IsaacSim_RL/warehouse_rl/assets/warehouse_bot.urdf
'@
& wsl.exe -d Ubuntu-22.04 -- bash -lc $xacroCommand
if ($LASTEXITCODE -ne 0) { throw 'Xacro expansion or URDF validation failed.' }

Push-Location $isaacLabRoot
try {
    & '.\isaaclab.bat' -p (Join-Path $PSScriptRoot 'import_warehouse_robot_urdf.py') --headless `
        --input (Join-Path $TargetRoot 'assets\warehouse_bot.urdf') `
        --output (Join-Path $TargetRoot 'assets\warehouse_bot.usd')
    if ($LASTEXITCODE -ne 0) { throw 'URDF-to-USD conversion failed.' }
    & '.\isaaclab.bat' -p (Join-Path $PSScriptRoot 'create_isaac_warehouse_scene.py') --headless `
        --output (Join-Path $TargetRoot 'assets\warehouse_scene.usd')
    if ($LASTEXITCODE -ne 0) { throw 'Warehouse USD generation failed.' }
}
finally {
    Pop-Location
}
Write-Host 'SUCCESS: synchronized source and rebuilt validated URDF/USD assets.'
