$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$workspaceRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$isaacLabRoot = 'C:\IsaacSim_RL\IsaacLab'
$isaacProject = 'C:\IsaacSim_RL\warehouse_rl'

& (Join-Path $PSScriptRoot 'sync_isaac_project.ps1') -RebuildAssets

& wsl.exe -d Ubuntu-22.04 -- bash -lc "source /opt/ros/humble/setup.bash && cd /mnt/c/Users/SBV/Documents/ChatGPT/aiml/warehouse_ws && PYTHONNOUSERSITE=1 colcon build --symlink-install && source install/setup.bash && python3 -m pytest -q src/warehouse_fleet_manager/test src/warehouse_navigation/test src/warehouse_rl/test && tools/run_gazebo_acceptance.sh"
if ($LASTEXITCODE -ne 0) { throw 'ROS/Gazebo acceptance failed.' }

Push-Location $isaacLabRoot
try {
    & '.\isaaclab.bat' -p (Join-Path $isaacProject 'test_physics_rollout.py') --headless --target-x -1.0
    if ($LASTEXITCODE -ne 0) { throw 'Isaac physical wheel rollout failed.' }
    & '.\isaaclab.bat' -p (Join-Path $isaacProject 'test_goal_rollout.py') --headless
    if ($LASTEXITCODE -ne 0) { throw 'Isaac closed-loop goal rollout failed.' }
}
finally {
    Pop-Location
}
Write-Host 'SUCCESS: all deterministic project acceptance gates passed.'
