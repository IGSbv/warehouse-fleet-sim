# State snapshot published by each fleet robot.
# state: 0=IDLE, 1=ASSIGNED, 2=MOVING_TO_PICKUP, 3=MOVING_TO_DROPOFF,
#        4=CHARGING, 5=FAULT
string robot_id
float32 battery_percentage
uint8 state
string current_task_id
geometry_msgs/PoseStamped current_pose
