# A warehouse pick-and-place task.
# status: 0=PENDING, 1=ASSIGNED, 2=IN_PROGRESS, 3=COMPLETED, 4=CANCELLED
string task_id
geometry_msgs/PoseStamped pickup_pose
geometry_msgs/PoseStamped dropoff_pose
uint8 priority
uint8 status
