# Terminal result reported by a robot controller. Duplicate results are safe.
uint8 SUCCEEDED=0
uint8 FAILED=1
uint8 CANCELLED=2

string task_id
string robot_id
uint8 outcome
string message
builtin_interfaces/Time stamp
