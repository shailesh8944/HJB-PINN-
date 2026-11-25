# ROS 2 topics used by the two-vessel DeepReach controller

With no session namespace, MAVSim forms the prefix from vessel name and ID: `sookshma_01` and `sookshma_02`. ROS 2 displays the resulting names with a leading `/`. If a session namespace is configured, prepend it to every topic below.

## Simulator publishes; controller subscribes

| Vessel | Topic | Type | Purpose |
|---|---|---|---|
| 01 | `/sookshma_01/vessel_state` | `std_msgs/msg/Float64MultiArray` | Complete true simulation state |
| 02 | `/sookshma_02/vessel_state` | `std_msgs/msg/Float64MultiArray` | Complete true simulation state |
| 01 | `/sookshma_01/vessel_state_der` | `std_msgs/msg/Float64MultiArray` | State derivatives/accelerations |
| 02 | `/sookshma_02/vessel_state_der` | `std_msgs/msg/Float64MultiArray` | State derivatives/accelerations |
| 01 | `/sookshma_01/odometry_sim` | `nav_msgs/msg/Odometry` | Web visualization/debug odometry |
| 02 | `/sookshma_02/odometry_sim` | `nav_msgs/msg/Odometry` | Web visualization/debug odometry |
| 01 | `/sookshma_01/rao_prediction` | `std_msgs/msg/Float64MultiArray` | HydRA linear-theory debug reference |
| 02 | `/sookshma_02/rao_prediction` | `std_msgs/msg/Float64MultiArray` | HydRA linear-theory debug reference |

For Euler-angle vessels, `vessel_state.data` is:

```text
[time, u, v, w, p, q, r, x, y, z, phi, theta, psi,
 actuator_1, actuator_2, ...]
```

Positions and Euler angles are NED/world quantities; linear and angular velocities are body-frame quantities. The BaseController supplied by MAVSim converts this array into the `VesselState` objects consumed by `my_controller.py`.

## Controller publishes; simulator subscribes

| Vessel | Topic | Type |
|---|---|---|
| 01 | `/sookshma_01/actuator_cmd` | `interfaces/msg/Actuator` |
| 02 | `/sookshma_02/actuator_cmd` | `interfaces/msg/Actuator` |

Each actuator message contains parallel arrays:

```text
actuator_names:  ["th_01", "th_02"]
actuator_values: [starboard_rpm, port_rpm]
```

For `sookshma_multi.mavsim`, actuator ID 1 is `th_stbd` and ID 2 is `th_port`. MAVSim receives RPM and internally converts it to revolutions per second. If no actuator message arrives for 2 seconds, the simulator watchdog sets all actuator commands to zero.

## Sensor-topic warning

The current archive has copied sensor topics under vessel 2 that still point to `/sookshma_01/...`. Also, IMU, GPS, encoder, DVL and related sensors are generated client-side by the current controller framework rather than published by the server-side vessel bridge. The DeepReach controller uses the synchronized true `vessel_state` topics, so these sensor-topic defects do not affect its current state construction. They must be corrected before a noisy-sensor or hardware-style experiment.

## Useful checks inside the controller container

```bash
ros2 topic list | sort
ros2 topic info /sookshma_01/vessel_state -v
ros2 topic info /sookshma_01/actuator_cmd -v
ros2 topic echo /sookshma_01/vessel_state --once
ros2 topic echo /sookshma_01/actuator_cmd --once
```
