# Steering diagnosis: C90 at 3 m (8BCK8O)

The screenshot observation is confirmed by the controller log. The evader moved toward positive Y, so the line-of-sight bearing increased from 0 deg to 47.86 deg. The pursuer instead rotated -12.11 deg, producing a final heading error of 59.96 deg.

The learned raw policy commanded yaw in the direction of the line of sight for only 4.3% of policy samples and commanded away from it for 82.6%. The initial yaw moment was -0.713 N m. No pursuit guard changed these commands.

The earlier range statistic does not contradict this result. Forward surge initially reduced the separation while the evader crossed ahead, but the incorrect yaw caused the separation to bottom at 1.990 m and then increase to 2.110 m. This run is therefore a reproducible raw-policy steering failure, not a successful capture-boundary validation.
