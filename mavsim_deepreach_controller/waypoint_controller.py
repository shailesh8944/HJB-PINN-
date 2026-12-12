#!/usr/bin/env python3
"""Synchronized independent waypoint tracking for two differential-thrust ASVs."""
import csv
import math
import os
import time
from pathlib import Path

from base_controller import BaseController


def wrap_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class WaypointController(BaseController):
    """Track a separate relative waypoint loop for each configured vessel."""

    # Relative to each vessel's position when the first synchronized state arrives.
    ROUTES = {
        'sookshma_01': [(0.0, 0.0), (15.0, 0.0), (15.0, 15.0),
                        (0.0, 15.0), (0.0, 0.0)],
        'sookshma_02': [(0.0, 0.0), (-15.0, 0.0), (-15.0, -15.0),
                        (0.0, -15.0), (0.0, 0.0)],
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.enabled = os.getenv('DEEPREACH_ENABLE_COMMANDS', '0') == '1'
        self.loop_route = os.getenv('WAYPOINT_LOOP', '1') == '1'
        self.tolerance = float(os.getenv('WAYPOINT_TOLERANCE_M', '0.80'))
        self.max_rpm = float(os.getenv('WAYPOINT_MAX_RPM', '1500'))
        self.min_cruise_rpm = float(os.getenv('WAYPOINT_MIN_RPM', '550'))
        self.heading_gain = float(os.getenv('WAYPOINT_HEADING_GAIN', '650'))
        self.origins = {}
        self.targets = {}
        self.indices = {name: 1 for name in self.ROUTES}
        self.turn_direction = {name: 0.0 for name in self.ROUTES}
        self.t0 = None
        out = Path(os.getenv('DEEPREACH_LOG_DIR', '/tmp/deepreach_logs'))
        out.mkdir(parents=True, exist_ok=True)
        self.path = out / f'waypoints_{int(time.time())}.csv'
        self.fp = open(self.path, 'w', newline='', buffering=1)
        self.csv = csv.writer(self.fp)
        self.csv.writerow([
            'sim_time_s', 'vessel', 'x_m', 'y_m', 'yaw_rad', 'u_mps',
            'v_mps', 'r_radps', 'waypoint_index', 'target_x_m', 'target_y_m',
            'distance_m', 'heading_error_rad', 'port_rpm', 'starboard_rpm',
            'commands_enabled'
        ])

    def _thrusters(self, vessel, port_rpm, starboard_rpm):
        names = self.get_thruster_names(vessel)
        by_id = {int(name.rsplit('_', 1)[-1]): name for name in names}
        if 1 not in by_id or 2 not in by_id:
            return {name: 0.0 for name in names}
        # MAVSim configuration: th_01=starboard and th_02=port.
        return {by_id[1]: float(starboard_rpm), by_id[2]: float(port_rpm)}

    def _initialize(self, vessel_states):
        for name, route in self.ROUTES.items():
            state = vessel_states.get(name)
            if state is None:
                continue
            origin = (float(state.position.x), float(state.position.y))
            self.origins[name] = origin
            self.targets[name] = [(origin[0] + dx, origin[1] + dy)
                                  for dx, dy in route]

    def _advance_if_reached(self, name, distance):
        if distance > self.tolerance:
            return
        index = self.indices[name] + 1
        if index >= len(self.targets[name]):
            index = 1 if self.loop_route else len(self.targets[name]) - 1
        self.indices[name] = index

    def _command(self, name, state):
        index = self.indices[name]
        tx, ty = self.targets[name][index]
        x, y = float(state.position.x), float(state.position.y)
        yaw = float(state.euler_angles.z)
        dx, dy = tx - x, ty - y
        distance = math.hypot(dx, dy)
        self._advance_if_reached(name, distance)
        if self.indices[name] != index:
            index = self.indices[name]
            tx, ty = self.targets[name][index]
            dx, dy = tx - x, ty - y
            distance = math.hypot(dx, dy)

        error = wrap_pi(math.atan2(dy, dx) - yaw)
        # Lock the turn direction near the ambiguous +/-pi point. Without this
        # hysteresis, tiny numerical noise flips the selected direction every
        # control cycle and the vessel drives straight away from a target that
        # starts directly behind it.
        if abs(error) > 2.75 and self.turn_direction[name] == 0.0:
            self.turn_direction[name] = 1.0 if error >= 0.0 else -1.0
        if abs(error) < 1.9:
            self.turn_direction[name] = 0.0
        steering_error = (self.turn_direction[name] * abs(error)
                          if self.turn_direction[name] else error)

        distance_scale = min(1.0, distance / 1.5)
        if abs(error) > 0.75:
            # One-thruster pivot: no forward base command while badly misaligned.
            base = 0.0
            turn = max(-0.58 * self.max_rpm,
                       min(0.58 * self.max_rpm, self.heading_gain * steering_error))
        else:
            alignment = max(0.25, math.cos(error))
            base = self.min_cruise_rpm + (self.max_rpm - self.min_cruise_rpm) * distance_scale * alignment
            turn = max(-0.45 * self.max_rpm,
                       min(0.45 * self.max_rpm, self.heading_gain * steering_error))
        # The synchronized MAVSim log shows that starboard-only thrust makes
        # yaw decrease. A positive heading error therefore needs more port
        # thrust for the simulator's actual actuator/yaw convention.
        port = max(0.0, min(self.max_rpm, base + turn))
        starboard = max(0.0, min(self.max_rpm, base - turn))
        if not self.enabled:
            port = starboard = 0.0
        return index, tx, ty, distance, error, port, starboard

    def control_loop(self, vessel_states):
        required = set(self.ROUTES)
        if not required.issubset(vessel_states):
            return {name: {thruster: 0.0 for thruster in self.get_thruster_names(name)}
                    for name in vessel_states}
        if not self.origins:
            self._initialize(vessel_states)
            self.t0 = max(float(getattr(vessel_states[n], 'timestamp', 0.0) or 0.0)
                          for n in required)

        result = {}
        for name in sorted(required):
            state = vessel_states[name]
            index, tx, ty, distance, error, port, starboard = self._command(name, state)
            self.csv.writerow([
                float(getattr(state, 'timestamp', 0.0) or 0.0), name,
                float(state.position.x), float(state.position.y),
                float(state.euler_angles.z), float(state.linear_velocity.x),
                float(state.linear_velocity.y), float(state.angular_velocity.z),
                index, tx, ty, distance, error, port, starboard,
                int(self.enabled)
            ])
            result[name] = self._thrusters(name, port, starboard)
        return result

    def __del__(self):
        try:
            self.fp.close()
        except Exception:
            pass
