"""
Unified Controller for Multi-Vehicle Coordination.

Uses communication-aware formation control as the default formation algorithm,
integrating path planning and jamming response.

The formation control uses communication quality metrics (aij, gij, rho_ij)
to maintain optimal inter-agent distances.

Supports behavior-based obstacle avoidance as well as grid-based path planning
algorithms from pathfinding3d.
"""

import os
import threading
import time
from typing import Optional

import numpy as np

from swarm_squad_ep1.algo.base import (
    FormationRole,
    FormationState,
    JammingZone,
    MultiVehicleController,
    ObstacleType,
    VehicleCommand,
    calculate_aij,
    calculate_distance,
    calculate_gij,
    calculate_Jn,
    calculate_rho_ij,
    calculate_rn,
)
from swarm_squad_ep1.algo.formation import FORMATION_TYPES, FormationGenerator
from swarm_squad_ep1.algo.jamming_response import JammingResponse
from swarm_squad_ep1.algo.path_planning import (
    PathPlanner,
    get_available_path_algorithms,
    is_waypoint_path_algorithm,
)
from swarm_squad_ep1.algo.v2v_channel import V2VChannelModel, get_channel_model

# Try to import config parameters
try:
    from swarm_squad_ep1.config import (
        DEFAULT_FORMATION,
        get_behavior_params,
        get_formation_params,
    )

    CONFIG_AVAILABLE = True
except ImportError:
    CONFIG_AVAILABLE = False


class UnifiedController(MultiVehicleController):
    """
    Unified controller handling:
    - Communication-aware formation control (default) - maintains optimal distances
      based on communication quality metrics
    - Path planning (avoid obstacles, reach destination)
    - Jamming response (detect, avoid, recover)

    The communication-aware formation uses:
    - aij: Communication quality in antenna far-field
    - gij: Communication quality in antenna near-field
    - rho_ij: Derivative of phi_ij for gradient-based control
    - Formation converges when Jn (avg comm quality) stabilizes
    """

    def __init__(
        self,
        formation_type: str = None,  # Default from config or "communication_aware"
        path_algorithm: str = None,  # Default from config or "direct"
        # Communication parameters for formation control
        alpha: float = None,
        delta: float = None,
        r0: float = None,
        v: float = None,
        PT: float = None,
        # Behavior-based control parameters
        attraction_magnitude: float = None,
        distance_threshold: float = None,
        avoidance_magnitude: float = None,
        buffer_zone: float = None,
        wall_follow_zone: float = None,
        # Geometric formation params (for non-comm-aware modes)
        spacing: float = 5.0,
    ):
        """
        Initialize unified controller.

        Args:
            formation_type: "communication_aware" (default) or geometric types
            path_algorithm: "direct" (default), "astar", etc.
            alpha: Antenna characteristic parameter
            delta: Required data rate
            r0: Reference distance
            v: Path loss exponent
            PT: Reception probability threshold
            attraction_magnitude: Destination attraction strength
            distance_threshold: Distance scaling threshold
            avoidance_magnitude: Obstacle avoidance strength
            buffer_zone: Obstacle buffer zone size
            wall_follow_zone: Wall following zone size
            spacing: Spacing for geometric formations
        """
        # Load defaults from config if available
        if CONFIG_AVAILABLE:
            form_params = get_formation_params()
            behav_params = get_behavior_params()

            formation_type = formation_type or DEFAULT_FORMATION
            path_algorithm = path_algorithm or "astar"  # Default to A*

            alpha = alpha if alpha is not None else form_params["alpha"]
            delta = delta if delta is not None else form_params["delta"]
            r0 = r0 if r0 is not None else form_params["r0"]
            v = v if v is not None else form_params["v"]
            PT = PT if PT is not None else form_params["PT"]

            attraction_magnitude = (
                attraction_magnitude
                if attraction_magnitude is not None
                else behav_params["attraction_magnitude"]
            )
            distance_threshold = (
                distance_threshold
                if distance_threshold is not None
                else behav_params["distance_threshold"]
            )
            avoidance_magnitude = (
                avoidance_magnitude
                if avoidance_magnitude is not None
                else behav_params["avoidance_magnitude"]
            )
            buffer_zone = (
                buffer_zone if buffer_zone is not None else behav_params["buffer_zone"]
            )
            wall_follow_zone = (
                wall_follow_zone
                if wall_follow_zone is not None
                else behav_params["wall_follow_zone"]
            )
        else:
            # Hardcoded defaults
            formation_type = formation_type or "communication_aware"
            path_algorithm = path_algorithm or "astar"
            alpha = alpha if alpha is not None else 1e-5
            delta = delta if delta is not None else 2.0
            r0 = r0 if r0 is not None else 5.0
            v = v if v is not None else 3.0
            PT = PT if PT is not None else 0.94
            attraction_magnitude = (
                attraction_magnitude if attraction_magnitude is not None else 0.7
            )
            distance_threshold = (
                distance_threshold if distance_threshold is not None else 1.0
            )
            avoidance_magnitude = (
                avoidance_magnitude if avoidance_magnitude is not None else 3.5
            )
            buffer_zone = buffer_zone if buffer_zone is not None else 8.0
            wall_follow_zone = wall_follow_zone if wall_follow_zone is not None else 4.0

        self.formation_type = formation_type
        self.path_algorithm = path_algorithm

        # Communication parameters
        self.alpha = alpha
        self.delta = delta
        self.r0 = r0
        self.v = v
        self.PT = PT
        self.beta = alpha * (2**delta - 1)

        # Behavior-based control parameters
        self.attraction_magnitude = attraction_magnitude
        self.distance_threshold = distance_threshold
        self.avoidance_magnitude = avoidance_magnitude
        self.buffer_zone = buffer_zone
        self.wall_follow_zone = wall_follow_zone

        # Initialize sub-controllers
        self.geometric_formation = FormationGenerator(
            formation_type
            if formation_type != "communication_aware"
            else "v_formation",
            spacing,
        )

        # Get bounds from config if available
        try:
            from swarm_squad_ep1.config import VOXEL_SIZE, X_RANGE, Y_RANGE, Z_RANGE

            # Keep z bounds at 0 or above - vehicles shouldn't go underground
            bounds_min = [X_RANGE[0], Y_RANGE[0], max(0, Z_RANGE[0])]
            bounds_max = [X_RANGE[1], Y_RANGE[1], Z_RANGE[1]]
            voxel_size = VOXEL_SIZE
        except ImportError:
            bounds_min = [-50, -50, 0]
            bounds_max = [50, 150, 50]
            voxel_size = 5.0

        # Store bounds for position clamping
        self.bounds_min = np.array(bounds_min)
        self.bounds_max = np.array(bounds_max)

        self.path_planner = PathPlanner(
            algorithm=path_algorithm if path_algorithm != "direct" else "astar",
            voxel_size=voxel_size,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
        )

        # Asynchronous swarm-centre planning. Off by default so headless experiments stay
        # step-for-step reproducible; the live loop turns it on so a replan never stalls
        # the vehicles (they fly the previous path, or the destination, until it lands).
        self.async_planning: bool = False
        self._plan_thread: Optional[threading.Thread] = None
        self._plan_requested_sig: Optional[tuple] = None
        self._plan_retry_after: float = 0.0
        self.jamming_handler = JammingResponse()

        # V2V channel model (LOS/NLOS, path loss, fading)
        self._channel_model: V2VChannelModel = get_channel_model()
        self.use_v2v_channel = (
            True  # Toggle: True = realistic model, False = legacy aij*gij
        )

        # State tracking
        self.formation_converged = False
        self.convergence_threshold = 20  # iterations of stable Jn
        self.Jn_history: list[float] = []
        self.rn_history: list[float] = []

        # Visualization state
        self._last_avoidance_vectors: dict = {}

        # Matrices for formation computation
        self._comm_matrix: Optional[np.ndarray] = None
        self._dist_matrix: Optional[np.ndarray] = None
        self._neighbor_matrix: Optional[np.ndarray] = None

        # Cached formation state
        self._formation_state = FormationState()

        # Agent paths
        self._agent_paths: dict[str, list[list[float]]] = {}

        # Per-agent communication quality (average phi_rij)
        self._agent_comm_quality: dict[str, float] = {}

        # Comm quality tracking for jamming detection via degradation
        # (Realistic: agents detect jamming when comm quality < PT)
        self._comm_quality_history: dict[str, list[float]] = {}
        self._baseline_comm_quality: dict[str, float] = {}
        self._baseline_samples: int = (
            10  # Samples to establish baseline before jamming detection
        )

        # Control inputs (accumulated per step)
        self._control_inputs: Optional[np.ndarray] = None

        # Per-agent discovered jamming zones (realistic: agents don't know zones until detected)
        # Maps agent_id -> list of JammingZone objects they've discovered
        self._discovered_obstacles: dict[str, list[JammingZone]] = {}
        # Maps agent_id -> set of zone IDs they've discovered (for quick lookup)
        self._known_zone_ids: dict[str, set[str]] = {}
        # Track which positions have been marked as obstacles (avoid duplicates)
        self._discovered_obstacle_positions: dict[str, list[tuple]] = {}

        # Deadlock detection - track swarm center history
        self._swarm_center_history: list[np.ndarray] = []
        self._deadlock_boost: float = (
            1.0  # Multiplier for destination control when stuck
        )
        self._deadlock_check_window: int = 50  # Check last N steps
        self._deadlock_threshold: float = 2.0  # If moved less than this, consider stuck

        print(
            f"[Controller] Initialized: formation={formation_type}, path={path_algorithm}"
        )
        if formation_type == "communication_aware":
            print(
                f"[Controller] Comm-aware params: alpha={alpha}, delta={delta}, r0={r0}, v={v}, PT={PT}"
            )

    def compute_commands(
        self,
        agents: dict,  # agent_id -> AgentState
        destination: tuple[float, float, float],
        jamming_zones: list[JammingZone],
        dt: float = 0.1,
        perceived_positions: dict[str, list[float]] = None,
        dropped_reporters: set[str] | None = None,
    ) -> dict[str, VehicleCommand]:
        """
        Compute movement commands for all agents using communication-aware formation control.

        The algorithm:
        1. Compute pairwise communication quality metrics
        2. Apply formation control: rho_ij * eij for each neighbor pair
        3. After convergence, add destination control with jamming avoidance

        Args:
            agents: Current state of all agents
            destination: Target destination [x, y, z]
            jamming_zones: List of active jamming zones
            dt: Time step
            perceived_positions: MAVLink-mediated positions (may include spoofed data).
                                 When None, uses ground-truth positions from agents dict.

        Returns:
            Dictionary mapping agent_id to VehicleCommand
        """
        agent_ids = list(agents.keys())
        n = len(agent_ids)

        if n == 0:
            return {}

        # Use MAVLink-perceived positions if available, otherwise ground truth
        if perceived_positions is not None:
            positions = np.array(
                [
                    perceived_positions.get(
                        aid,
                        agents[aid].position
                        if hasattr(agents[aid], "position")
                        else agents[aid].get("position", [0, 0, 0]),
                    )
                    for aid in agent_ids
                ]
            )
        else:
            positions = np.array(
                [
                    agents[aid].position
                    if hasattr(agents[aid], "position")
                    else agents[aid].get("position", [0, 0, 0])
                    for aid in agent_ids
                ]
            )

        # A vehicle knows its own position. The radio report, including a
        # re-signed lie, is what the other vehicles use until a drop.
        reported = np.array(positions, dtype=float, copy=True)
        for idx, aid in enumerate(agent_ids):
            agent = agents[aid]
            plant = (
                agent.position
                if hasattr(agent, "position")
                else agent.get("position", [0, 0, 0])
            )
            positions[idx] = np.array(plant, dtype=float)

        # A dropped report is not a neighbour. The reporter still flies from
        # the plant position written above.
        dropped = set(dropped_reporters or ())

        # =====================================================================
        # OBSTACLE VISIBILITY: Physical obstacles are visible, jamming is invisible
        # =====================================================================
        # Physical obstacles can be seen and avoided proactively
        # Jamming zones (LOW_JAM, HIGH_JAM) are invisible until discovered via comm degradation
        visible_obstacles = [
            z
            for z in jamming_zones
            if z.active and z.obstacle_type == ObstacleType.PHYSICAL
        ]
        invisible_jamming = [
            z
            for z in jamming_zones
            if z.active and z.obstacle_type != ObstacleType.PHYSICAL
        ]

        # Initialize matrices
        self._comm_matrix = np.zeros((n, n))
        self._dist_matrix = np.zeros((n, n))
        self._neighbor_matrix = np.zeros((n, n))

        # Reset control inputs
        control_inputs = np.zeros((n, 3))

        # =====================================================================
        # COMMUNICATION-AWARE FORMATION CONTROL
        # =====================================================================

        # Precompute obstacle geometry for V2V channel model.
        # Use per-zone ObstacleSpec so the channel model can distinguish
        # PHYSICAL blockers (force NLOS) from LOW_JAM/HIGH_JAM (in-beam
        # attenuation only).
        obstacle_specs = [zone.to_v2v_spec() for zone in jamming_zones if zone.active]
        if self.formation_type == "communication_aware":
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    # Receivers ignore a dropped reporter. The reporter still
                    # hears everyone else, and still flies from its own plant.
                    if (
                        dropped
                        and agent_ids[j] in dropped
                        and agent_ids[i] not in dropped
                    ):
                        continue

                    qi = positions[i]
                    qj = reported[j]
                    rij = calculate_distance(qi, qj)

                    # --- V2V Channel Model (realistic) or legacy aij*gij ---
                    if self.use_v2v_channel:
                        channel_quality = self._channel_model.compute_pairwise_quality(
                            i,
                            j,
                            qi,
                            qj,
                            positions,
                            obstacle_specs,
                        )
                        # Use channel quality as the base communication metric
                        aij = channel_quality
                        gij = 1.0  # Absorbed into channel model
                    else:
                        aij = calculate_aij(
                            self.alpha, self.delta, rij, self.r0, self.v
                        )
                        gij = calculate_gij(rij, self.r0)

                    # rho_ij (derivative for gradient-based formation control)
                    # The legacy gradient is only consistent with the legacy
                    # aij*gij potential. With the V2V channel active we use a
                    # neighbor-count-normalized pull that matches the Jn
                    # variance-based convergence check in _check_convergence.
                    if self.use_v2v_channel:
                        # V2V-mode: use a simple linear pull proportional to
                        # neighbor-quality deficit vs PT. This is stable under
                        # stochastic fading and preserves the original sign
                        # convention (pull i toward j when connected).
                        rho_ij = (
                            0.2 * max(0.0, aij - self.PT) if aij >= self.PT else 0.0
                        )
                    else:
                        if aij >= self.PT:
                            rho_ij = calculate_rho_ij(self.beta, self.v, rij, self.r0)
                        else:
                            rho_ij = 0

                    qi = positions[i]
                    qj = reported[j]
                    if rij > 0:
                        eij = (qi - qj) / np.sqrt(rij)
                    else:
                        eij = np.zeros(3)

                    # Apply jamming degradation: φ'_ij = φ(r_ij) * D_i * D_j
                    D_i = 1.0
                    D_j = 1.0
                    for zone in jamming_zones:
                        if zone.active:
                            D_i *= zone.get_degradation_factor(qi.tolist())
                            D_j *= zone.get_degradation_factor(qj.tolist())

                    phi_rij = gij * aij * D_i * D_j
                    self._comm_matrix[i, j] = phi_rij
                    self._dist_matrix[i, j] = rij
                    self._neighbor_matrix[i, j] = aij * D_i * D_j

                    if self.formation_converged:
                        formation_weight = 0.15
                    else:
                        formation_weight = 1.0

                    control_inputs[i] += formation_weight * rho_ij * eij
        else:
            # Use geometric formation (v_formation, line, circle, etc.)
            # Calculate formation center (centroid of all agents)
            current_center = np.mean(positions, axis=0)

            # Direction to destination for heading calculation
            dest_array = np.array(destination)
            to_dest = dest_array - current_center
            dist_to_dest = np.linalg.norm(to_dest)

            if dist_to_dest > 0.1:
                # Normalize direction
                direction = to_dest / dist_to_dest
                formation_heading = float(np.arctan2(to_dest[1], to_dest[0]))

                # Move formation center toward destination
                # The target center advances toward destination each step
                move_speed = min(
                    max(1.0, self.attraction_magnitude * 2.5), dist_to_dest
                )
                target_center = current_center + direction * move_speed
            else:
                formation_heading = 0.0
                target_center = current_center

            # Get target positions around the moving target center
            # Args order: center, num_agents, heading
            target_positions = self.geometric_formation.get_target_positions(
                target_center.tolist(), n, formation_heading
            )

            # Apply formation control - move each agent toward its target position
            formation_gain = 1.2  # Control gain for formation keeping

            for i in range(n):
                target_pos = np.array(target_positions.get(i, positions[i]))
                error = target_pos - positions[i]
                control_inputs[i] += formation_gain * error

            # Also calculate communication matrices for monitoring
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    rij = calculate_distance(positions[i], positions[j])

                    if self.use_v2v_channel:
                        channel_quality = self._channel_model.compute_pairwise_quality(
                            i,
                            j,
                            positions[i],
                            positions[j],
                            positions,
                            obstacle_specs,
                        )
                        aij = channel_quality
                        gij = 1.0
                    else:
                        aij = calculate_aij(
                            self.alpha, self.delta, rij, self.r0, self.v
                        )
                        gij = calculate_gij(rij, self.r0)

                    D_i = 1.0
                    D_j = 1.0
                    for zone in jamming_zones:
                        if zone.active:
                            D_i *= zone.get_degradation_factor(positions[i].tolist())
                            D_j *= zone.get_degradation_factor(positions[j].tolist())

                    self._comm_matrix[i, j] = gij * aij * D_i * D_j
                    self._dist_matrix[i, j] = rij
                    self._neighbor_matrix[i, j] = aij * D_i * D_j

        # Calculate performance indicators
        Jn = calculate_Jn(self._comm_matrix, self._neighbor_matrix, self.PT)
        rn = calculate_rn(self._dist_matrix, self._neighbor_matrix, self.PT)

        self.Jn_history.append(Jn)
        self.rn_history.append(rn)

        # Check convergence
        self._check_convergence()

        # =====================================================================
        # PATH PLANNING (compute paths for grid-based algorithms)
        # =====================================================================
        # Path planning only starts AFTER formation has converged
        # During formation phase, agents focus on communication-aware positioning
        #
        # OPTIMIZATION: Use SWARM CENTER for A* instead of individual agents
        # This reduces computation from N * A* to just 1 * A*
        if is_waypoint_path_algorithm(self.path_algorithm):
            if not self.formation_converged:
                # Formation phase - no path planning yet, ensure no stale paths shown
                self.path_planner.clear_all_paths()
            else:
                # Formation converged - now do path planning toward destination
                dest = np.array(destination)

                # Calculate SWARM CENTER - single path for the whole swarm
                swarm_center = np.mean(positions, axis=0)

                # Collect obstacles for path planning:
                # 1. Physical obstacles (always visible/known)
                # 2. Discovered jamming zones (from comm degradation detection)
                obstacles_for_planning = list(
                    visible_obstacles
                )  # Physical always known
                all_known_ids = set(z.id for z in visible_obstacles)

                # Add discovered jamming zones from all agents (swarm knowledge sharing)
                for agent_id in agent_ids:
                    for zone in self._discovered_obstacles.get(agent_id, []):
                        if zone.id not in all_known_ids:
                            obstacles_for_planning.append(zone)
                            all_known_ids.add(zone.id)

                # Check if swarm center path needs planning
                existing_path = self.path_planner.paths.get("swarm_center")
                needs_replan = existing_path is None or len(existing_path) == 0

                if needs_replan:
                    n_physical = len(visible_obstacles)
                    n_discovered = len(obstacles_for_planning) - n_physical
                    if self.async_planning:
                        self._request_async_plan(
                            swarm_center, dest, obstacles_for_planning
                        )
                    else:
                        print(
                            f"[Controller] SWARM CENTER needs path planning, avoiding {n_physical} physical + {n_discovered} discovered obstacles"
                        )
                        # Plan ONE path from swarm center to destination
                        path = self.path_planner.plan_path(
                            start=swarm_center,
                            goal=dest,
                            agent_id="swarm_center",
                            jamming_zones=obstacles_for_planning,
                        )
                        if path:
                            print(
                                f"[Controller] Planned swarm center path: {len(path)} waypoints"
                            )
                        else:
                            print("[Controller] FAILED to plan swarm center path")

        # =====================================================================
        # DESTINATION CONTROL (after formation converges)
        # =====================================================================
        # Clear avoidance vectors from previous frame
        self._last_avoidance_vectors = {}

        # Compute avoidance vectors even before convergence for visualization
        # This helps show obstacle avoidance behavior during the entire simulation
        if True:  # Always compute avoidance for visualization
            dest = np.array(destination)

            for i in range(n):
                agent_id = agent_ids[i]
                pos = positions[i]

                # Check if agent is currently INSIDE a jamming field (for reactive response)
                # This does NOT give prior knowledge - just checks current position
                is_jammed = False
                for jz in invisible_jamming:
                    if jz.is_in_jamming_field(pos.tolist()):
                        is_jammed = True
                        break

                # Get ALL discovered jamming zones from the swarm (knowledge sharing)
                # When ANY agent discovers jamming via comm quality < PT, ALL agents know
                # This enables proactive avoidance by non-jammed vehicles
                all_discovered_jamming = []
                discovered_ids = set()
                for other_agent_id in agent_ids:
                    for zone in self._discovered_obstacles.get(other_agent_id, []):
                        if zone.id not in discovered_ids:
                            all_discovered_jamming.append(zone)
                            discovered_ids.add(zone.id)

                # Combine obstacles the agent knows about:
                # 1. Physical obstacles (always visible/known)
                # 2. ALL discovered jamming zones from swarm (shared knowledge)
                known_obstacles = list(visible_obstacles)
                if getattr(self, "avoid_discovered", True):
                    known_obstacles = known_obstacles + all_discovered_jamming

                # =========================================================
                # WAYPOINT-FOLLOWING FOR PATH PLANNING ALGORITHMS
                # =========================================================
                # When using A*/grid-based path planning, follow waypoints instead of going directly to destination
                # This ensures vehicles actually follow the planned path that avoids obstacles
                effective_target = dest  # Default: final destination

                if is_waypoint_path_algorithm(self.path_algorithm):
                    # Get swarm center position
                    swarm_center = np.mean(positions, axis=0)

                    # Get next waypoint from planned path
                    next_waypoint = self.path_planner.get_next_waypoint(
                        swarm_center, "swarm_center", threshold=5.0
                    )

                    if next_waypoint is not None:
                        # Use waypoint as target instead of final destination
                        effective_target = np.array(next_waypoint)
                    # else: no path or reached end, fall back to final destination

                # Destination control with obstacle/jamming avoidance
                # Only avoid obstacles the agent KNOWS about (physical + discovered jamming)
                dest_control, avoidance_vec = (
                    self._compute_destination_control_with_avoidance(
                        pos, effective_target, known_obstacles, is_jammed
                    )
                )

                # Apply jamming response if jammed
                if is_jammed:
                    # Reactive response while jammed should consider active jamming zones
                    # even before swarm-wide discovery has converged.
                    response_obstacles = list(known_obstacles)
                    known_ids = {zone.id for zone in response_obstacles}
                    for zone in invisible_jamming:
                        if zone.id not in known_ids:
                            response_obstacles.append(zone)
                            known_ids.add(zone.id)
                    dest_control = self.jamming_handler.compute_response(
                        agent_id,
                        pos,
                        dest_control,
                        effective_target,
                        response_obstacles,
                    )

                # Communication-aware mode preserves its converge-then-go behavior.
                # Geometric formations should still receive destination/jamming control
                # continuously so attack zones can influence motion immediately.
                if (
                    self.formation_converged
                    or self.formation_type != "communication_aware"
                ):
                    control_inputs[i] += dest_control

                # Store NET control vector for visualization (only when avoidance is active)
                # This shows the actual direction the vehicle will move, not just avoidance
                if avoidance_vec is not None and np.linalg.norm(avoidance_vec) > 0.01:
                    net_control = control_inputs[i]
                    net_magnitude = np.linalg.norm(net_control)
                    if net_magnitude > 0.01:
                        self._last_avoidance_vectors[agent_id] = {
                            "direction": (
                                net_control / (net_magnitude + 1e-6)
                            ).tolist(),
                            "magnitude": float(net_magnitude),
                        }

        # Update formation state
        self._update_formation_state(agent_ids, positions)

        # =====================================================================
        # DEADLOCK DETECTION AND BOOST
        # =====================================================================
        # Track swarm center to detect if swarm is stuck
        swarm_center = np.mean(positions, axis=0)
        self._swarm_center_history.append(swarm_center.copy())

        # Keep only recent history
        if len(self._swarm_center_history) > self._deadlock_check_window * 2:
            self._swarm_center_history = self._swarm_center_history[
                -self._deadlock_check_window :
            ]

        # Check for deadlock after formation converges
        if (
            self.formation_converged
            and len(self._swarm_center_history) >= self._deadlock_check_window
        ):
            # Compare current position to position N steps ago
            old_center = self._swarm_center_history[-self._deadlock_check_window]
            movement = np.linalg.norm(swarm_center - old_center)

            if movement < self._deadlock_threshold:
                # STUCK! Boost destination control
                self._deadlock_boost = min(
                    3.0, self._deadlock_boost + 0.1
                )  # Gradual increase
                print(
                    f"[Controller] DEADLOCK DETECTED: moved only {movement:.2f} units in {self._deadlock_check_window} steps, boost={self._deadlock_boost:.2f}"
                )

                # Apply boost to all control inputs toward destination
                dest = np.array(destination)
                for i in range(n):
                    to_dest = dest - positions[i]
                    dist_to_dest = np.linalg.norm(to_dest)
                    if dist_to_dest > 1.0:
                        boost_control = (
                            (to_dest / dist_to_dest)
                            * self.attraction_magnitude
                            * (self._deadlock_boost - 1.0)
                        )
                        control_inputs[i] += boost_control
            else:
                # Moving fine, reduce boost
                self._deadlock_boost = max(1.0, self._deadlock_boost - 0.05)

        # =====================================================================
        # JAMMING DETECTION VIA COMMUNICATION QUALITY < PT (REALISTIC)
        # =====================================================================
        # Agents detect jamming when comm quality drops below PT (same threshold as LLM assistance)
        # This is the ONLY way to discover invisible jamming zones - no prior knowledge!
        # Use GLOBAL tracking to avoid duplicate obstacle detection from multiple agents
        if not hasattr(self, "_global_discovered_positions"):
            self._global_discovered_positions = set()

        for i, agent_id in enumerate(agent_ids):
            if not getattr(self, "mark_discovered_jamming", True):
                break
            current = self._agent_comm_quality.get(agent_id, 1.0)

            # Only detect after baseline is established (first N samples)
            history = self._comm_quality_history.get(agent_id, [])
            if len(history) <= self._baseline_samples:
                continue

            # Detect jamming when comm quality < PT (same threshold as LLM assistance)
            # This unifies detection - both path replanning AND LLM assistance trigger at same point
            if current > 0 and current < self.PT:
                # Round position to LARGER grid (20 units) to reduce duplicates
                # This means obstacles within 20 units of each other are considered the same
                grid_size = 20
                pos_rounded = (
                    round(positions[i][0] / grid_size) * grid_size,
                    round(positions[i][1] / grid_size) * grid_size,
                    round(positions[i][2] / grid_size) * grid_size,
                )

                # Check GLOBAL set - if any agent already detected this area, skip
                # Limit total discovered obstacles to prevent runaway detection
                max_obstacles = 10
                total_obstacles = sum(
                    len(obs) for obs in self._discovered_obstacles.values()
                )

                if (
                    pos_rounded not in self._global_discovered_positions
                    and total_obstacles < max_obstacles
                ):
                    print(
                        f"[Controller] {agent_id} DETECTED JAMMING via comm quality < PT: "
                        f"quality={current:.3f} (PT={self.PT:.3f})"
                    )

                    # Default mark is a 5 m blob on the 20 m grid at the vehicle.
                    # discover_true_zone records the jam the vehicle is actually inside.
                    import time

                    true_zone = None
                    if getattr(self, "discover_true_zone", False):
                        for zone in jamming_zones:
                            if (
                                zone.active
                                and zone.obstacle_type != ObstacleType.PHYSICAL
                                and zone.is_in_jamming_field(positions[i].tolist())
                            ):
                                true_zone = zone
                                break
                        if (
                            true_zone is None
                            or true_zone.id in self._global_discovered_positions
                        ):
                            continue
                    if true_zone is not None:
                        estimated_obstacle = JammingZone(
                            id=f"discovered_{true_zone.id}",
                            center=list(true_zone.center),
                            radius=true_zone.radius,
                            intensity=true_zone.intensity,
                            active=True,
                            obstacle_type=getattr(
                                self, "discover_as", true_zone.obstacle_type
                            ),
                            kappa_j=getattr(self, "discover_kappa", None),
                        )
                        pos_rounded = tuple(true_zone.center)
                        self._global_discovered_positions.add(true_zone.id)
                    else:
                        estimated_obstacle = JammingZone(
                            id=f"discovered_{agent_id}_{int(time.time() * 1000)}",
                            center=positions[i].tolist(),
                            radius=5.0,
                            intensity=1.0,
                            active=True,
                            obstacle_type=ObstacleType.LOW_JAM,
                        )
                        self._global_discovered_positions.add(pos_rounded)

                    # Add to discovered obstacles for this agent
                    if agent_id not in self._discovered_obstacles:
                        self._discovered_obstacles[agent_id] = []
                    self._discovered_obstacles[agent_id].append(estimated_obstacle)

                    if agent_id not in self._discovered_obstacle_positions:
                        self._discovered_obstacle_positions[agent_id] = []
                    self._discovered_obstacle_positions[agent_id].append(pos_rounded)

                    # Add to known zone IDs
                    if agent_id not in self._known_zone_ids:
                        self._known_zone_ids[agent_id] = set()
                    self._known_zone_ids[agent_id].add(estimated_obstacle.id)

                    # Trigger path replan by clearing swarm center path
                    self.path_planner.clear_path("swarm_center")
                    print(
                        f"[Controller] Marked obstacle at {pos_rounded}, triggering path replan (total: {total_obstacles + 1})"
                    )

        # Create commands
        commands = {}
        max_control_magnitude = 10.0  # Limit control input magnitude to prevent runaway

        for i, agent_id in enumerate(agent_ids):
            # Clamp control inputs to prevent extreme values
            vel = control_inputs[i]
            # Apply local jamming speed attenuation across all formation modes.
            # This prevents jamming zones from feeling like "no-op" areas in geometric runs.
            local_degradation = 1.0
            for zone in jamming_zones:
                if zone.active:
                    local_degradation *= zone.get_degradation_factor(
                        positions[i].tolist()
                    )
            if local_degradation < 0.999:
                vel = vel * max(0.15, float(local_degradation))

            vel_magnitude = np.linalg.norm(vel)
            if vel_magnitude > max_control_magnitude:
                vel = vel * (max_control_magnitude / vel_magnitude)
                print(
                    f"[Controller] WARNING: Clamped control for {agent_id} from {vel_magnitude:.1f} to {max_control_magnitude}"
                )

            # Calculate new target position
            new_pos = positions[i] + vel * dt

            # Clamp position to world bounds
            new_pos = np.clip(new_pos, self.bounds_min, self.bounds_max)

            # Calculate heading from velocity
            heading = (
                float(np.arctan2(vel[1], vel[0]))
                if np.linalg.norm(vel[:2]) > 0.01
                else 0.0
            )

            commands[agent_id] = VehicleCommand(
                agent_id=agent_id,
                target_position=new_pos.tolist(),
                velocity=vel.tolist(),
                heading=heading,
            )

            # Store full path history (trail)
            if agent_id not in self._agent_paths:
                self._agent_paths[agent_id] = []
            self._agent_paths[agent_id].append(new_pos.tolist())

            # Cap at 2000 points max to prevent memory issues
            if len(self._agent_paths[agent_id]) > 2000:
                self._agent_paths[agent_id] = self._agent_paths[agent_id][-2000:]

        return commands

    def _compute_destination_control(
        self,
        pos: np.ndarray,
        dest: np.ndarray,
        jamming_zones: list[JammingZone],
        is_jammed: bool,
    ) -> np.ndarray:
        """
        Compute destination-reaching control with obstacle/jamming zone avoidance.

        Combines destination control with obstacle avoidance.
        Uses behavior-based control when path_algorithm is "direct".
        """
        control = np.zeros(3)

        if self.path_algorithm == "direct":
            # Direct destination with behavior-based obstacle avoidance
            control = self._behavior_based_control(pos, dest, jamming_zones)
        else:
            # Simple destination control with avoidance
            control = self._simple_destination_control(pos, dest, jamming_zones)

        return control

    def _compute_destination_control_with_avoidance(
        self,
        pos: np.ndarray,
        dest: np.ndarray,
        jamming_zones: list[JammingZone],
        is_jammed: bool = False,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Compute destination control and return both control vector and avoidance component.

        Returns:
            Tuple of (control_vector, avoidance_vector)
        """
        control = np.zeros(3)
        avoidance = np.zeros(3)

        if self.path_algorithm == "direct":
            # Direct destination with behavior-based obstacle avoidance
            control, avoidance = self._behavior_based_control_with_avoidance(
                pos, dest, jamming_zones
            )
        else:
            # Simple destination control with avoidance
            control, avoidance = self._simple_destination_control_with_avoidance(
                pos, dest, jamming_zones
            )

        return control, avoidance

    def _behavior_based_control(
        self,
        pos: np.ndarray,
        dest: np.ndarray,
        jamming_zones: list[JammingZone],
    ) -> np.ndarray:
        """
        Behavior-based obstacle avoidance for direct path planning.

        Behavior depends on obstacle type:
        - physical: Hard avoid (must path around completely)
        - high_jam: Strong avoid (large buffer zone)
        - low_jam: Cautious proceed (normal buffer zone)
        """
        control = np.zeros(3)
        has_obstacle_influence = False

        # Check for obstacle/jamming zone influence
        for zone in jamming_zones:
            if not zone.active:
                continue

            obstacle_pos = np.array(zone.center)
            # Use jamming radius for jamming types, physical radius for physical
            obstacle_type = getattr(zone, "obstacle_type", ObstacleType.LOW_JAM)
            if obstacle_type == ObstacleType.PHYSICAL:
                effective_radius = zone.radius
            else:
                effective_radius = zone.jamming_radius

            # Calculate distance to obstacle center
            dist_to_center = np.linalg.norm(pos - obstacle_pos)

            # Buffer zones based on obstacle type
            if obstacle_type == ObstacleType.PHYSICAL:
                # Physical obstacles: must hard avoid
                buffer_zone = effective_radius + self.buffer_zone * 2.0
                wall_follow_zone_dist = effective_radius + self.wall_follow_zone * 2.0
            elif obstacle_type == ObstacleType.HIGH_JAM:
                # High-power jamming: strong avoid
                buffer_zone = effective_radius + self.buffer_zone * 1.5
                wall_follow_zone_dist = effective_radius + self.wall_follow_zone * 1.5
            else:  # LOW_JAM (default)
                # Low-power jamming: cautious proceed
                buffer_zone = effective_radius + self.buffer_zone
                wall_follow_zone_dist = effective_radius + self.wall_follow_zone

            if dist_to_center < buffer_zone:
                has_obstacle_influence = True

                if dist_to_center < wall_follow_zone_dist:
                    # Strong avoidance when very close
                    avoidance = self._obstacle_avoidance_3d(
                        pos, obstacle_pos, effective_radius
                    )
                    control += avoidance
                    # Minimal destination control when very close to obstacle
                    control += self._destination_control_3d(pos, dest, weight=0.2)
                else:
                    # Wall following when in outer buffer zone
                    if dist_to_center > 0:
                        wall_normal = (pos - obstacle_pos) / dist_to_center
                        wall_pos = obstacle_pos + wall_normal * effective_radius
                        wall_follow = self._wall_following_3d(
                            pos, dest, wall_pos, wall_normal
                        )
                        control += wall_follow
                    # Reduced destination control during wall following
                    control += self._destination_control_3d(pos, dest, weight=0.3)

        # If not influenced by any obstacle, apply normal destination control
        if not has_obstacle_influence:
            control += self._destination_control_3d(pos, dest, weight=1.0)

        return control

    def _behavior_based_control_with_avoidance(
        self,
        pos: np.ndarray,
        dest: np.ndarray,
        jamming_zones: list[JammingZone],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Behavior-based control that also returns the avoidance component.

        Returns:
            Tuple of (total_control, avoidance_component)
        """
        control = np.zeros(3)
        total_avoidance = np.zeros(3)
        has_obstacle_influence = False

        # Check for obstacle/jamming zone influence
        for zone in jamming_zones:
            if not zone.active:
                continue

            obstacle_pos = np.array(zone.center)
            obstacle_type = getattr(zone, "obstacle_type", ObstacleType.LOW_JAM)

            # Use jamming radius for jamming types, physical radius for physical
            if obstacle_type == ObstacleType.PHYSICAL:
                effective_radius = zone.radius
            else:
                effective_radius = zone.jamming_radius

            dist_to_center = np.linalg.norm(pos - obstacle_pos)

            # Buffer zones based on obstacle type
            if obstacle_type == ObstacleType.PHYSICAL:
                buffer_zone = effective_radius + self.buffer_zone * 2.0
                wall_follow_zone_dist = effective_radius + self.wall_follow_zone * 2.0
            elif obstacle_type == ObstacleType.HIGH_JAM:
                buffer_zone = effective_radius + self.buffer_zone * 1.5
                wall_follow_zone_dist = effective_radius + self.wall_follow_zone * 1.5
            else:  # LOW_JAM
                buffer_zone = effective_radius + self.buffer_zone
                wall_follow_zone_dist = effective_radius + self.wall_follow_zone

            if dist_to_center < buffer_zone:
                has_obstacle_influence = True

                if dist_to_center < wall_follow_zone_dist:
                    avoidance = self._obstacle_avoidance_3d(
                        pos, obstacle_pos, effective_radius
                    )
                    control += avoidance
                    total_avoidance += avoidance
                    # INCREASED: Ensure meaningful destination control even near obstacles
                    control += self._destination_control_3d(pos, dest, weight=0.5)
                else:
                    if dist_to_center > 0:
                        wall_normal = (pos - obstacle_pos) / dist_to_center
                        wall_pos = obstacle_pos + wall_normal * effective_radius
                        wall_follow = self._wall_following_3d(
                            pos, dest, wall_pos, wall_normal
                        )
                        control += wall_follow
                        total_avoidance += wall_follow * 0.5
                    # INCREASED: Better destination pull in buffer zone
                    control += self._destination_control_3d(pos, dest, weight=0.6)

        # ALWAYS add minimum destination control to prevent deadlock
        # This ensures forward progress even when surrounded by obstacles
        min_dest_control = self._destination_control_3d(pos, dest, weight=0.3)
        control += min_dest_control

        if not has_obstacle_influence:
            # No obstacles - strong destination control
            control += self._destination_control_3d(pos, dest, weight=0.7)

        return control, total_avoidance

    def _simple_destination_control_with_avoidance(
        self,
        pos: np.ndarray,
        dest: np.ndarray,
        jamming_zones: list[JammingZone],
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Simple destination control that also returns the avoidance component.

        Returns:
            Tuple of (total_control, avoidance_component)
        """
        am = self.attraction_magnitude
        bm = self.distance_threshold

        # Direction to destination
        dest_vector = dest - pos
        dist_to_dest = np.linalg.norm(dest_vector)

        if dist_to_dest < 0.1:
            return np.zeros(3), np.zeros(3)

        dest_direction = dest_vector / dist_to_dest
        if dist_to_dest > bm:
            control_param = am
        else:
            control_param = am * (dist_to_dest / bm)

        dest_control = dest_direction * control_param

        # Add jamming zone avoidance
        avoidance = np.zeros(3)

        for zone in jamming_zones:
            if not zone.active:
                continue

            center = np.array(zone.center)
            to_agent = pos - center
            dist = np.linalg.norm(to_agent)

            # Use obstacle type to determine buffer multiplier
            obstacle_type = getattr(zone, "obstacle_type", ObstacleType.LOW_JAM)
            if obstacle_type == ObstacleType.PHYSICAL:
                buffer_mult = 2.0
                effective_radius = zone.radius
            elif obstacle_type == ObstacleType.HIGH_JAM:
                buffer_mult = 1.5
                effective_radius = zone.jamming_radius
            else:  # LOW_JAM
                buffer_mult = 1.0
                effective_radius = zone.jamming_radius

            buffer = effective_radius + self.buffer_zone * buffer_mult
            wall_follow = effective_radius + self.wall_follow_zone * buffer_mult

            if dist < buffer and dist > 0:
                if dist < wall_follow:
                    avoidance_strength = self.avoidance_magnitude * np.exp(
                        -0.3 * (dist - effective_radius)
                    )
                    avoidance += (to_agent / dist) * avoidance_strength
                    # INCREASED: Don't reduce dest_control as much to prevent deadlock
                    dest_control *= 0.5
                else:
                    avoidance_strength = 2.0 * (
                        1.0 - (dist - wall_follow) / (buffer - wall_follow)
                    )
                    avoidance += (to_agent / dist) * avoidance_strength
                    dest_control *= 0.6

        # ALWAYS maintain minimum destination pull to prevent deadlock
        dest_norm = np.linalg.norm(dest - pos)
        if dest_norm > 0.1:
            min_dest_pull = (dest - pos) / dest_norm * self.attraction_magnitude * 0.3
            dest_control = np.maximum(
                np.abs(dest_control), np.abs(min_dest_pull)
            ) * np.sign(dest_control + min_dest_pull + 1e-6)

        return dest_control + avoidance, avoidance

    def _destination_control_3d(
        self,
        pos: np.ndarray,
        dest: np.ndarray,
        weight: float = 1.0,
    ) -> np.ndarray:
        """
        Destination-reaching control input - attracts agent toward goal.
        """
        am = self.attraction_magnitude
        bm = self.distance_threshold

        dest_vector = dest - pos
        dist_to_dest = np.linalg.norm(dest_vector)

        if dist_to_dest < 0.1:
            return np.zeros(3)

        dest_direction = dest_vector / dist_to_dest

        # Scale control input based on distance
        if dist_to_dest > bm:
            control_param = am
        else:
            control_param = am * (dist_to_dest / bm)

        return weight * dest_direction * control_param

    def _obstacle_avoidance_3d(
        self,
        pos: np.ndarray,
        obstacle_pos: np.ndarray,
        obstacle_radius: float,
    ) -> np.ndarray:
        """
        Obstacle avoidance control - repels agent from obstacles/jamming zones.
        """
        ao = self.avoidance_magnitude
        bo = self.buffer_zone

        # Vector away from obstacle
        obstacle_vector = pos - obstacle_pos
        dist_to_obstacle = np.linalg.norm(obstacle_vector)

        if dist_to_obstacle < (obstacle_radius + bo) and dist_to_obstacle > 0:
            avoidance_direction = obstacle_vector / dist_to_obstacle

            # Exponential scaling for aggressive close-range avoidance
            proximity_factor = np.exp(-0.3 * (dist_to_obstacle - obstacle_radius))
            control_param = (
                ao
                * proximity_factor
                * (1 + 1 / (dist_to_obstacle - obstacle_radius + 0.1))
            )

            return avoidance_direction * control_param

        return np.zeros(3)

    def _wall_following_3d(
        self,
        pos: np.ndarray,
        dest: np.ndarray,
        wall_pos: np.ndarray,
        wall_normal: np.ndarray,
    ) -> np.ndarray:
        """
        Wall-following control - guides agent around obstacle boundaries.
        """
        af = 2.0  # Wall following force
        df = 12.0  # Desired distance from wall

        # Calculate perpendicular distance to wall
        distance_to_wall = np.dot(pos - wall_pos, wall_normal)

        # Create tangent direction using cross product
        if abs(wall_normal[2]) < 0.9:
            reference = np.array([0, 0, 1])
        else:
            reference = np.array([1, 0, 0])

        tangent1 = np.cross(wall_normal, reference)
        tangent1 = tangent1 / (np.linalg.norm(tangent1) + 1e-6)

        # Get direction to destination
        to_dest = dest - pos
        to_dest_norm = np.linalg.norm(to_dest)
        if to_dest_norm > 0:
            to_dest = to_dest / to_dest_norm

        # Project destination direction onto tangent plane
        tangent_dest = to_dest - np.dot(to_dest, wall_normal) * wall_normal
        tangent_dest_norm = np.linalg.norm(tangent_dest)
        if tangent_dest_norm > 0:
            tangent_direction = tangent_dest / tangent_dest_norm
        else:
            tangent_direction = tangent1

        # Wall following behavior
        if abs(distance_to_wall) > df:
            # Correction when too close or too far from wall
            correction = -np.sign(distance_to_wall) * wall_normal
            control = af * (0.4 * tangent_direction + 0.6 * correction)
        else:
            # Wall following when at good distance
            control = 1.2 * af * tangent_direction

        return control

    def _simple_destination_control(
        self,
        pos: np.ndarray,
        dest: np.ndarray,
        jamming_zones: list[JammingZone],
    ) -> np.ndarray:
        """
        Simple destination control with basic avoidance (non-behavior mode).
        Uses obstacle type to determine avoidance behavior.
        """
        am = self.attraction_magnitude
        bm = self.distance_threshold

        # Direction to destination
        dest_vector = dest - pos
        dist_to_dest = np.linalg.norm(dest_vector)

        if dist_to_dest < 0.1:
            return np.zeros(3)

        dest_direction = dest_vector / dist_to_dest

        # Scale control based on distance
        if dist_to_dest > bm:
            control_param = am
        else:
            control_param = am * (dist_to_dest / bm)

        dest_control = dest_direction * control_param

        # Add jamming zone avoidance based on obstacle type
        avoidance = np.zeros(3)

        for zone in jamming_zones:
            if not zone.active:
                continue

            center = np.array(zone.center)
            to_agent = pos - center
            dist = np.linalg.norm(to_agent)

            # Determine buffer multiplier based on obstacle type
            obstacle_type = getattr(zone, "obstacle_type", ObstacleType.LOW_JAM)
            if obstacle_type == ObstacleType.PHYSICAL:
                buffer_mult = 2.0
                effective_radius = zone.radius
            elif obstacle_type == ObstacleType.HIGH_JAM:
                buffer_mult = 1.5
                effective_radius = zone.jamming_radius
            else:  # LOW_JAM
                buffer_mult = 1.0
                effective_radius = zone.jamming_radius

            buffer = effective_radius + self.buffer_zone * buffer_mult
            wall_follow = effective_radius + self.wall_follow_zone * buffer_mult

            if dist < buffer and dist > 0:
                if dist < wall_follow:
                    avoidance_strength = self.avoidance_magnitude * np.exp(
                        -0.3 * (dist - effective_radius)
                    )
                    avoidance += (to_agent / dist) * avoidance_strength
                    # INCREASED: Don't reduce dest_control as much to prevent deadlock
                    dest_control *= 0.5
                else:
                    avoidance_strength = 2.0 * (
                        1.0 - (dist - wall_follow) / (buffer - wall_follow)
                    )
                    avoidance += (to_agent / dist) * avoidance_strength
                    dest_control *= 0.6

        # ALWAYS maintain minimum destination pull to prevent deadlock
        dest_norm = np.linalg.norm(dest - pos)
        if dest_norm > 0.1:
            min_dest_pull = (dest - pos) / dest_norm * self.attraction_magnitude * 0.3
            dest_control += min_dest_pull

        return dest_control + avoidance

    def _check_convergence(self):
        """
        Check if formation has converged based on Jn stabilizing.

        When the V2V channel model is active, stochastic fading causes Jn to
        fluctuate every tick, so exact equality never holds.  Use a variance-
        based check instead: converge when the standard deviation of recent Jn
        values is small relative to the mean.
        """
        if len(self.Jn_history) < self.convergence_threshold:
            return

        recent = self.Jn_history[-self.convergence_threshold :]

        if self.use_v2v_channel:
            mean_jn = np.mean(recent)
            std_jn = np.std(recent)
            # Converge when std < 5% of mean (or absolute < 0.02)
            if mean_jn > 0.01 and (std_jn < 0.05 * mean_jn or std_jn < 0.02):
                if not self.formation_converged:
                    print(
                        f"[Controller] Formation converged (V2V)! Jn={mean_jn:.4f} std={std_jn:.4f}"
                    )
                    print("[Controller] Now moving toward destination...")
                    self.formation_converged = True
        else:
            rounded = [round(x, 4) for x in recent]
            if len(set(rounded)) == 1:
                if not self.formation_converged:
                    print(f"[Controller] Formation converged! Jn={recent[-1]:.4f}")
                    print("[Controller] Now moving toward destination...")
                    self.formation_converged = True

    def _update_formation_state(self, agent_ids: list[str], positions: np.ndarray):
        """Update cached formation state."""
        n = len(agent_ids)

        # Determine neighbors and communication quality
        roles = {}
        neighbors = {}
        agent_comm_quality = {}  # Per-agent average phi_rij

        for i, aid in enumerate(agent_ids):
            # Find neighbors (agents with aij > PT)
            agent_neighbors = [
                agent_ids[j]
                for j in range(n)
                if i != j and self._neighbor_matrix[i, j] > self.PT
            ]
            neighbors[aid] = agent_neighbors

            # Calculate per-agent average phi_rij (communication quality)
            # phi_rij = gij * aij is stored in _comm_matrix
            neighbor_count = 0
            phi_sum = 0.0
            all_link_phi = []
            for j in range(n):
                if i == j:
                    continue
                all_link_phi.append(float(self._comm_matrix[i, j]))
                if self._neighbor_matrix[i, j] > self.PT:
                    phi_sum += self._comm_matrix[i, j]
                    neighbor_count += 1

            if neighbor_count > 0:
                agent_comm_quality[aid] = phi_sum / neighbor_count
            elif all_link_phi:
                # Keep comm-quality telemetry meaningful even when no links exceed PT.
                # This ensures comm model output is visible across all formations.
                agent_comm_quality[aid] = float(sum(all_link_phi) / len(all_link_phi))
            else:
                agent_comm_quality[aid] = 0.0

            # Communication-aware formation is DISTRIBUTED - no leader/follower roles
            # Only geometric formations have hierarchical roles
            if self.formation_type == "communication_aware":
                roles[aid] = None  # No role in distributed control
            else:
                # Assign roles for geometric formations
                if i == 0:
                    roles[aid] = FormationRole.LEADER
                elif len(agent_neighbors) >= 3:
                    roles[aid] = FormationRole.WINGMAN
                else:
                    roles[aid] = FormationRole.FOLLOWER

        # Store per-agent comm quality for API access
        self._agent_comm_quality = agent_comm_quality

        # Track comm quality history and establish baseline for jamming detection
        # (Realistic: agents detect jamming through comm quality drop)
        for aid in agent_ids:
            current_quality = agent_comm_quality.get(aid, 0.0)

            # Initialize history if needed
            if aid not in self._comm_quality_history:
                self._comm_quality_history[aid] = []

            # Add current quality to history
            self._comm_quality_history[aid].append(current_quality)

            # Keep history bounded (last 100 samples)
            if len(self._comm_quality_history[aid]) > 100:
                self._comm_quality_history[aid] = self._comm_quality_history[aid][-100:]

            # Establish baseline from first N samples (before hitting jamming)
            history = self._comm_quality_history[aid]
            if len(history) <= self._baseline_samples:
                # Still building baseline - use mean of current history
                self._baseline_comm_quality[aid] = (
                    sum(history) / len(history) if history else 0.97
                )

        # Calculate formation error (deviation from optimal comm quality)
        if n > 1:
            error = 1.0 - (self.Jn_history[-1] if self.Jn_history else 0.0)
        else:
            error = 0.0

        self._formation_state = FormationState(
            converged=self.formation_converged,
            formation_error=float(error),
            average_comm_quality=float(self.Jn_history[-1]) if self.Jn_history else 0.0,
            average_neighbor_distance=float(self.rn_history[-1])
            if self.rn_history
            else 0.0,
            roles={k: v for k, v in roles.items()},
            neighbors=neighbors,
        )

    def get_formation_state(self) -> FormationState:
        """Get current formation status."""
        return self._formation_state

    def get_agent_comm_quality(self, agent_id: str) -> float:
        """Get per-agent communication quality (average phi_rij)."""
        return self._agent_comm_quality.get(agent_id, 0.0)

    def get_all_agent_comm_quality(self) -> dict[str, float]:
        """Get communication quality for all agents."""
        return self._agent_comm_quality.copy()

    # ------------------------------------------------------------------
    # Asynchronous swarm-centre planning (live loop only)
    # ------------------------------------------------------------------

    def planning_in_flight(self) -> bool:
        return self._plan_thread is not None and self._plan_thread.is_alive()

    def _request_async_plan(
        self,
        start: np.ndarray,
        goal: np.ndarray,
        obstacles: list[JammingZone],
    ) -> None:
        """Plan the swarm-centre path on a worker thread.

        The control loop keeps running on the previous path (or straight at the destination)
        while the plan is computed. If the known-obstacle set changes while a plan is in
        flight, the landed path is discarded so the next step requests a fresh one.
        """
        sig = tuple(sorted(zone.id for zone in obstacles))
        self._plan_requested_sig = sig
        if self.planning_in_flight():
            return
        # A failed plan leaves the path empty, which would re-request every step.
        if time.monotonic() < self._plan_retry_after:
            return

        start = np.array(start, dtype=float)
        goal = np.array(goal, dtype=float)
        zones = list(obstacles)
        planner = self.path_planner

        def _run() -> None:
            try:
                path = planner.plan_path(
                    start=start, goal=goal, agent_id="swarm_center", jamming_zones=zones
                )
            except (
                Exception
            ) as exc:  # pragma: no cover - planner failure is logged, not fatal
                print(f"[Controller] async plan failed: {exc}")
                self._plan_retry_after = time.monotonic() + 2.0
                return
            if not path:
                self._plan_retry_after = time.monotonic() + 2.0
            if self._plan_requested_sig != sig:
                # Obstacles changed under us; this path avoids the wrong set.
                planner.clear_path("swarm_center")
                return
            print(
                f"[Controller] Async swarm center path landed: "
                f"{len(path) if path else 0} waypoints, {len(zones)} obstacles"
            )

        self._plan_thread = threading.Thread(
            target=_run, daemon=True, name="swarm-plan"
        )
        self._plan_thread.start()

    def get_path_for_agent(self, agent_id: str) -> Optional[list[list[float]]]:
        """Get recorded path for an agent."""
        return self._agent_paths.get(agent_id)

    def get_all_traveled_paths(
        self, short: bool = False
    ) -> dict[str, list[list[float]]]:
        """
        Get all traveled paths (trail history) for visualization.

        Args:
            short: If True, return only last 100 points (short trail)
        """
        if short:
            return {
                agent_id: path[-100:] if len(path) > 100 else path
                for agent_id, path in self._agent_paths.items()
            }
        return self._agent_paths.copy()

    def get_planned_waypoints(self) -> dict[str, list[list[float]]]:
        """
        Get planned waypoints from path planner.
        Returns dict with "swarm_center" -> list of [x, y, z] waypoints.
        (Swarm center path is shared by all agents for efficiency)
        """
        return self.path_planner.get_all_paths()

    def get_communication_links(self) -> list[dict]:
        """
        Get all communication links between agents.

        Shows both strong links (aij >= PT) and weak/degraded links.

        Returns:
            List of dicts with: {
                "from": agent_id,
                "to": agent_id,
                "quality": phi_rij (0-1),
                "distance": rij,
                "strong": bool (True if aij >= PT)
            }
        """
        links = []

        if self._neighbor_matrix is None or self._comm_matrix is None:
            return links

        n = self._neighbor_matrix.shape[0]
        agent_ids = (
            list(self._formation_state.neighbors.keys())
            if self._formation_state.neighbors
            else []
        )

        if len(agent_ids) != n:
            # Fallback to generic IDs
            agent_ids = [f"agent{i + 1}" for i in range(n)]

        link_states = (
            self._channel_model.get_link_states() if self.use_v2v_channel else {}
        )

        # Only add each link once (i < j to avoid duplicates)
        for i in range(n):
            for j in range(i + 1, n):
                quality = (
                    float(self._comm_matrix[i, j])
                    if self._comm_matrix is not None
                    else 0
                )
                aij = float(self._neighbor_matrix[i, j])

                # Show links if there's any meaningful communication (quality > 0.3)
                # or if agents are close enough to potentially communicate
                if quality > 0.3 or aij > 0.5:
                    link_info = {
                        "from": agent_ids[i],
                        "to": agent_ids[j],
                        "quality": quality,
                        "distance": float(self._dist_matrix[i, j])
                        if self._dist_matrix is not None
                        else 0,
                        "strong": aij >= self.PT,
                    }
                    # Include V2V channel link type if available
                    if self.use_v2v_channel:
                        ls = link_states.get((min(i, j), max(i, j)))
                        if ls is not None:
                            link_info["link_type"] = ls.link_type.value
                            link_info["path_loss_db"] = round(ls.path_loss_db, 1)
                            link_info["snr_db"] = round(ls.snr_db, 1)
                            link_info["jam_attenuation_db"] = round(
                                ls.jam_attenuation_db, 1
                            )
                    links.append(link_info)

        return links

    def get_visualization_data(self) -> dict:
        """
        Get all visualization data for the frontend.

        Returns:
            Dict with communication_links, waypoints, formation_state, avoidance_vectors
        """
        return {
            "communication_links": self.get_communication_links(),
            "waypoints": self.get_planned_waypoints(),
            "avoidance_vectors": self.get_avoidance_vectors(),
            "formation": {
                "converged": self.formation_converged,
                "type": self.formation_type,
                "path_algorithm": self.path_algorithm,
                "Jn": self.Jn_history[-1] if self.Jn_history else 0,
                "rn": self.rn_history[-1] if self.rn_history else 0,
            },
        }

    def get_avoidance_vectors(self) -> dict:
        """
        Get current avoidance vectors for each agent.

        Returns:
            Dict mapping agent_id to avoidance vector info
        """
        return (
            self._last_avoidance_vectors
            if hasattr(self, "_last_avoidance_vectors")
            else {}
        )

    def reset(self):
        """Reset controller state."""
        self.formation_converged = False
        self.Jn_history.clear()
        self.rn_history.clear()
        self._agent_paths.clear()
        self.path_planner.clear_all_paths()
        self.jamming_handler.reset()
        # Reset per-agent discovered obstacles (realistic: agents forget discovered zones on reset)
        self._discovered_obstacles.clear()
        self._known_zone_ids.clear()
        self._discovered_obstacle_positions.clear()
        # Reset global discovered positions
        if hasattr(self, "_global_discovered_positions"):
            self._global_discovered_positions.clear()
        # Reset comm quality tracking for jamming detection
        self._comm_quality_history.clear()
        self._baseline_comm_quality.clear()
        # Reset deadlock detection
        self._swarm_center_history.clear()
        self._deadlock_boost = 1.0
        print("[Controller] Reset")

    def get_discovered_obstacles(self) -> list[dict]:
        """
        Get all discovered obstacles for visualization (minimap).

        Returns:
            List of obstacle dicts with center, radius, discovered_by
        """
        obstacles = []
        for agent_id, agent_obstacles in self._discovered_obstacles.items():
            for obs in agent_obstacles:
                obstacles.append(
                    {
                        "id": obs.id,
                        "center": obs.center,
                        "radius": obs.radius,
                        "discovered_by": agent_id,
                    }
                )
        return obstacles

    def set_formation_type(self, formation_type: str):
        """Change formation type."""
        valid_types = ["communication_aware"] + FORMATION_TYPES
        if formation_type in valid_types:
            self.formation_type = formation_type
            if formation_type != "communication_aware":
                self.geometric_formation.set_formation_type(formation_type)
            print(f"[Controller] Formation changed to: {formation_type}")

    def set_path_algorithm(self, algorithm: str):
        """Change path planning algorithm."""
        available = get_available_path_algorithms()
        if algorithm not in available:
            raise ValueError(
                f"Unknown algorithm: {algorithm}. Available path algorithms: {available}"
            )
        self.path_algorithm = algorithm
        self.path_planner.set_algorithm(algorithm)
        print(f"[Controller] Path algorithm changed to: {algorithm}")


# Singleton controller instance
_controller: Optional[UnifiedController] = None


def get_controller() -> UnifiedController:
    """Get or create controller instance."""
    global _controller
    if _controller is None:
        _controller = UnifiedController()
        if os.getenv("SWARM_SQUAD_SKIRT") == "1":
            # Ep2 flies the corrected Table V skirt: the real jam, then the plan.
            _controller.discover_true_zone = True
            _controller.avoid_discovered = False
    return _controller


def reset_controller():
    """Reset the global controller."""
    global _controller
    if _controller:
        _controller.reset()
    _controller = None
