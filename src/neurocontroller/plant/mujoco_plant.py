import os
import sys
from typing import List, Tuple

import mujoco
import numpy as np
import structlog
from neurocontroller.config.module_params import TrajGeneratorType
from neurocontroller.config.plant_config import PlantConfig
from neurocontroller.utils_common.utils import TrialSection, get_current_section

from .plant_models import EEData, JointData, PlantPlotData

BIO_ARM_CODE_ENV = "BIO_ARM_CODE"
ELBOW_MODEL = os.path.join("assets", "myo_sim", "elbow", "myoelbow_1dof6muscles.xml")   # in bio-arm-code
EE_SITE = "wrist"           # end effector: the wrist of the model

# allocator (OnlineSolver of bio-arm-code): cost (1 - W) u^p + W u ln u, saturation at rho_max of the zonotope
W = 0.2
P_VALUE = 3.0
RHO_MAX = 0.98
T_C_MS = 5.0    # time constant [ms] of the activations (ActivationCompensator); None: u = act_target

SHOULDER, ELBOW, HAND = range(3)    # order of joint_data, as in PlantSimulator and plant_plotting


def _bio_arm_code():
    """Arm, OnlineSolver and ActivationCompensator of bio-arm-code, and its folder."""
    path = os.getenv(BIO_ARM_CODE_ENV)
    if not path or not os.path.isfile(os.path.join(path, "src", "model", "arm.py")):
        raise RuntimeError(
            f"set {BIO_ARM_CODE_ENV} to the folder of bio-arm-code (the one with src/model/arm.py), got {path!r}"
        )
    if path not in sys.path:
        sys.path.insert(0, path)
    from src.model.activation_compensator import ActivationCompensator
    from src.model.arm import Arm
    from src.model.solver import OnlineSolver

    return Arm, OnlineSolver, ActivationCompensator, path


class MujocoPlantSimulator:
    
    def __init__(self, config: PlantConfig):
        self.log: structlog.stdlib.BoundLogger = structlog.get_logger(type(self).__name__)
        self.log.info("Initializing MujocoPlantSimulator...")
        self.config: PlantConfig = config
        master = config.master_config
        if config.NJT != 1:
            raise NotImplementedError("the MuJoCo plant and its datapacks are written for 1 joint (NJT = 1)")
        if master.modules.planner.trajgen_type != TrajGeneratorType.MOCKED:
            raise ValueError(
                "the GLE planner reads the start image of the PyBullet scene: with the MuJoCo plant set "
                "modules.planner.trajgen_type = 'mocked'"
            )
        if master.plotting.CAPTURE_VIDEO:
            self.log.warning("CAPTURE_VIDEO is for the PyBullet plant: no frames are captured")

        Arm, OnlineSolver, ActivationCompensator, bio_path = _bio_arm_code()
        self.arm = Arm.elbow(os.path.join(bio_path, ELBOW_MODEL))
        self.model = self.arm.simulation_model(timestep_ms=config.RESOLUTION_MS)
        gravity = master.experiment.z_gravity_magnitude if master.experiment.enable_gravity else 0.0
        self.model.opt.gravity[:] = [0.0, 0.0, -gravity]
        self.data = mujoco.MjData(self.model)
        self._rest = mujoco.MjData(self.model)          # for the torque that holds a posture
        self.solver = OnlineSolver(self.arm, P_VALUE, rho_max=RHO_MAX)
        self.idx = self.arm.muscle_indices
        self.ee_site = self.model.site(EE_SITE).id

        self.init_hand_pos_ee = self._ee_position(np.rad2deg(config.initial_joint_pos_rad))
        self.trgt_hand_pos_ee = self._ee_position(np.rad2deg(config.target_joint_pos_rad))

        # start: initial posture, at rest, muscles already holding it
        theta_0 = np.array([np.rad2deg(config.initial_joint_pos_rad)])
        self.data.qpos[:], _ = self.arm.full_qpos(theta_0)
        self.data.act[self.idx] = self._activations(theta_0, np.zeros(1), self._holding_torque(theta_0))
        mujoco.mj_forward(self.model, self.data)
        self.compensator = ActivationCompensator(self.model, self.idx, self.data.act[self.idx], T_C_MS)
        self.locked_deg = None      # angle [deg] where the elbow is locked, None while it moves

        self.num_total_steps = len(config.time_vector_total_s)
        self.joint_data = [JointData.empty(self.num_total_steps)
                           for _ in range(master.NJT + master.JOINTS_NO_CONTROL)]
        self.ee_data: EEData = EEData.empty(self.num_total_steps)
        n_muscles = self.arm.n_muscles
        self.muscle_data = dict(act_target=np.zeros((self.num_total_steps, n_muscles)),
                                u=np.zeros((self.num_total_steps, n_muscles)),
                                act=np.zeros((self.num_total_steps, n_muscles)),
                                tau_req=np.zeros(self.num_total_steps),
                                tau_muscle=np.zeros(self.num_total_steps),
                                rho=np.zeros(self.num_total_steps),
                                saturated=np.zeros(self.num_total_steps, dtype=bool))
        self.log.info("MujocoPlantSimulator initialization complete.", arm=repr(self.arm), gravity=gravity,
                      init_deg=float(theta_0[0]))

    # ----- one step -----
    def run_simulation_step(
        self,
        rate_pos_hz: float,
        rate_neg_hz: float,
        current_sim_time_s: float,
        step: int,
    ) -> Tuple[float, float, List[float], List[float], TrialSection]:
        """Execute one simulation step: as PlantSimulator.run_simulation_step.

        Returns:
            (joint_pos_rad, joint_vel_rad_s, ee_pos_m, ee_vel_m_list, curr_section), the state before the step.
        """
        theta, theta_dot = self.arm.controlled_state(self.data.qpos, self.data.qvel)     # [deg], [deg/s]
        joint_pos_rad, joint_vel_rad_s = float(np.deg2rad(theta[0])), float(np.deg2rad(theta_dot[0]))
        ee_pos_m, ee_vel_m_list = self._ee_state()
        curr_section = get_current_section(current_sim_time_s * 1000, self.config.master_config)

        if step >= self.num_total_steps:
            self.log.warning("Step index exceeds data_array size, breaking loop.", step=step,
                             max_steps=self.num_total_steps, sim_time=current_sim_time_s)
            return joint_pos_rad, joint_vel_rad_s, ee_pos_m, ee_vel_m_list, curr_section

        elbow_torque = (rate_pos_hz - rate_neg_hz) / self.config.SCALE_TORQUE
        if not (step % 500):
            self.log.debug("Simulation progress", step=step, sim_time_s=current_sim_time_s)

        if curr_section == TrialSection.TIME_MOVE:
            self.locked_deg = None
            tau_req = np.array([elbow_torque])
            act_target = self._activations(theta, theta_dot, tau_req)
        else:
            if self.locked_deg is None:     # lock where the elbow is now
                self.locked_deg = theta.copy()
            tau_req = self._holding_torque(self.locked_deg)
            act_target = self._activations(self.locked_deg, np.zeros(1), tau_req)
        u = self.compensator.get_u(act_target)

        self.data.ctrl[:] = 0.0
        self.data.ctrl[self.idx] = u
        mujoco.mj_step(self.model, self.data)
        if self.locked_deg is not None:     # locked: back to the locked angle, at rest; the muscles keep their state
            self.data.qpos[:], _ = self.arm.full_qpos(self.locked_deg)
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)

        self.joint_data[ELBOW].record_step(step, joint_pos_rad, joint_vel_rad_s, elbow_torque)
        self.ee_data.record_step(step, ee_pos_m, ee_vel_m_list)
        info = self.solver.last
        m = self.muscle_data
        m["act_target"][step], m["u"][step], m["act"][step] = act_target, u, self.data.act[self.idx]
        m["tau_req"][step] = tau_req[0]
        m["tau_muscle"][step] = (self.arm.full_qpos(theta)[1].T @ self.data.qfrc_actuator)[0]
        m["rho"][step], m["saturated"][step] = info.get("rho", np.nan), bool(info.get("saturated", False))

        return joint_pos_rad, joint_vel_rad_s, ee_pos_m, ee_vel_m_list, curr_section

    # ----- end of the run -----
    def finalize_and_process_data(self, reached_joint_rad) -> PlantPlotData:
        """Saves the data for the plots (as PlantSimulator) and, next to them, the muscles (muscle_data.npz)."""
        self.log.info("Finalizing and saving simulation data...")
        error = reached_joint_rad - self.config.target_joint_pos_rad
        plot_data = PlantPlotData(
            joint_data=self.joint_data,
            ee_data=self.ee_data,
            error=[error],
            init_hand_pos_ee=list(self.init_hand_pos_ee),
            trgt_hand_pos_ee=list(self.trgt_hand_pos_ee),
        )
        final_filename = self.config.run_paths.robot_result
        tmp_filename = final_filename.with_suffix(".tmp")
        plot_data.save(tmp_filename)
        tmp_filename.rename(final_filename)     # save + rename to have atomic write

        muscle_file = final_filename.with_name("muscle_data.npz")
        np.savez(muscle_file, muscles=np.array(self.arm.muscle_names), t_s=self.config.time_vector_total_s,
                 W=W, p=P_VALUE, rho_max=RHO_MAX, t_c_ms=np.nan if T_C_MS is None else T_C_MS,
                 **self.muscle_data)
        self.log.info("Muscle data saved", path=str(muscle_file),
                      saturated_steps=int(self.muscle_data["saturated"].sum()),
                      rho_max=float(np.nanmax(self.muscle_data["rho"])))
        return plot_data

    # ----- helpers -----
    def _activations(self, theta_deg, theta_dot_deg, tau_req) -> np.ndarray:
        return np.asarray(self.solver.get_activations(W, theta_deg, theta_dot_deg, tau_req), dtype=float)

    def _holding_torque(self, theta_deg) -> np.ndarray:
        """Torque [Nm] (n,) that holds the posture at rest: gravity (if on) on the DoFs."""
        self._rest.qpos[:], B = self.arm.full_qpos(theta_deg)
        self._rest.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self._rest)
        return B.T @ self._rest.qfrc_bias

    def _ee_position(self, theta_deg: float) -> np.ndarray:
        self._rest.qpos[:], _ = self.arm.full_qpos(np.atleast_1d(theta_deg))
        mujoco.mj_kinematics(self.model, self._rest)
        return self._rest.site_xpos[self.ee_site].copy()

    def _ee_state(self) -> Tuple[List[float], List[float]]:
        """Position (x, y, z) [m] and linear velocity (vx, vy, vz) [m/s] of the wrist, in the world frame."""
        velocity = np.zeros(6)      # [angular, linear]
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self.ee_site, velocity, 0)
        return list(self.data.site_xpos[self.ee_site]), list(velocity[3:])
