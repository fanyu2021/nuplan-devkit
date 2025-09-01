from typing import Deque, List, Tuple

import numpy as np
import numpy.typing as npt
from scipy.interpolate import interp1d

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.metrics.utils.state_extractors import approximate_derivatives


def _se2_vel_acc_to_ego_state(
    state: StateSE2,
    velocity: npt.NDArray[np.float32],
    acceleration: npt.NDArray[np.float32],
    timestamp: float,
    vehicle: VehicleParameters,
) -> EgoState:
    """
    Convert StateSE2, velocity and acceleration to EgoState given a timestamp.

    :param state: input SE2 state
    :param velocity: [m/s] longitudinal velocity, lateral velocity
    :param acceleration: [m/s^2] longitudinal acceleration, lateral acceleration
    :param timestamp: [s] timestamp of state
    :return: output agent state
    """
    return EgoState.build_from_rear_axle(
        rear_axle_pose=state,
        rear_axle_velocity_2d=StateVector2D(*velocity),
        rear_axle_acceleration_2d=StateVector2D(*acceleration),
        tire_steering_angle=0.0,
        time_point=TimePoint(int(timestamp * 1e6)),
        vehicle_parameters=vehicle,
        is_in_auto_mode=True,
    )


def _get_fixed_timesteps(state: EgoState, future_horizon: float, step_interval: float) -> List[float]:
    """
    Get a fixed array of timesteps starting from a state's time.

    :param state: input state
    :param future_horizon: [s] future time horizon
    :param step_interval: [s] interval between steps in the array
    :return: constructed timestep list
    """
    timesteps = np.arange(0.0, future_horizon, step_interval) + step_interval
    timesteps += state.time_point.time_s

    return list(timesteps.tolist())


def _project_from_global_to_ego_centric_ds(
    ego_poses: npt.NDArray[np.float32], values: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """
    Project value from the global xy frame to the ego centric ds frame.

    :param ego_poses: [x, y, heading] with size [planned steps, 3].
    :param values: values in global frame with size [planned steps, 2]
    :return: values projected onto the new frame with size [planned steps, 2]
    """
    headings = ego_poses[:, -1:]

    values_lon = values[:, :1] * np.cos(headings) + values[:, 1:2] * np.sin(headings)
    values_lat = values[:, :1] * np.sin(headings) - values[:, 1:2] * np.cos(headings)
    values = np.concatenate((values_lon, values_lat), axis=1)
    return values


def _get_velocity_and_acceleration(
    ego_poses: List[StateSE2], ego_history: Deque[EgoState], timesteps: List[float]
) -> Tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """ 车辆运动状态估计器：通过数值微分计算速度/加速度
    
    处理流程：
    1. 数据准备：整合历史轨迹与规划轨迹
    2. 插值处理：统一时间步长便于求导运算
    3. 微分计算：近似求解速度加速度
    4. 坐标转换：全局坐标系→自车坐标系
    5. 逆向插值：对齐原始时间步
    
    参数说明：
    ego_poses - 规划路径上的SE2姿态序列（未来时刻）
    ego_history - 包含当前时刻的历史状态队列（Deque结构）
    timesteps - 规划路径对应的时间戳序列
    """
    # 获取历史轨迹长度和当前状态
    ego_history_len = len(ego_history)
    current_ego_state = ego_history[-1]

    # === 1. 整合历史与当前轨迹数据 ===
    # 提取历史轨迹时间戳和姿态序列
    timesteps_past_current = [state.time_point.time_s for state in ego_history]
    ego_poses_past_current = np.stack(
        [np.array(state.rear_axle.serialize()) for state in ego_history]
    )

    # === 2. 构建规划轨迹时间序列 ===
    # 计算时间间隔（基于最近两个历史状态）
    dt = current_ego_state.time_point.time_s - ego_history[-2].time_point.time_s
    # 构造完整时间序列（当前时刻+规划时间戳）
    timesteps_current_planned = np.array([current_ego_state.time_point.time_s] + timesteps)
    
    # === 3. 线性插值处理 ===
    # 创建插值器（时间→姿态）
    ego_poses_interpolate = interp1d(
        timesteps_current_planned, ego_poses_current_planned, axis=0, fill_value='extrapolate'
    )
    # 生成等间隔时间序列（用于稳定求导）
    timesteps_current_planned_interp = np.arange(
        start=current_ego_state.time_point.time_s, stop=timesteps[-1] + 1e-6, step=dt
    )
    # 获取插值后的轨迹点
    ego_poses_current_planned_interp = ego_poses_interpolate(timesteps_current_planned_interp)

    # === 4. 合并完整轨迹 ===
    # 拼接历史轨迹与插值后的规划轨迹
    timesteps_past_current_planned = [...]
    ego_poses_past_current_planned = np.concatenate(
        [ego_poses_past_current, ego_poses_current_planned_interp[1:]], axis=0
    )

    # === 5. 数值微分计算 ===
    # 一阶导数近似（速度计算）
    ego_velocity_past_current_planned = approximate_derivatives(
        ego_poses_past_current_planned[:, :2], timesteps_past_current_planned, axis=0
    )
    # 二阶导数近似（加速度计算）
    ego_acceleration_past_current_planned = approximate_derivatives(
        ego_poses_past_current_planned[:, :2], timesteps_past_current_planned, axis=0, deriv_order=2
    )

    # === 6. 提取规划段数据 ===
    # 截取规划部分的速度/加速度（排除历史数据）
    ego_velocity_planned_xy = ego_velocity_past_current_planned[ego_history_len:]
    ego_acceleration_planned_xy = ego_acceleration_past_current_planned[ego_history_len:]

    # === 7. 坐标系转换 ===
    # 将全局坐标系速度/加速度转换到自车坐标系
    ego_velocity_planned_ds = _project_from_global_to_ego_centric_ds(...)
    ego_acceleration_planned_ds = _project_from_global_to_ego_centric_ds(...)

    # === 8. 逆向插值对齐 ===
    # 将均匀时间步结果映射回原始时间序列
    ego_velocity_interp_back = interp1d(...)
    ego_acceleration_interp_back = interp1d(...)
    
    # 最终获得与输入时间戳对齐的运动状态
    ego_velocity_planned_ds = ego_velocity_interp_back(timesteps)
    ego_acceleration_planned_ds = ego_acceleration_interp_back(timesteps)

    return ego_velocity_planned_ds, ego_acceleration_planned_ds


def _get_absolute_agent_states_from_numpy_poses(
    poses: npt.NDArray[np.float32], ego_history: Deque[EgoState], timesteps: List[float]
) -> List[EgoState]:
    """
    Converts an array of relative numpy poses to a list of absolute EgoState objects.

    :param poses: input relative poses
    :param ego_history: the history of the ego state, including the current
    :param timesteps: timestamps corresponding to each state
    :return: list of agent states
    """
    ego_state = ego_history[-1]
    relative_states = [StateSE2.deserialize(pose) for pose in poses]
    absolute_states = relative_to_absolute_poses(ego_state.rear_axle, relative_states)
    velocities, accelerations = _get_velocity_and_acceleration(absolute_states, ego_history, timesteps)
    agent_states = [
        _se2_vel_acc_to_ego_state(state, velocity, acceleration, timestep, ego_state.car_footprint.vehicle_parameters)
        for state, velocity, acceleration, timestep in zip(absolute_states, velocities, accelerations, timesteps)
    ]

    return agent_states


def transform_predictions_to_states(
    predicted_poses: npt.NDArray[np.float32],
    ego_history: Deque[EgoState],
    future_horizon: float,
    step_interval: float,
    include_ego_state: bool = True,
) -> List[EgoState]:
    """
    Transform an array of pose predictions to a list of EgoState.

    :param predicted_poses: input relative poses
    :param ego_history: the history of the ego state, including the current
    :param future_horizon: [s] future time horizon
    :param step_interval: [s] interval between steps in the array
    :param include_ego_state: whether to include the current ego state as the initial state
    :return: transformed absolute states
    """
    ego_state = ego_history[-1]
    timesteps = _get_fixed_timesteps(ego_state, future_horizon, step_interval)
    states = _get_absolute_agent_states_from_numpy_poses(predicted_poses, ego_history, timesteps)

    if include_ego_state:
        states.insert(0, ego_state)

    return states
