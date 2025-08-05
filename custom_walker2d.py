import numpy as np
import gymnasium as gym
import os
from gymnasium import spaces
import mujoco

# The observation space is a `Box(-Inf, Inf, (17,), float64)` where the elements are as follows:
# | Num | Observation                                        | Min  | Max | Name (in corresponding XML file) | Joint | Type (Unit)              |
# | --- | -------------------------------------------------- | ---- | --- | -------------------------------- | ----- | ------------------------ |
# | 0   | x-coordinate of the torso                          | -Inf | Inf | rootz                            | slide | position (m)             |
# | 1   | z-coordinate of the torso (height of Walker2d)     | -Inf | Inf | rootz                            | slide | position (m)             | 가만히 서 있을 때 높이가 1.25 정도 된다고 함
# | 2   | angle of the torso                                 | -Inf | Inf | rooty                            | hinge | angle (rad)              |
# | 3   | angle of the thigh joint                           | -Inf | Inf | thigh_joint                      | hinge | angle (rad)              |
# | 4   | angle of the leg joint                             | -Inf | Inf | leg_joint                        | hinge | angle (rad)              |
# | 5   | angle of the foot joint                            | -Inf | Inf | foot_joint                       | hinge | angle (rad)              |
# | 6   | angle of the left thigh joint                      | -Inf | Inf | thigh_left_joint                 | hinge | angle (rad)              |
# | 7   | angle of the left leg joint                        | -Inf | Inf | leg_left_joint                   | hinge | angle (rad)              |
# | 8   | angle of the left foot joint                       | -Inf | Inf | foot_left_joint                  | hinge | angle (rad)              |
# | 9   | velocity of the x-coordinate of the torso          | -Inf | Inf | rootx                            | slide | velocity (m/s)           |
# | 10  | velocity of the z-coordinate (height) of the torso | -Inf | Inf | rootz                            | slide | velocity (m/s)           |
# | 11  | angular velocity of the angle of the torso         | -Inf | Inf | rooty                            | hinge | angular velocity (rad/s) |
# | 12  | angular velocity of the thigh hinge                | -Inf | Inf | thigh_joint                      | hinge | angular velocity (rad/s) |
# | 13  | angular velocity of the leg hinge                  | -Inf | Inf | leg_joint                        | hinge | angular velocity (rad/s) |
# | 14  | angular velocity of the foot hinge                 | -Inf | Inf | foot_joint                       | hinge | angular velocity (rad/s) |
# | 15  | angular velocity of the thigh hinge                | -Inf | Inf | thigh_left_joint                 | hinge | angular velocity (rad/s) |
# | 16  | angular velocity of the leg hinge                  | -Inf | Inf | leg_left_joint                   | hinge | angular velocity (rad/s) |
# | 17  | angular velocity of the foot hinge                 | -Inf | Inf | foot_left_joint                  | hinge | angular velocity (rad/s) |

# The action space is a `Box(-1, 1, (6,), float32)`. An action represents the torques applied at the hinge joints.
# | Num | Action                                 | Control Min | Control Max | Name (in corresponding XML file) | Joint | Type (Unit)  |
# |-----|----------------------------------------|-------------|-------------|----------------------------------|-------|--------------|
# | 0   | Torque applied on the thigh rotor      | -1          | 1           | thigh_joint                      | hinge | torque (N m) |
# | 1   | Torque applied on the leg rotor        | -1          | 1           | leg_joint                        | hinge | torque (N m) |
# | 2   | Torque applied on the foot rotor       | -1          | 1           | foot_joint                       | hinge | torque (N m) |
# | 3   | Torque applied on the left thigh rotor | -1          | 1           | thigh_left_joint                 | hinge | torque (N m) |
# | 4   | Torque applied on the left leg rotor   | -1          | 1           | leg_left_joint                   | hinge | torque (N m) |
# | 5   | Torque applied on the left foot rotor  | -1          | 1           | foot_left_joint                  | hinge | torque (N m) |


class CustomEnvWrapper(gym.Wrapper):
    def __init__(
        self,
        total_curriculum_steps=1_000_000,
        render_mode="human",
        bump_practice=False,
        bump_challenge=False,
    ):
        if bump_challenge:
            env = gym.make(
                "Walker2d-v5",
                xml_file=os.getcwd() + "/asset/custom_walker2d_bumps.xml",
                render_mode=render_mode,
                exclude_current_positions_from_observation=False,
                frame_skip=10,
                healthy_z_range=(0.5, 10.0),
            )
        elif bump_practice:
            env = gym.make(
                "Walker2d-v5",
                xml_file=os.getcwd() + "/asset/custom_walker2d_bumps_practice.xml",
                render_mode=render_mode,
                exclude_current_positions_from_observation=False,
                frame_skip=10,
                healthy_z_range=(0.5, 10.0),
            )
        else:
            env = gym.make(
                "Walker2d-v5",
                render_mode=render_mode,
                exclude_current_positions_from_observation=False,
                frame_skip=10,
            )

        super().__init__(env)

        self.curriculum_steps = 0
        self.total_curriculum_steps = total_curriculum_steps
        self.low_reward_counter = 0
        self.prev_x = 0.0  # 전진 부족 감지를 위해 저장

        self.bump_centers = [
            2,
            4,
            6,
            8,
            12,
            13,
            15,
            16,
            18,
            18.8,
            21,
            22,
            26,
            27,
            28,
            30,
            31,
            32,
            34,
            34.5,
            35,
        ]
        self.bump_centers = list(map(float, self.bump_centers))
        self.bump_half_lengths = [
            0.5,
            0.3,
            0.2,
            0.4,
            0.5,
            0.4,
            0.4,
            0.5,
            0.3,
            0.3,
            0.5,
            0.4,
            0.5,
            0.4,
            0.4,
            0.4,
            0.5,
            0.4,
            0.2,
            0.15,
            0.2,
        ]
        self.bump_heights = [
            0.05,
            0.15,
            0.2,
            0.35,
            0.15,
            0.35,
            0.5,
            0.2,
            0.4,
            0.9,
            0.5,
            1.0,
            0.45,
            0.25,
            0.7,
            0.25,
            0.75,
            1.2,
            0.5,
            0.9,
            1.3,
        ]

        self.contact_history = []

        # 센서 인덱스는 reset에서 초기화
        self.rf_idx = self.rm_idx = self.rb_idx = None
        self.lf_idx = self.lm_idx = self.lb_idx = None

        raw_obs, _ = self.env.reset()
        sample_obs = self.custom_observation(raw_obs)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=sample_obs.shape,
            dtype=np.float32,
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.curriculum_steps = 0
        self.low_reward_counter = 0
        self.prev_x = obs[0]  # 초기 torso x 좌표
        self.contact_history = []

        # 여기서 MuJoCo model 접근
        model = self.env.unwrapped.model
        self.rf_idx = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "right_foot_front_touch"
        )
        self.rm_idx = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "right_foot_mid_touch"
        )
        self.rb_idx = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "right_foot_back_touch"
        )
        self.lf_idx = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "left_foot_front_touch"
        )
        self.lm_idx = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "left_foot_mid_touch"
        )
        self.lb_idx = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, "left_foot_back_touch"
        )

        return self.custom_observation(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.curriculum_steps += 1

        # contact 정보 추출
        sensordata = self.env.unwrapped.data.sensordata
        right_contact = int(
            sensordata[self.rf_idx] > 1e-4
            or sensordata[self.rm_idx] > 1e-4
            or sensordata[self.rb_idx] > 1e-4
        )
        left_contact = int(
            sensordata[self.lf_idx] > 1e-4
            or sensordata[self.lm_idx] > 1e-4
            or sensordata[self.lb_idx] > 1e-4
        )
        info["right_foot_contact"] = right_contact
        info["left_foot_contact"] = left_contact

        obs = self.custom_observation(obs)
        custom_reward = self.custom_reward(obs, reward, action)
        custom_terminated = self.custom_terminated(terminated, obs)
        custom_truncated = self.custom_truncated(truncated, obs, custom_reward)
        return (
            obs,
            custom_reward,
            custom_terminated,
            custom_truncated,
            info,
        )

    def custom_observation(self, obs):
        x = obs[0]

        # bump 지형 관련 피처
        floor_h = 0.0
        current_idx = None
        for i, (c, half) in enumerate(zip(self.bump_centers, self.bump_half_lengths)):
            if (c - half) <= x <= (c + half):
                floor_h = self.bump_heights[i]
                current_idx = i
                break

        if current_idx is not None:
            bump_end = (
                self.bump_centers[current_idx] + self.bump_half_lengths[current_idx]
            )
            rem = bump_end - x
        else:
            rem = float("inf")
            for i, (c, half) in enumerate(
                zip(self.bump_centers, self.bump_half_lengths)
            ):
                start = c - half
                if x < start:
                    rem = start - x
                    break
            if rem == float("inf"):
                rem = 0.0

        next_dist = 0.0
        for c in self.bump_centers:
            if x < c:
                next_dist = c - x
                break

        extra = np.array([floor_h, rem, next_dist], dtype=np.float32)
        return np.concatenate([obs.astype(np.float32), extra])

    def custom_terminated(self, terminated, obs):
        torso_z = obs[1]
        torso_angle = obs[2]
        vel_x = obs[9]

        # 직립 실패 / 기울어짐 / 뒤로 걷기
        if torso_z < 0.9:
            return True
        if abs(torso_angle) > 0.6:  # 더 엄격하게 35°에서 종료
            return True
        if vel_x < -0.05:
            return True

        return terminated

    def custom_truncated(self, truncated, obs, reward):
        # 보상 낮게 유지 → cut
        if reward < 0.01:
            self.low_reward_counter += 1
            if self.low_reward_counter > 50:
                return True
        else:
            self.low_reward_counter = 0

        # 전진 부족 감지 (200스텝마다 torso_x 변화 확인)
        if self.curriculum_steps % 200 == 0:
            delta_x = obs[0] - self.prev_x
            if delta_x < 0.1:  # 거의 안 전진했으면 truncation
                return True
            self.prev_x = obs[0]

        return truncated

    def custom_reward(self, obs, original_reward, action, info=None):
        ang_torso = obs[2]
        vel_x = obs[9]
        vel_z = obs[10]
        ang_vel_torso = obs[11]
        ang_vel_r_thigh = obs[12]
        ang_vel_l_thigh = obs[15]
        thigh_r = obs[3]
        thigh_l = obs[6]

        floor_h = obs[17]
        rem = obs[18]
        next_dist = obs[19]

        upright_reward = np.exp(-(ang_torso**2) / (0.4**2))
        stable_reward = (np.exp(-(ang_vel_torso**2)) + np.exp(-(vel_z**2))) / 2.0

        if abs(ang_torso) < 0.6:
            forward_reward = np.clip(vel_x, 0, 4.0)
        else:
            forward_reward = 0.0

        step_size = abs(thigh_r - thigh_l)
        step_reward = np.clip(step_size, 0.2, 0.6)

        gait_sync = np.tanh(abs(ang_vel_r_thigh - (-ang_vel_l_thigh)))
        gait_reward = gait_sync * 0.3

        forward_progress = obs[0] - self.prev_x
        self.prev_x = obs[0]
        progress_reward = np.clip(forward_progress, 0, 0.05)

        baseline_z = 1.25
        jump_bonus = max(0.0, obs[1] - baseline_z) if (0 < rem < 1.0) else 0.0
        land_bonus = (
            0.5 if (floor_h > 0 and rem < 0 and obs[1] > floor_h + 0.1) else 0.0
        )

        energy_penalty = -1e-3 * np.sum(np.square(action))

        left_contact = int(info.get("left_foot_contact", 0)) if info else 0
        right_contact = int(info.get("right_foot_contact", 0)) if info else 0

        self.contact_history.append((left_contact, right_contact))
        if len(self.contact_history) > 20:
            self.contact_history.pop(0)

        contact_reward = 0.0
        penalty = 0.0
        if len(self.contact_history) >= 10:
            contacts = np.array(self.contact_history[-10:])
            left_steps = np.sum(contacts[:, 0])
            right_steps = np.sum(contacts[:, 1])

            balance = 1.0 - abs(left_steps - right_steps) / 10.0
            contact_reward = balance * 0.5

            if left_steps == 10 or right_steps == 10:
                penalty = -0.5

            for i in range(1, len(contacts)):
                if (contacts[i][0] != contacts[i - 1][0]) or (
                    contacts[i][1] != contacts[i - 1][1]
                ):
                    contact_reward += 0.05

        progress = min(self.curriculum_steps / self.total_curriculum_steps, 1.0)

        w_upright = max(0.3, 1.0 - 0.5 * progress)
        w_stable = max(0.2, 0.5 - 0.3 * progress)
        w_step = 0.4 - 0.2 * progress
        w_gait = max(0.2, 0.4 - 0.1 * progress)
        w_forward = 0.2 + 0.6 * progress
        w_progress = 0.2 + 0.4 * progress
        w_jump = progress
        w_contact = 0.6

        reward = (
            w_upright * upright_reward
            + w_stable * stable_reward
            + w_step * step_reward
            + w_gait * gait_reward
            + w_forward * forward_reward
            + w_progress * progress_reward
            + w_jump * jump_bonus
            + land_bonus
            + w_contact * contact_reward
            + penalty
            + energy_penalty
            + original_reward
        )

        return reward


## Test Rendering
if __name__ == "__main__":
    env = CustomEnvWrapper()
    obs = env.reset()
    for _ in range(1000):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        env.render()
        if terminated:
            obs = env.reset()
