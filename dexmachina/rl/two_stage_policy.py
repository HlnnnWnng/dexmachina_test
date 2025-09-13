# two_stage_policy.py
import torch
import torch.nn as nn

class TwoStagePolicyAC(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        robot_slice: slice,
        demo_tip_slices: dict,      # {'left': (s,e), 'right': (s,e)}
        wrist6_slices: dict,        # {} 或 {'left': (s,e), 'right': (s,e)}
        kvec: int,
        use_wrist6: bool,
        delta_h_scale: float,
        retarget_mlp: nn.Module,    # 与 env 内 retarget_model 权重一致
        robot_action_slice: slice,  # [start, stop)
        delta_tip_idxs: dict,       # {'left':[...], 'right':[...]}
        delta_wrist_idxs: dict,     # {} 或 {'left':[...], 'right':[...]}
        hidden_dim: int = 512,
        fixed_sigma: bool = False,  # 若你 yaml 里 continuous.fixed_sigma=True，这里会被 Model 处理
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.robot_slice = robot_slice
        self.demo_tip_slices = demo_tip_slices
        self.wrist6_slices = wrist6_slices
        self.kvec = int(kvec)
        self.use_wrist6 = bool(use_wrist6)
        self.delta_h_scale = float(delta_h_scale)
        self.retarget_mlp = retarget_mlp
        for p in self.retarget_mlp.parameters():
            p.requires_grad = False

        # Δh dim
        delta_out = 0
        for side in ('left','right'):
            if side in self.demo_tip_slices:
                delta_out += 3*self.kvec
        if self.use_wrist6:
            for side in ('left','right'):
                if side in self.wrist6_slices:
                    delta_out += 6

        # 阶段1：Δh trunk + heads (mu/sigma)
        self.delta_trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        self.delta_mu_head    = nn.Linear(hidden_dim, delta_out)
        self.delta_sigma_head = nn.Linear(hidden_dim, delta_out)

        # === infer q_dim ===
        with torch.no_grad():
            dev = next(self.retarget_mlp.parameters()).device
            self._retarget_device = dev
            # 实际存在的侧（按 left -> right）
            self._sides = [s for s in ('left', 'right') if s in self.demo_tip_slices]

            # 逐侧探测 retarget 输出维度：单手输入 = 3*K + (该侧wrist6 ? 6 : 0)
            self.q_dim = 0
            for side in self._sides:
                in_dim = 3 * self.kvec + (6 if (self.use_wrist6 and side in self.wrist6_slices) else 0)
                dummy = torch.zeros(1, in_dim, device=dev)
                out = self.retarget_mlp(dummy)
                self.q_dim += int(out.shape[-1])


        # 阶段2：Robot trunk + heads (mu/sigma)
        robot_in = (robot_slice.stop - robot_slice.start) + self.q_dim
        self.robot_trunk = nn.Sequential(
            nn.Linear(robot_in, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
        )
        robot_act_dim = robot_action_slice.stop - robot_action_slice.start
        self.robot_mu_head    = nn.Linear(hidden_dim, robot_act_dim)
        self.robot_sigma_head = nn.Linear(hidden_dim, robot_act_dim)

        # critic (full obs)
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        # 索引缓存
        self.robot_action_slice = robot_action_slice
        self.delta_tip_idxs = delta_tip_idxs
        self.delta_wrist_idxs = delta_wrist_idxs

    # --- rl-games interface ---
    def is_rnn(self):
        return False

    def reset_rnn(self):
        pass

    def get_default_state(self):
        return None

    def is_separate_critic(self):
        return False

    def get_aux_loss(self):
        return {}


    def forward(self, input_dict):
        if isinstance(input_dict, dict):
            obs = input_dict.get('obs', input_dict.get('observation', None))
            if obs is None:
                # 兜底：取第一个张量型 value
                for v in input_dict.values():
                    if torch.is_tensor(v):
                        obs = v
                        break
            assert torch.is_tensor(obs), "TwoStagePolicyAC: cannot find obs tensor in input_dict"
        else:
            obs = input_dict  # 已是张量
        B = obs.shape[0]

        # 阶段1：Δh
        z = self.delta_trunk(obs)
        delta_mu_all    = self.delta_mu_head(z)
        delta_sigma_all = self.delta_sigma_head(z)

        # 拆分（顺序：left_tip, right_tip, [left_w6, right_w6]，只按存在的侧手推进 cursor）
        cur = 0
        mu_tip = {}
        sg_tip = {}
        for side in ('left','right'):
            if side in self.demo_tip_slices:
                n = 3*self.kvec
                mu_tip[side] = delta_mu_all[:, cur:cur+n]
                sg_tip[side] = delta_sigma_all[:, cur:cur+n]
                cur += n
        mu_w6 = {}
        sg_w6 = {}
        if self.use_wrist6:
            for side in ('left','right'):
                if side in self.wrist6_slices:
                    n = 6
                    mu_w6[side] = delta_mu_all[:, cur:cur+n]
                    sg_w6[side] = delta_sigma_all[:, cur:cur+n]
                    cur += n

        # 基于 mu 计算 h_in -> q*
        h_in_parts = []
        for side in ('left','right'):
            if side in self.demo_tip_slices:
                s,e = self.demo_tip_slices[side]
                hd = obs[:, s:e]
                h_in_parts.append(hd + self.delta_h_scale * mu_tip[side])
        if self.use_wrist6:
            for side in ('left','right'):
                if side in self.wrist6_slices:
                    s,e = self.wrist6_slices[side]
                    hw = obs[:, s:e]
                    h_in_parts.append(hw + self.delta_h_scale * mu_w6[side])
        h_in = torch.cat(h_in_parts, dim=-1) if h_in_parts else obs.new_zeros(B, 0)

        # === REPLACE begin: build h_in & retarget ===
        # 保证 retarget_mlp 与 obs 在同设备
        obs_dev = obs.device
        if self._retarget_device != obs_dev:
            self.retarget_mlp = self.retarget_mlp.to(obs_dev)
            self._retarget_device = obs_dev

        q_list = []
        with torch.no_grad():
            for side in self._sides:
                # tip: 当前步 demo + Δh_mu
                s, e = self.demo_tip_slices[side]
                tip_h = obs[:, s:e] + self.delta_h_scale * mu_tip[side]
                parts = [tip_h]
                # wrist6（若该侧启用）
                if self.use_wrist6 and (side in self.wrist6_slices):
                    sw, se = self.wrist6_slices[side]
                    wrist_h = obs[:, sw:se] + self.delta_h_scale * mu_w6[side]
                    parts.append(wrist_h)
                h_side = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
                q_list.append(self.retarget_mlp(h_side.to(obs_dev)))

        # 按 left->right 拼各侧 q*
        q_star = torch.cat(q_list, dim=-1) if len(q_list) > 1 else q_list[0]
        # === REPLACE end ===

        # 阶段2：Robot (robot_obs + q*)
        rs, re = self.robot_slice.start, self.robot_slice.stop
        robot_obs = obs[:, rs:re]
        zr = self.robot_trunk(torch.cat([robot_obs, q_star], dim=-1))
        mu_robot    = self.robot_mu_head(zr)
        sigma_robot = self.robot_sigma_head(zr)

        # 回填 mu/sigma 成整条 action（按 env 的真实索引）
        mu    = obs.new_zeros(B, self.action_dim)
        sigma = obs.new_zeros(B, self.action_dim)

        mu[:, self.robot_action_slice]    = mu_robot
        sigma[:, self.robot_action_slice] = sigma_robot

        for side in ('left','right'):
            if side in self.delta_tip_idxs and side in mu_tip:
                mu[:, self.delta_tip_idxs[side]]    = mu_tip[side]
                sigma[:, self.delta_tip_idxs[side]] = sg_tip[side]
        if self.delta_wrist_idxs:
            for side in ('left','right'):
                if side in self.delta_wrist_idxs and side in mu_w6:
                    mu[:, self.delta_wrist_idxs[side]]    = mu_w6[side]
                    sigma[:, self.delta_wrist_idxs[side]] = sg_w6[side]

        # critic
        value = self.critic(obs)

        # 与 rl-games A2CContinuous 接口一致（states 用不到，返回 None）
        return mu, sigma, value, None

from rl_games.algos_torch import model_builder as _mb

class TwoStageACBuilder:
    def __init__(self):
        self.params = None  # = agent_cfg['params']['network']

    def load(self, params):
        self.params = params

    def build(self, name, **kwargs):
        # rl-games 会传入这些键：
        #   actions_num: 连续动作维度
        #   input_shape: [obs_dim] 或 {'observation': [obs_dim]}
        input_shape = kwargs.get('input_shape')
        if isinstance(input_shape, dict):
            input_shape = input_shape['observation']
        obs_dim = int(input_shape[0])
        action_dim = int(kwargs.get('actions_num'))

        c = self.params['custom']  # 我们在 train_rl_games.py 注入的真实切片/对象

        return TwoStagePolicyAC(
            obs_dim=obs_dim,
            action_dim=action_dim,
            robot_slice=slice(*c['robot_slice']),
            demo_tip_slices={k: tuple(v) for k, v in c['demo_tip_slices'].items()},
            wrist6_slices={k: tuple(v) for k, v in c['wrist6_slices'].items()},
            kvec=int(c['kvec']),
            use_wrist6=bool(c['use_wrist6']),
            delta_h_scale=float(c['delta_h_scale']),
            retarget_mlp=c['retarget_mlp'],
            robot_action_slice=slice(*c['robot_action_slice']),
            delta_tip_idxs=c['delta_tip_idxs'],
            delta_wrist_idxs=c['delta_wrist_idxs'],
            hidden_dim=int(c.get('hidden_dim', 512)),
        )
