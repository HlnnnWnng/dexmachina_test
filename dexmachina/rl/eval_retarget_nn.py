# -*- coding: utf-8 -*-
import torch
import numpy as np
from moviepy.video.io.ImageSequenceClip import ImageSequenceClip

from dexmachina.envs.constructors import get_all_env_cfg, get_common_argparser
from dexmachina.envs.base_env import BaseEnv
from dexmachina.retargeting.retarget_nn import RetargetMLP
import genesis as gs


def main():
    # -------- Args --------
    parser = get_common_argparser()
    parser.add_argument('--retarget_ckpt', type=str, required=True)
    parser.add_argument('--use_wrist6', action='store_true')
    parser.add_argument('--show_reference', action='store_true')
    parser.add_argument('--video_out', type=str, default='out.mp4')
    parser.add_argument('--fps', type=int, default=30)
    args = parser.parse_args()

    device = torch.device('cuda:0')

    # -------- Env cfg --------
    env_kwargs = get_all_env_cfg(args, device, load_retarget_data=True)


    # -------- Genesis + Env --------
    gs.init(backend=gs.gpu, logging_level="warning")
    env = BaseEnv(**env_kwargs)

    human_demo = env.human_demo
    human_wrist = env.human_wrist6 if args.use_wrist6 else {'left': None, 'right': None}

    for side in ['left', 'right']:
        assert side in human_demo, f"human_demo missing side '{side}'"
        if args.use_wrist6:
            assert side in human_wrist and human_wrist[side] is not None, f"human_wrist6 missing side '{side}'"

    T = min(human_demo['left'].shape[0], human_demo['right'].shape[0])
    in_dim = human_demo['right'].shape[1] + (6 if args.use_wrist6 else 0)
    ndof = env.robots['right'].ndof

    # -------- Model --------
    model = RetargetMLP(in_dim, ndof).to(device).eval()
    state = torch.load(args.retarget_ckpt, map_location=device)
    model.load_state_dict(state)

    # -------- Recording --------
    env.reset()
    env.start_recording()
    env.max_video_frames = int(T)

    left = env.robots['left']
    right = env.robots['right']
    obj = env.objects[env.object_names[0]] if len(env.objects) > 0 else None

    def cat_h(h, w6):
        return torch.cat([h, w6], dim=-1) if (w6 is not None) else h


    # -------- Main loop  --------
    with torch.inference_mode():
        for t in range(T):
            # inputs
            h_l = human_demo['left'][t:t+1].to(device)
            h_r = human_demo['right'][t:t+1].to(device)
            if args.use_wrist6:
                h_l = cat_h(h_l, human_wrist['left'][t:t+1].to(device))
                h_r = cat_h(h_r, human_wrist['right'][t:t+1].to(device))

            # forward
            q_l = model(h_l)
            q_r = model(h_r)

            env.robots['left'].set_joint_position(q_l, env_idxs=[0])
            env.robots['right'].set_joint_position(q_r, env_idxs=[0])


            # optional: 回放参考物体
            if args.show_reference and obj is not None:
                pos = torch.as_tensor(env.demo_data['obj_pos'][t:t+1], device=device)
                quat = torch.as_tensor(env.demo_data['obj_quat'][t:t+1], device=device)
                arti_arr = env.demo_data.get('obj_arti', None)
                arti = (torch.as_tensor(arti_arr[t:t+1], device=device) if arti_arr is not None else None)
                obj.set_object_state(pos, quat, arti, env_idxs=torch.tensor([0], device=device))

            env.scene.step()
            env._render_headless()

            if (t % 50) == 0 or t == T - 1:
                print(f">>> [eval] stepped frame {t+1}/{T}")

    # -------- Export video --------
    frames = env.get_recorded_frames()
    print(">>> [eval] recorded frames:", len(frames))

    if len(frames) > 0:
        ImageSequenceClip(frames, fps=args.fps).write_videofile(args.video_out)
        print(f">>> [eval] saved to {args.video_out}")
        return


if __name__ == "__main__":
    main()
