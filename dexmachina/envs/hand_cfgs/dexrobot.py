import os  
from os.path import join
from dexmachina.asset_utils import get_urdf_path

dex_asset_dir = "dexrobot_hand/"
left_rel_urdf = join(dex_asset_dir, "dexhand021_left_6dof.urdf")
right_rel_urdf = join(dex_asset_dir, "dexhand021_right_6dof.urdf")

DEX_LEFT_CFG={
    "urdf_path": get_urdf_path(left_rel_urdf),
    "wrist_link_name": "base_dummy",
    "kpt_link_names": ['left_hand_base', 'l_f_link1_1', 'l_f_link2_1', 'l_f_link3_1', 'l_f_link4_1', 'l_f_link5_1', 'l_f_link1_2', 'l_f_link2_2', 'l_f_link3_2', 'l_f_link4_2', 'l_f_link5_2', 'l_f_link1_3', 'l_f_link2_3', 'l_f_link3_3', 'l_f_link4_3', 'l_f_link5_3', 'l_f_link1_4', 'l_f_link2_4', 'l_f_link3_4', 'l_f_link4_4', 'l_f_link5_4', 'l_f_link1_tip', 'l_f_link1_pad', 'l_f_link2_tip', 'l_f_link2_pad', 'l_f_link3_tip', 'l_f_link3_pad', 'l_f_link4_tip', 'l_f_link4_pad', 'l_f_link5_tip', 'l_f_link5_pad'], # should be overwritten with retargeting
    "actuators": {
        "finger": dict(
            joint_exprs=['[lr]_f.*'],
            kp=50.0,
            kv=12,
            force_range=100.0,
        ),
        "wrist_rot": dict(
            joint_exprs=[r'[LR]_forearm_(roll|pitch|yaw)_link_joint'],
            kp=70,
            kv=4,
            force_range=100.0,
        ),
        "wrist_trans": dict(
            joint_exprs=[r'[LR]_forearm_t[xyz]_link_joint'],
            kp=300.0,
            kv=15.0,
            force_range=100.0,
        ),
    },
    "collision_groups": {8: 0, 14: 1, 15: 2, 16: 3, 17: 4, 18: 5, 19: 1, 20: 2, 21: 3, 22: 4, 23: 5, 24: 1, 25: 2, 26: 3, 27: 4, 28: 5, 29: 1, 30: 1, 31: 2, 32: 2, 33: 3, 34: 3, 35: 4, 36: 4, 37: 5, 38: 5},
    "collision_palm_name": "left_hand_base",
}

DEX_RIGHT_CFG={
    "urdf_path": get_urdf_path(right_rel_urdf),
    "wrist_link_name": "base_dummy",
    "kpt_link_names": ['right_hand_base', 'r_f_link1_1', 'r_f_link2_1', 'r_f_link3_1', 'r_f_link4_1', 'r_f_link5_1', 'r_f_link1_2', 'r_f_link2_2', 'r_f_link3_2', 'r_f_link4_2', 'r_f_link5_2', 'r_f_link1_3', 'r_f_link2_3', 'r_f_link3_3', 'r_f_link4_3', 'r_f_link5_3', 'r_f_link1_4', 'r_f_link2_4', 'r_f_link3_4', 'r_f_link4_4', 'r_f_link5_4', 'r_f_link1_tip', 'r_f_link1_pad', 'r_f_link2_tip', 'r_f_link2_pad', 'r_f_link3_tip', 'r_f_link3_pad', 'r_f_link4_tip', 'r_f_link4_pad', 'r_f_link5_tip', 'r_f_link5_pad'], # should be overwritten with retargeting
    "actuators": DEX_LEFT_CFG["actuators"].copy(),
    "collision_groups": {8: 0, 14: 1, 15: 2, 16: 3, 17: 4, 18: 5, 19: 1, 20: 2, 21: 3, 22: 4, 23: 5, 24: 1, 25: 2, 26: 3, 27: 4, 28: 5, 29: 1, 30: 1, 31: 2, 32: 2, 33: 3, 34: 3, 35: 4, 36: 4, 37: 5, 38: 5},
    "collision_palm_name": "right_hand_base",
} 

DEX_CFGs=dict(
    left=DEX_LEFT_CFG,
    right=DEX_RIGHT_CFG,
)