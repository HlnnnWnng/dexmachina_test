CK=logs/rl_games/dexrobot_hand/dexrobot-human_box30-230-s01-u01_B5500_hybrid_thres0.5_ho32_imi0.6_con6.0_bc0.6/nn/last_dexrobot_hand_ep_10000_rew_121.32531.pth
python dexmachina/rl/eval_rl_games.py \
    -B 50 \
    --checkpoint $CK \
    --record_video \
    --retarget_ckpt dexmachina/assets/retarget_nn/dexrobot_hand/box_k5_wrist6.pt \
