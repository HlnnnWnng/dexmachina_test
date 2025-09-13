python dexmachina/rl/eval_retarget_nn.py --clip box-30-230-s01-u01 \
    --hand dexrobot_hand \
    --retarget_name para   \
    --retarget_ckpt dexmachina/assets/retarget_nn/dexrobot_hand/box_k5_wrist6.pt  \
    --use_wrist6   \
    --record_video \
    --video_out out.mp4 \