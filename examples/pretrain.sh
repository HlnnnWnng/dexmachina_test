python dexmachina/retargeting/pretrain_retarget_nn.py \
  --arctic_root dexmachina/assets/arctic/processed \
  --retarget_root dexmachina/assets/retargeter_results/ \
  --hand dexrobot_hand \
  --subject s01 \
  --obj mixer \
  --kvec 5 \
  --wrist6 \
  --epochs  10000 \
  --ckpt dexmachina/assets/retarget_nn/dexrobot_hand/mixer_k5_wrist6.pt
  