# DexMachina: Human-Policy
This version first pretrain a neural retargeting policy that replaces dexpilot retargeting in original version.
The pretrained weights are then loaded (and optionally fine-tuned online) during PPO training.

See [documentation](https://dexrobot.feishu.cn/docx/SQN1dz8qqojVPbxuLsqcR8ldnFc), section Plan 2

## Running Instruction
### Pretrain the Retargeting NN

First run the following script to pretrain a NN retargeting policy model.

```bash 
bash examples/pretrain.sh
```
This script trains the MLP on ARCTIC human hand data and matching retargeter outputs, then saves a PyTorch checkpoint (by default) at `dexmachina/assets/retarget_nn/dexrobot_hand/box_k5_wrist6.pt`. To store the model elsewhere, pass a different --ckpt path inside the pretrain script.

### Evaluate your Retargeting NN

You can evaluate the retargeting network with:

```bash
bash examples/eval_nn.sh
```

This will generate a reference video to help with quick sanity checks of the retarget behavior.


### Use the Retargeter During RL
Current script has online supervised retargeting flags activated by default:

```bash
--retarget_learn --retarget_lr 1e-4 
--retarget_update_interval 32
--retarget_ckpt dexmachina/assets/retarget_nn/dexrobot_hand/box_k5_wrist6.pt
```
If you want to freeze the retargeter during PPO (i.e., use the pretrained model without updating it), simply omit `--retarget_learn`. Keep `--retarget_ckpt` so it loads the pretrained weights.

You could also make adjustments according to instructions in [this README](http://192.168.10.116/HlnnnnnWnnng/dexmachina_test/-/blob/test/README.md?ref_type=heads)

## Two-stage policy

This adds a two-stage policy that sits on top of PPO with a small custom network. It separates observations between the two heads:

* **Human (Δh) head:** sees **robot state + object state** (to mimic a human operator with vision).
* **Robot head:** sees **robot state + retargeted q\*** only (no direct object state).

Implementation: see [`two_stage_policy.py`](http://192.168.10.116/HlnnnnnWnnng/dexmachina_test/-/blob/human-policy/dexmachina/rl/two_stage_policy.py).

### Train PPO with two stage policy

```bash
bash examples/test.sh
```

### Evaluate PPO

Use the checkpoint produced by training, and pass a retarget NN checkpoint (pretrained):

```bash
bash examples/eval_ppo.sh
```

> `--retarget_ckpt` is **required** (the retarget network is used to compute q\* for the robot head).

 