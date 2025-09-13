# -*- coding: utf-8 -*-
import os, glob, argparse, numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from dexmachina.retargeting.retarget_nn import RetargetMLP
from torch.utils.data import random_split


class RetargetPairs(Dataset):
    def __init__(self, arctic_root, retarget_root, hand='inspire_hand', subject='s01', obj='box', kvec=5, wrist6=False):
        self.X, self.Y = [], []

        for npy in glob.glob(os.path.join(arctic_root, subject, f"{obj}_use_*.npy")):
            clip = os.path.basename(npy)  # e.g., box_use_01.npy
           # human vectors
            data = np.load(npy, allow_pickle=True).item()

            for side in ['left', 'right']:
                joints = data['world_coord'][f'joints.{side}']  # (T, Nj, 3)
                tip_ids = [16,17,18,19,20][:kvec]  # Fingertips
                wrist = joints[:, 0]     
                tips = joints[:, tip_ids]      
                vecs = (tips - wrist[:, None, :]).reshape(len(joints), 3*len(tip_ids))  # (T, 3K)

                if wrist6:
                    #pos
                    #wrist_pos = wrist.astype(np.float32)                     # (T, 3)
                    #quat
                    #wrist_quat_xyz = np.zeros((wrist_pos.shape[0], 3), dtype=np.float32)  # (T, 3)
                    #wrist6_feat = np.concatenate([wrist_pos, wrist_quat_xyz], axis=-1)    # (T, 6)
                    #x = np.concatenate([vecs.astype(np.float32), wrist6_feat], axis=-1)   # (T, 3*kvec + 6)

                    wrist6_np = compute_wrist6_from_mano(joints).astype(np.float32)
                    if side == 'left':
                        wrist6_np[:, 3:6] *= -1

                    x = np.concatenate([vecs, wrist6_np], axis=-1)
                else:
                    x = vecs.astype(np.float32)  

                # teacher qpos
                retar_npy = os.path.join(retarget_root, hand, subject, clip.replace('.npy', '_vector.npy'))
                if not os.path.exists(retar_npy):
                    continue
                retar = np.load(retar_npy, allow_pickle=True).item()

                q = np.array(retar[side]['hand_qpos'], dtype=np.float32)  # (T, ndof)
                T = min(len(x), len(q))
                self.X.append(x[:T])
                self.Y.append(q[:T])

        if len(self.X) == 0:
            raise RuntimeError("No training pairs found. Check arctic_root/retarget_root/subject/obj paths.")
       #assert len(self.X) > 0, "No data found"
        self.X = torch.tensor(np.concatenate(self.X, axis=0), dtype=torch.float32)
        self.Y = torch.tensor(np.concatenate(self.Y, axis=0), dtype=torch.float32)

    def __len__(self): return self.X.shape[0]
    def __getitem__(self, i):     return self.X[i], self.Y[i]

def _normalize(v, eps=1e-8):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(n, eps, None)

def _so3_log(R, eps=1e-6):
    # R: (T,3,3)
    tr = np.trace(R, axis1=-2, axis2=-1)
    cos_theta = np.clip((tr - 1.0) * 0.5, -1.0 + eps, 1.0 - eps)
    theta = np.arccos(cos_theta)                         # (T,)
    # vee(R - R^T)/2
    vee = np.stack([R[:,2,1]-R[:,1,2], R[:,0,2]-R[:,2,0], R[:,1,0]-R[:,0,1]], axis=-1) * 0.5
    small = theta < 1e-3
    w = np.empty_like(vee)
    w[small]  = vee[small]                               # small-angle: log(R) ≈ vee(R-R^T)
    s = np.sin(theta)[...,None]
    w[~small] = vee[~small] / s[~small]
    return w * theta[...,None]                           # (T,3)

def compute_wrist6_from_mano(joints):  # joints: (T,Nj,3)
    w = joints[:, 0]
    i = joints[:, 5]; m = joints[:, 9]; l = joints[:, 17]
    x = _normalize(np.cross(i - w, l - w))               # palm normal
    z = _normalize(m - w)                                # forward to middle finger
    y = _normalize(np.cross(z, x))
    x = _normalize(np.cross(y, z))                       # re-orthonormalize

    R = np.stack([x, y, z], axis=-1)                    # (T,3,3)
    r = _so3_log(R)                                     # (T,3)
    wrist6 = np.concatenate([w.astype(np.float32), r.astype(np.float32)], axis=-1)
    return wrist6

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arctic_root', type=str, default='assets/arctic/processed')
    ap.add_argument('--retarget_root', type=str, default='assets/retargeter_results')
    ap.add_argument('--hand', type=str, default='inspire_hand')
    ap.add_argument('--subject', type=str, default='s01')
    ap.add_argument('--obj', type=str, default='box')
    ap.add_argument('--kvec', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--bs', type=int, default=2048)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--ckpt', type=str, default='retarget_mlp.pt')
    ap.add_argument('--wrist6', action='store_true', help='Use wrist pos3+quat_xyz3, input dim = 3*K + 6')  # ← 新增
    ap.add_argument('--val_ratio', type=float, default=0.2, help='validation split ratio (0~1)')
    ap.add_argument('--plateau_patience', type=int, default=10, help='ReduceLROnPlateau patience (epochs)')

    args = ap.parse_args()

    ds = RetargetPairs(args.arctic_root, args.retarget_root, hand=args.hand,
            subject=args.subject, obj=args.obj, kvec=args.kvec, wrist6=args.wrist6)

    in_dim = ds.X.shape[1]; out_dim = ds.Y.shape[1]
    print(f"[pretrain] dataset in_dim={in_dim}, out_dim={out_dim}")

    N = len(ds)
    n_val = max(1, int(N * args.val_ratio))
    n_train = max(1, N - n_val)
    g = torch.Generator().manual_seed(42)
    ds_train, ds_val = random_split(ds, [n_train, n_val], generator=g)

    bs_train = min(args.bs, n_train)
    bs_val   = min(args.bs, n_val)
    dl_train = DataLoader(ds_train, batch_size=bs_train, shuffle=True,  num_workers=0, drop_last=False)
    dl_val   = DataLoader(ds_val,   batch_size=bs_val,   shuffle=False, num_workers=0, drop_last=False)

    #bs = min(args.bs, len(ds))                    
    #dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=0, drop_last=False)

    model = RetargetMLP(in_dim, out_dim).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=0.5, patience=args.plateau_patience, verbose=True
    )

    best_val = float('inf')

    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for xb, yb in dl_train: #dl
            xb, yb = xb.cuda(), yb.cuda()
            pred = model(xb)
            loss = RetargetMLP.loss(pred, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        train_loss = tot / max(1, len(dl_train))
        #print(f"[ep {ep}] loss={tot/len(dl):.6f}")

        model.eval()
        val_tot = 0.0
        with torch.no_grad():
            for xb, yb in dl_val:
                xb = xb.cuda(); yb = yb.cuda()
                pred = model(xb)
                val_tot += RetargetMLP.loss(pred, yb).item()
        val_loss = val_tot / max(1, len(dl_val))

        lr_now = opt.param_groups[0]['lr']
        print(f"[ep {ep}] train={train_loss:.6f}  val={val_loss:.6f}  lr={lr_now:.2e}")

        #Scheduler
        sched.step(val_loss)

        if val_loss + 1e-8 < best_val:
            best_val = val_loss
            ckpt_dir = os.path.dirname(args.ckpt)
            if ckpt_dir != '':
                os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(model.state_dict(), args.ckpt)
            #print(f"  ↳ saved best to {args.ckpt} (val={best_val:.6f})")

    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
    torch.save(model.state_dict(), args.ckpt)
    print(f"saved to {args.ckpt}")

if __name__ == '__main__':
    main()
