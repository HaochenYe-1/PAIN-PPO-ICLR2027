"""p* trajectory of one fork run.

p* is the policy's probability of the verified action a* on the teaching set authorized at the update before the
fork (cohort.npz), evaluated on every policy snapshot saved in the run's snapshot directory.
usage (run from the rcap tree): python pstar.py SNAP_DIR > SNAP_DIR/pstar.json
"""
import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policies.PPO import PolicyNet

d = sys.argv[1]; ETA = 0.5
c = np.load(f'{d}/cohort.npz'); X = torch.as_tensor(c['X']); A = torch.as_tensor(c['A'])
rec = {'rows': int(len(A)), 'keys': int(len(set(c['K'].tolist())))}
if len(A):
    net = PolicyNet(X.shape[1], 4, hidden_size=256)
    for p in sorted(glob.glob(f'{d}/u*.pt')):
        u = int(re.match(r'u(\d+)\.pt$', os.path.basename(p)).group(1))
        net.load_state_dict(torch.load(p, map_location='cpu'))
        with torch.no_grad():
            pa = torch.softmax(net(X), -1).gather(1, A[:, None])[:, 0].numpy()
        rec[f'u{u}'] = dict(median=float(np.median(pa)), frac_ge_eta=float((pa >= ETA).mean()), min=float(pa.min()))
json.dump(rec, sys.stdout, indent=0)
