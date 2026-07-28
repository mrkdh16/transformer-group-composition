"""Cheap lr ladder: train each (group, lr) for a short budget and report whether
the trajectory stays finite and where the loss gets to. Feeds the choice of lr
for the proper gradient-flow diagnostic."""
import json
import sys
from pathlib import Path

ROOT = Path("/mnt/xdata/mark/transformer-group-composition")
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from tgc import data as D
from tgc.finite_groups import from_spec
from tgc.model import Config
from tgc.train import TrainConfig, train

group, device, steps, maxt = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
out = []
G = from_spec(group)
data = D.build(G, k=3, train_frac=0.8, seed=0, max_tuples=maxt)
for lr in [1.0, 0.3, 0.1, 0.03]:
    mcfg = Config(n=G.order, k=3, n_heads=1, init_scale=0.05, no_embed=True,
                  pos_encoding="onehot")
    tcfg = TrainConfig(steps=steps, lr=lr, weight_decay=0.0, batch_size=None,
                       lr_schedule="constant", warmup_steps=0, eval_every=250,
                       seed=0, optimizer="sgd", stop_at_test_acc=None)
    _, hist, final = train(data, mcfg, tcfg, device=device, verbose=False)
    tl = np.array(hist.train_loss)
    row = {"group": group, "lr": lr, "final_train_loss": final["final_train_loss"],
           "final_train_acc": final["final_train_acc"],
           "final_test_acc": final["final_test_acc"],
           "any_nan": bool(np.isnan(tl).any()),
           "first_nan_step": int(hist.step[int(np.argmax(np.isnan(tl)))]) if np.isnan(tl).any() else None,
           "max_loss_increase": float(np.nanmax(np.diff(tl))) if len(tl) > 1 else 0.0,
           "min_train_loss": float(np.nanmin(tl)),
           "steps": steps}
    out.append(row)
    print(f"{group} lr={lr:<5g} nan={row['any_nan']!s:<5} "
          f"final_loss={row['final_train_loss']:.4f} min={row['min_train_loss']:.4f} "
          f"train_acc={row['final_train_acc']:.2%} test_acc={row['final_test_acc']:.2%} "
          f"max_jump={row['max_loss_increase']:+.4f}", flush=True)
    Path(f"/mnt/xdata/.claude-mark/jobs/fc107ca5/tmp/lrscan_{group}.json").write_text(json.dumps(out, indent=2))
