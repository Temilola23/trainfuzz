"""Candidate, not yet in docs/bugs.md (found by trainfuzz check's tests, Nov 28 2026).

A parameter that never got a gradient has no optimizer state, so get_state_dict saves none for it. Loading that
checkpoint into a fresh optimizer fails: get_state_dict on the fresh optimizer first initializes state for every
parameter (a step with zero gradients), so the load plan asks for the unused parameter's state, which the
checkpoint does not have.

    python unused_param_optim_state.py [sgd|adamw] [used] [partial]    # one process, no process group needed

Related: pytorch/pytorch#164257 (closed by #165228), which fixed set_state_dict's KeyError for the same model;
the default load planner still rejects the checkpoint.
"""

import sys
import tempfile

import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

OPT = sys.argv[1] if len(sys.argv) > 1 else "sgd"
USE_ALL = "used" in sys.argv[2:]  # control: every parameter gets a gradient
PARTIAL = "partial" in sys.argv[2:]  # DefaultLoadPlanner(allow_partial_load=True), as in #164257


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.spare = nn.Linear(4, 4)  # never used unless USE_ALL

    def forward(self, x):
        y = self.fc(x)
        return y + self.spare(x) if USE_ALL else y


def make():
    torch.manual_seed(0)
    m = Model()
    if OPT == "sgd":
        o = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9)
    else:
        o = torch.optim.AdamW(m.parameters(), lr=1e-2)
    return m, o


m, o = make()
m(torch.randn(8, 4)).pow(2).mean().backward()
o.step()
print(
    torch.__version__,
    OPT,
    "all params used" if USE_ALL else "spare unused",
    "| params with optimizer state:",
    sorted(n for n, p in m.named_parameters() if p in o.state),
)
d = tempfile.mkdtemp()
msd, osd = get_state_dict(m, o)
dcp.save({"model": msd, "optim": osd}, checkpoint_id=d)

m2, o2 = make()
msd2, osd2 = get_state_dict(m2, o2)
state = {"model": msd2, "optim": osd2}
try:
    dcp.load(state, checkpoint_id=d, planner=dcp.DefaultLoadPlanner(allow_partial_load=PARTIAL))
    set_state_dict(m2, o2, model_state_dict=state["model"], optim_state_dict=state["optim"])
    ok = all(
        torch.equal(
            o.state[p]["momentum_buffer" if OPT == "sgd" else "exp_avg"],
            o2.state[p2]["momentum_buffer" if OPT == "sgd" else "exp_avg"],
        )
        for p, p2 in zip(m.parameters(), m2.parameters())
        if p in o.state
    )
    print("load OK, restored state equal:", ok)
except BaseException as e:  # DCP raises CheckpointException, a BaseException
    import traceback

    tb = traceback.format_exc()
    i = tb.find("RuntimeError: Missing key")
    print("load FAILED:", type(e).__name__, tb[i : tb.find("\n", i)] if i >= 0 else str(e)[:200])
