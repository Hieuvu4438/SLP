"""Weights of the co-learning network (accord_flow, reading `plan` only) as weights of sign_residual_refine, and a check on 24 validation clips that both say the same. (CPU)"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json
import sys
sys.path[:0] = [".", "src"]
import kit
import numpy as np
import torch
torch.set_num_threads(8)
A = "outputs/runs/accord_csl_s0r/accord_flow/seed0_20261230-001615-554910/checkpoints/model.pt"
B = "outputs/slp_research/test31/csl_colearn_s0.pt"
k = torch.load(A, map_location="cpu", weights_only=True)
gone = [n for n in k["net"] if n == "mark" or n.startswith("words_head.")]
s = {x: k[x] for x in k if x not in ("net", "readings", "hz")}
s.update(net={n: v for n, v in k["net"].items() if n not in gone}, planned=True, writes=False, clarity=False, residual=True, estimator="flow", steps=6)
print("dropped", gone, "left", len(s["net"]))
torch.save(s, B + ".new"); os.replace(B + ".new", B)
from methods.accord_flow.infer import Generator as Old
from methods.sign_residual_refine.infer import Generator as New
va = kit.split("csl"); plans = json.load(open("outputs/sign_residual_flow/plans/csl.json"))["val"]
ids = list(range(0, len(va.inputs), len(va.inputs) // 24))[:24]
x, p = [va.inputs[i] for i in ids], [plans[i] for i in ids]
a = Old(A, "cpu")(x, p, batch=8, stretch=1.092, hz=1.0, agree="never")
b = New(B, "cpu")(x, p, batch=8, stretch=1.092, clear="signed", calm=True)
print("same lengths", all(len(i) == len(j) for i, j in zip(a, b)), "largest difference", max(float(np.abs(np.asarray(i) - np.asarray(j)).max()) for i, j in zip(a, b)), "clips", len(a))
