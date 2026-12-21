import json
import matplotlib.pyplot as plt

with open("transformer_lr0p002_256embdsize_dropout0p2_4lyrs.json") as f:
    r = json.load(f)

plt.figure(figsize=(8, 5))
plt.plot(r["steps"], r["train"], label="train")
plt.plot(r["steps"], r["val"], label="val")
plt.axvline(r["best_step"], linestyle="--", color="gray",
            label=f"best val {r['best_val']:.3f} (step {r['best_step']})")
plt.ylim(1.0, 2.6)   # hides the first few steps, so the later curves are readable
plt.xlabel("step")
plt.ylabel("loss")
plt.title("Char-level Transformer on Tiny Shakespeare")
plt.grid(alpha=0.3)
plt.legend()
plt.savefig("loss_curves.png", dpi=150, bbox_inches="tight")