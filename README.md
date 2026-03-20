# Linear Regression from Scratch

I wanted to understand how machine learning actually works — not use a library, but see what happens underneath.

Built with NumPy only. No sklearn.

---

## What it does

Fits a line `y = wx + b` to data using gradient descent.

The model starts with `w=0, b=0` and adjusts them every epoch by computing gradients and taking a small step in the right direction. After training, it recovers the true relationship in the data.

---

## What I learned

I ran the same training loop with five different learning rates: `0.001, 0.01, 0.1, 0.5, 0.9`.

![lr experiment](lr_experiment.png)

* `0.001` — learned but slowly
* `0.01` — clean convergence, this was the sweet spot
* `0.1` and above — exploded immediately

There is a clear threshold. Below it the model learns, above it it breaks.
It’s not gradual — it’s a cliff.

---

## Scaling Experiment

I then scaled the input data by 100x and ran the same training.

![scaling experiment](scaling_experiment.png)

This completely broke the model.

Learning rates that worked before started to diverge instantly.

After normalizing the data, training became stable again and even higher learning rates worked.

This showed me something important:

Learning rate is not fixed — it depends on the scale of the data.

Scaling increases the gradient size (roughly with X²), which makes the loss surface steeper.
As the surface gets steeper, the same learning rate becomes too large and causes divergence.

---

## Files

| File             | What it does                              |
| ---------------- | ----------------------------------------- |
| `model.py`       | LinearRegression class — gradient descent |
| `main.py`        | trains the model                          |
| `experiment.py`  | learning rate experiment                  |
| `experiment2.py` | scaling experiment                        |

---

## Run

```bash
pip install -r requirements.txt
python main.py
python experiment.py
python experiment2.py
```

---

## Goal

To understand how models actually learn, so I can move from using machine learning tools to building them.
