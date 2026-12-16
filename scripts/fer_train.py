"""Train two independent baselines. Only aggregate scores belong in source control."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from fer_data import CLASSES, load
from fer_evaluate import assess


def hog(splits, out):
    from sklearn.svm import LinearSVC

    descriptor = cv.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)

    def features(images):
        return np.stack([descriptor.compute(pic).ravel() for pic in images])

    x, y = splits["Training"]
    model = LinearSVC(C=0.1, dual=False, random_state=38, max_iter=2000)
    model.fit(features(x), y)
    np.savez(out / "linear.npz", coef=model.coef_, intercept=model.intercept_)
    validation, truth = splits["PublicTest"]
    score = model.score(features(validation), truth)
    return model.predict(features(splits["PrivateTest"][0])), {"validation": float(score)}


def cnn(splits, out, epochs):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    mx.random.seed(38)
    rng = np.random.default_rng(38)
    layers = []
    inc = 1
    for width in (24, 48, 96):
        layers.extend(
            [
                nn.Conv2d(inc, width, 3, padding=1, bias=False),
                nn.BatchNorm(width),
                nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm(width),
                nn.ReLU(),
                nn.MaxPool2d(2, stride=2),
                nn.Dropout(0.15),
            ]
        )
        inc = width
    model = nn.Sequential(
        *layers,
        lambda z: z.reshape(z.shape[0], -1),
        nn.Linear(6 * 6 * 96, 128),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(128, 7),
    )
    opt = optim.AdamW(learning_rate=0.001, weight_decay=0.001)
    mx.eval(model.parameters())

    def loss_fn(net, inputs, labels):
        return nn.losses.cross_entropy(net(inputs), labels, reduction="mean")

    step = nn.value_and_grad(model, loss_fn)

    def tensor(arr):
        return mx.array(np.ascontiguousarray(arr[:, :, :, None]), dtype=mx.float32) / 127.5 - 1

    def predict(arr):
        model.eval()
        return np.concatenate(
            [
                np.array(mx.argmax(model(tensor(arr[i : i + 128])), axis=1))
                for i in range(0, len(arr), 128)
            ]
        )

    x, y = splits["Training"]
    validation, truth = splits["PublicTest"]
    best = -1
    logs = []
    for epoch in range(1, epochs + 1):
        model.train()
        if epoch in (9, 13):
            opt.learning_rate = opt.learning_rate * 0.3
        losses = []
        order = rng.permutation(len(x))
        for i in range(0, len(order), 128):
            ix = order[i : i + 128]
            batch = x[ix].copy()
            flip = rng.random(len(ix)) < 0.5
            batch[flip] = batch[flip, :, ::-1]
            dx, dy = rng.integers(0, 7, size=2)
            batch = np.pad(batch, ((0, 0), (3, 3), (3, 3)), mode="reflect")[
                :, dy : dy + 48, dx : dx + 48
            ]
            loss, grads = step(model, tensor(batch), mx.array(y[ix]))
            opt.update(model, grads)
            mx.eval(loss, model.state, opt.state)
            losses.append(loss.item())
        score = float((predict(validation) == truth).mean())
        logs.append({"epoch": epoch, "loss": float(np.mean(losses)), "validation": score})
        print(logs[-1], flush=True)
        if score > best:
            best = score
            model.save_weights(str(out / "cnn.safetensors"))
    model.load_weights(str(out / "cnn.safetensors"))
    return predict(splits["PrivateTest"][0]), {"validation": best, "epochs": logs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("model", choices=["hog", "cnn"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--out", type=Path, default=Path("output/study"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data, counts = load(args.archive)
    predictions, train = (
        cnn(data, args.out, args.epochs) if args.model == "cnn" else hog(data, args.out)
    )
    result = assess(data["PrivateTest"][1], {args.model: predictions})
    record = {"classes": CLASSES, "counts": counts, "training": train, "results": result}
    (args.out / (args.model + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    print(result)
