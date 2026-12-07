"""Recompute the FLUX-schnell fit, prompt routes, image FID and paired intervals on CPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import t

from sana_budget_fid_math import FixedReference
from verify_flux_prompt_gain import digest, read, require


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/flux/prompt_gain_transfer_v1"
DEV = ROOT / "results/flux_dev/prompt_gain_fid_v1/selection.json"


def close(actual, frozen):
    x, y = np.asarray(actual), np.asarray(frozen)
    require(x.shape == y.shape and np.allclose(x, y, atol=1e-7, rtol=0), "Different frozen numerical result")
    return float(np.max(np.abs(x - y)))


def bank(split, signature, n):
    proof = OUT / f"{split}_sources.json"
    require(digest(proof) == signature, "Changed feature provenance")
    source = read(proof)
    path = OUT / f"{split}_features.npz"
    require(Path(source["archive"]) == path.relative_to(ROOT) and digest(path) == source["archive_sha256"],
            "Changed portable feature archive")
    with np.load(path, allow_pickle=False) as file:
        values = {key: file[key] for key in file.files}
    ids = values.pop("ids").tolist()
    require(len(ids) == len(set(ids)) == n and ids == [r["id"] for r in source["rows"]], "Different prompt IDs")
    keys = {"unit", "challenger", "reference", "pooled_clip"}
    if split == "holdout":
        keys.add("official")
    require(set(values) == keys, "Wrong feature keys")
    for key, matrix in values.items():
        require(matrix.shape == (n, 768 if key == "pooled_clip" else 2048) and matrix.dtype.kind == "f"
                and np.isfinite(matrix).all(), "Incompatible feature layout")
        for vector, row in zip(matrix, source["rows"], strict=True):
            expected = row["embedding_sha256"] if key == "pooled_clip" else row["images"][key]["feature_sha256"]
            require(sha256(vector.tobytes()).hexdigest() == expected, "Changed vector for " + row["id"])
    return ids, values


def fit_check(choice, ids, data, real):
    """Independently compute each row-replacement label with unsquared cross-factor SVD."""
    stack = np.vstack((data["unit"], data["challenger"])).astype(np.float64)
    n = len(ids)
    target = real.astype(np.float64)
    offsets = stack - target.mean(axis=0)
    target -= target.mean(axis=0)
    target /= np.sqrt(len(real) - 1)
    target_trace = np.vdot(target, target)
    # Every subset of generated rows shares this reference row factor.
    # QR of its cross matrix shortens the width without changing singular values.
    projected = np.linalg.qr((offsets @ target.T).T, mode="r").T

    def fid(indices):
        x = offsets[indices]
        delta = x.mean(axis=0)
        x -= delta
        z = projected[indices]
        z -= z.mean(axis=0)
        cross = np.linalg.svd(z, compute_uv=False).sum() / np.sqrt(len(indices) - 1)
        return float(delta @ delta + np.vdot(x, x) / (len(indices) - 1) + target_trace - 2 * cross)

    def labels(idx):
        defaults = idx
        contenders = idx + n
        initial, adjusted = fid(defaults), fid(contenders)
        forward, reverse = [], []
        for i in range(len(idx)):
            from_default, from_contender = defaults.copy(), contenders.copy()
            from_default[i], from_contender[i] = contenders[i], defaults[i]
            forward.append(fid(from_default) - initial)
            reverse.append(adjusted - fid(from_contender))
        return len(idx) * (np.array(forward) + reverse) / 2, forward, reverse

    def ridge(text, cost):
        mu, ybar = text.mean(0), cost.mean()
        x = text - mu
        rms = np.linalg.norm(x) / np.sqrt(len(text))
        if rms == 0:
            return np.zeros_like(mu), ybar
        left, s, vt = np.linalg.svd(x / rms, full_matrices=False)
        weights = (vt.T @ ((s / (1 + s ** 2)) * (left.T @ (cost - ybar)))) / rms
        return weights, ybar - mu @ weights

    text = data["pooled_clip"].astype(np.float64)
    order = sorted(range(n), key=lambda i: sha256(("dev-replacement-oof-v1/" + ids[i]).encode()).digest())
    groups = np.empty(n, dtype=int)
    groups[order] = np.arange(n) % 4
    require(np.array_equal(groups, choice["folds"]), "Changed cross-fitting folds")
    indices = np.arange(n)
    oof = np.empty(n)
    replacements = 0
    for fold in range(4):
        train, valid = indices[groups != fold], indices[groups == fold]
        cost, _, _ = labels(train)
        weights, intercept = ridge(text[train], cost)
        oof[valid] = text[valid] @ weights + intercept
        replacements += 2 * len(train)
    cost, forward, reverse = labels(indices)
    weights, intercept = ridge(text, cost)
    errors = [close(oof, choice["oof_predicted_cost"]), close(cost, choice["symmetrized_cost"]),
              close(forward, choice["forward_delta"]), close(reverse, choice["reverse_delta"]),
              close(weights, choice["model"]["weights"]), close(intercept, choice["model"]["intercept"])]
    mask = oof < 0
    require(np.array_equal(mask, np.array(choice["oof_predicted_cost"]) < 0)
            and int(mask.sum()) == choice["oof_challenger_count"], "Different cross-fitted routes")
    scores = {key: fid(rows) for key, rows in [("unit", indices), ("challenger", indices + n),
                                                 ("adaptive", indices + mask * n)]}
    errors.extend(close(value, choice["oof_scores"][key]) for key, value in scores.items())
    require(min(scores, key=scores.get) == choice["winner"], "Different local selection")
    return dict(n=n, oof_scores=scores, oof_challenger=int(mask.sum()), winner=choice["winner"],
                single_image_replacements=replacements + 2*n, maximum_error=max(errors))


def holdout_check(selection, end, train_ids):
    ids, data = bank("holdout", end["sources"], 256)
    require(set(train_ids).isdisjoint(ids), "Fit/held-out prompt overlap")
    routes = read(OUT / "routes.json")
    require(routes["ids"] == ids and routes["selection"] == end["selection"] == digest(OUT / "selection.json")
            and end["routes"] == digest(OUT / "routes.json"), "Different frozen routes or cohort")
    models = {"local": (selection["local"]["model"], selection["local"]["winner"]),
              "dev": (selection["dev_model"], selection["dev_winner"])}
    arms = {name: data[name] for name in ("unit", "challenger", "official")}
    counts = {}
    for source, (model, winner) in models.items():
        adaptive = (data["pooled_clip"].astype(np.float64) @ np.asarray(model["weights"]) + model["intercept"]) < 0
        name = source + "_adaptive"
        saved = np.asarray(routes[name])
        require(winner in ("adaptive", "unit", "challenger") and saved.dtype == np.bool_
                and np.array_equal(adaptive, saved), "Different prompt choices for " + name)
        counts[name] = int(adaptive.sum())
        arms[name] = np.where(adaptive[:, None], arms["challenger"], arms["unit"])
        arms[source + "_selected"] = arms[name] if winner == "adaptive" else arms[winner]
    require(set(end["scores"]) == set(arms), "Different scored configurations")
    groups = np.random.default_rng(20261206).permutation(len(ids)).reshape(8, -1)
    keep = [np.ones(len(ids), dtype=bool)] + [~np.isin(np.arange(len(ids)), group) for group in groups]
    panels = []
    for selected in keep:
        reference = FixedReference(data["reference"][selected])
        indices = np.arange(int(selected.sum()))
        panels.append({key: reference.bind(x[selected]).fid(indices) for key, x in arms.items()})
    full = panels[0]
    errors = [close(full[key], expected) for key, expected in end["scores"].items()]
    required = {k + "_minus_" + v for k in ("local_adaptive", "dev_adaptive")
                for v in ("unit", "challenger", "official")} | {"dev_adaptive_minus_local_adaptive"}
    require(set(end["paired"]) == required, "Missing registered pairing")
    for key, item in end["paired"].items():
        a, b = key.split("_minus_")
        delta = full[a] - full[b]
        deleted = np.array([v[a] - v[b] for v in panels[1:]])
        se = np.std(deleted, ddof=1) * (len(groups)-1) / np.sqrt(len(groups))
        radius = t.ppf(.975, len(groups)-1) * se
        errors.extend([close(delta, item["full"]["difference"]), close([delta - radius, delta + radius], item["approximate_t95"])])
        require(item["seed"] == 20261206 and item["groups"] == 8 and item["group_size"] == 32
                and item["count"] == 256 and item["omitted_indices"] == groups.tolist(), "Different deletion groups")
        errors.extend([close(se, item["delete_group_se"]), close(deleted, item["leave_group_out_delta"])])
    return dict(n=len(ids), scores=full, adaptive_counts=counts, paired_intervals=len(required),
                groups=8, seed=20261206, maximum_error=max(errors))


def run(stage):
    selection_path = OUT / "selection.json"
    selection = read(selection_path)
    protocol = OUT / "protocol.json"
    real_path = ROOT / "results/fid_protocol/real_fit2500/features.npz"
    require(selection["protocol"] == digest(protocol) and read(protocol)["plan"]["real2500"] == digest(real_path),
            "Changed protocol or fixed training reference")
    dev = read(DEV)
    require(selection["dev_selection"] == digest(DEV) and selection["dev_model"] == dev["model"]
            and selection["dev_winner"] == dev["winner"], "Different FLUX-dev source")
    ids, data = bank("train", selection["training_sources"], 128)
    with np.load(real_path, allow_pickle=False) as file:
        training = fit_check(selection["local"], ids, data, file["features"])
    result = dict(implementation=digest(Path(__file__)), scorer=digest(Path(__file__).with_name("sana_budget_fid_math.py")),
                  protocol=digest(protocol), selection=digest(selection_path), train=training)
    if stage == "holdout":
        result["outcome"] = digest(OUT / "outcome.json")
        result["holdout"] = holdout_check(selection, read(OUT / "outcome.json"), ids)
    path = OUT / ("verification.json" if stage == "holdout" else "train_verification.json")
    if path.exists():
        previous = read(path)
        for k in ("protocol", "selection", "implementation", "scorer", "outcome"):
            require(previous.get(k) == result.get(k), "Different previous verification at " + str(path))
    else:
        with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
        Path(f.name).replace(path)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "holdout"))
    run(parser.parse_args().stage)
