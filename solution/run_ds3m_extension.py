"""Stress-test transition-only adaptation in the frozen DS³M Toy generator."""
import argparse
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch


from _reproduction import checkout_revision, sha256
from ds3m.run import COMMIT, SOURCE


ROOT = Path(__file__).resolve().parent


STREAMS = 32
LENGTH = 166
BREAK = 120
ORIGINS = 40
HORIZON = 4
MODEL_SEEDS = range(5)
SCENARIOS = ("stable", "shift", "variance")
METHODS = ("fixed", "discount", "window", "oracle")


@dataclass
class State:
    y: torch.Tensor
    regime: torch.Tensor
    z: torch.Tensor
    hidden: torch.Tensor


def initial(model, shape, uniform, transition):
    # Initialize the regime from the stationary law. The simulation discards early origins.
    p0 = transition[1, 0] / (transition[0, 1] + transition[1, 0])
    return State(torch.zeros((*shape, 1)), (uniform >= p0).long(),
                 torch.zeros((*shape, model.z_dim)),
                 torch.zeros((1, int(np.prod(shape)), model.h_dim)))


def gaussian_parameters(model, hidden, value, network, shape):
    features = torch.cat((hidden.reshape(*shape, model.h_dim), value), dim=-1)
    body = getattr(model, network + "_list")
    means = getattr(model, network + "_mean_list")
    scales = getattr(model, network + "_std_list")
    output = []
    for index in range(model.d_dim):
        features_j = features[..., index, :] if network == "yemission" else features
        hidden_j = body[index](features_j)
        output.append((means[index](hidden_j), scales[index](hidden_j)))
    mean, scale = zip(*output)
    return torch.stack(mean, dim=-2), torch.stack(scale, dim=-2)


def select(values, regime):
    index = regime[..., None, None].expand(*regime.shape, 1, values.shape[-1])
    return values.gather(-2, index).squeeze(-2)


def predict(model, old, transition, noise, observation_scale=1):
    uniform, z_noise, y_noise = noise
    shape = old.regime.shape
    batch = torch.arange(shape[0]).view(shape[0], *([1] * (len(shape) - 1)))
    regime = (uniform >= transition[batch, old.regime, 0]).long()
    _, hidden = model.rnn_forward(old.y.reshape(1, -1, 1), old.hidden)
    mean, scale = gaussian_parameters(model, hidden, old.z, "ztrainsition", shape)
    z = select(mean, regime) + select(scale, regime) * z_noise
    hidden_j = hidden.reshape(*shape, 1, model.h_dim).expand(*shape, 2, model.h_dim)
    mean, scale = gaussian_parameters(model, hidden_j, z.unsqueeze(-2).expand(*shape, 2, z.shape[-1]),
                                      "yemission", (*shape, 2))
    y = select(mean, regime) + observation_scale * select(scale, regime) * y_noise
    return State(y, regime, z, hidden)


def dynamics_noise(generator, shape, dims):
    return (torch.rand(shape, generator=generator),
            torch.randn((*shape, dims), generator=generator),
            torch.randn((*shape, 1), generator=generator))


def simulation(model, transition, changed, scenario, generator):
    batch = transition.expand(STREAMS, -1, -1)
    state = initial(model, (STREAMS,), torch.rand(STREAMS, generator=generator), transition)
    sequences, regimes = [state.y[:, 0]], [state.regime]
    for t in range(1, LENGTH):
        matrix = changed.expand_as(batch) if scenario == "shift" and t >= BREAK else batch
        shock = scenario == "variance" and BREAK <= t < BREAK + ORIGINS
        state = predict(model, state, matrix, dynamics_noise(generator, (STREAMS,), model.z_dim),
                        observation_scale=2 if shock else 1)
        sequences.append(state.y[:, 0])
        regimes.append(state.regime)
    return torch.stack(sequences), torch.stack(regimes)


def assimilate(model, old, observed, transition, z_noise, offset):
    """Enumerate destination states for each equally weighted parent particle."""
    shape = old.regime.shape
    batch, num_particles = shape
    _, hidden = model.rnn_forward(old.y.reshape(1, -1, 1), old.hidden)
    mean, scale = gaussian_parameters(model, hidden, old.z, "ztrainsition", shape)
    candidate = mean + scale * z_noise
    hidden_j = hidden.reshape(*shape, 1, model.h_dim).expand(*shape, 2, model.h_dim)
    mean, scale = gaussian_parameters(model, hidden_j, candidate, "yemission", (*shape, 2))
    log_p_y = (-0.5 * ((observed[:, None, None, None] - mean) / scale).square()
               - scale.log()).sum(dim=-1)
    prior_row = transition[torch.arange(batch)[:, None], old.regime]
    normalized = (log_p_y + prior_row.log()).flatten(1).softmax(dim=1)
    source = torch.nn.functional.one_hot(old.regime, num_classes=2).float()
    counts = torch.einsum("bpi,bpj->bij", source, normalized.reshape(batch, num_particles, 2))

    # Resample the weighted candidates. The carried GRU state is driven only by observed y.
    cdf = normalized.cumsum(dim=1)
    cdf[:, -1] = 1
    positions = (torch.arange(num_particles)[None, :] + offset[:, None]) / num_particles
    indices = torch.searchsorted(cdf, positions.contiguous()).clamp_max(2 * num_particles - 1)
    latent_indices = indices.unsqueeze(-1).expand(-1, -1, model.z_dim)
    z = candidate.flatten(1, 2).gather(1, latent_indices)
    return State(observed[:, None, None].expand(-1, num_particles, 1), indices % 2, z, hidden), counts


def empirical_crps(ensemble, observed):
    size = ensemble.shape[-1]
    order_weights = 2 * torch.arange(size) - size + 1
    sorted_values = ensemble.sort(dim=-1).values
    return (ensemble - observed[:, None]).abs().mean(dim=-1) - (
        sorted_values * order_weights
    ).sum(dim=-1) / size**2


@torch.inference_mode()
def evaluate(model, trained_seed, scenario, base, changed, method, particles):
    generator = torch.Generator().manual_seed(14000 + trained_seed)
    observed, truth = simulation(model, base, changed, scenario, generator)
    generator = torch.Generator().manual_seed(24000 + trained_seed)
    forecast_generator = torch.Generator().manual_seed(34000 + trained_seed)
    shape = (STREAMS, particles)
    state = initial(model, shape, torch.rand(shape, generator=generator), base)
    base_batch = base.expand(STREAMS, -1, -1)
    transition = base_batch
    total = torch.zeros_like(transition)
    buffer = []
    post_break = changed.expand_as(transition) if scenario == "shift" else base_batch
    rows = []
    for t in range(1, BREAK + ORIGINS):
        z_noise = torch.randn((*shape, 2, model.z_dim), generator=generator)
        offset = torch.rand(STREAMS, generator=generator)
        if method == "oracle" and t >= BREAK:
            transition = post_break
        state, pair = assimilate(model, state, observed[t], transition, z_noise, offset)
        if method == "discount":
            total = 0.95 * total + pair
        if method == "window":
            buffer.append(pair)
            total = total + pair
            if len(buffer) > 32:
                total = total - buffer.pop(0)
        if method in ("discount", "window"):
            counts = total.clamp_min(0) + 10 * base_batch
            transition = counts / counts.sum(dim=-1, keepdim=True)
        if t < BREAK:
            continue
        future = state
        error = torch.linalg.matrix_norm(transition - post_break)
        for h in range(1, HORIZON + 1):
            future = predict(model, future, transition,
                             dynamics_noise(forecast_generator, shape, model.z_dim))
            if h not in (1, HORIZON):
                continue
            ensemble = future.y[..., 0]
            actual = observed[t + h]
            crps = empirical_crps(ensemble, actual).numpy()
            mae = (ensemble.mean(dim=-1) - actual).abs().numpy()
            brier = ((future.regime == 1).float().mean(dim=1) - truth[t + h]).square().numpy()
            rows.extend({
                "checkpoint_seed": trained_seed, "stream": i, "scenario": scenario, "method": method,
                "offset": t - BREAK, "horizon": h, "crps": float(crps[i]), "mae": float(mae[i]),
                "brier": float(brier[i]), "transition_error": float(error[i]),
            } for i in range(STREAMS))
    return rows


def increased_switching(base):
    changed = base.clone()
    changed[0, 1] *= 1.6
    changed[1, 0] *= 1.6
    changed[0, 0] = 1 - changed[0, 1]
    changed[1, 1] = 1 - changed[1, 0]
    return changed


def summarize(rows):
    # Average within each stream before resampling. Intervals condition on the five fitted checkpoints.
    dtype = [("seed", int), ("stream", int), ("scenario", "U12"), ("method", "U12"), ("horizon", int),
             ("crps", float), ("mae", float), ("brier", float), ("transition_error", float)]
    fields = ("checkpoint_seed", "stream", "scenario", "method", "horizon",
              "crps", "mae", "brier", "transition_error")
    array = np.array([tuple(row[key] for key in fields) for row in rows], dtype=dtype)
    rng = np.random.default_rng(56401)
    samples = rng.integers(STREAMS, size=(4000, len(MODEL_SEEDS), STREAMS))
    strata = np.arange(len(MODEL_SEEDS))[None, :, None]
    summaries = []
    for scenario in SCENARIOS:
        for h in (1, HORIZON):
            subset = array[(array["scenario"] == scenario) & (array["horizon"] == h)]
            matrices = {
                method: np.stack([
                    subset["crps"][(subset["method"] == method) & (subset["seed"] == s)]
                    .reshape(ORIGINS, STREAMS).mean(axis=0) for s in MODEL_SEEDS
                ]) for method in METHODS
            }
            for method in METHODS:
                scores = subset[subset["method"] == method]
                delta = matrices[method] - matrices["fixed"]
                interval = np.quantile(delta[strata, samples].mean(axis=(1, 2)), [0.025, 0.975])
                summaries.append({
                    "scenario": scenario, "horizon": h, "method": method,
                    **{metric: float(scores[metric].mean()) for metric in ("crps", "mae", "brier", "transition_error")},
                    "delta_crps": float(delta.mean()), "lower": float(interval[0]), "upper": float(interval[1]),
                    "seed_delta_min": float(delta.mean(axis=1).min()), "seed_delta_max": float(delta.mean(axis=1).max()),
                })
    return summaries


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(args):
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, checkpoints = [], []
    with tempfile.TemporaryDirectory(prefix="ds3m-extension-") as temp:
        clone = Path(temp) / "repo"
        checkout_revision(args.source or SOURCE, COMMIT, clone)
        sys.path.insert(0, str(clone))
        from src.DSSSMCode import DSSSM

        for seed in MODEL_SEEDS:
            output = args.paper_results / f"seed-{seed}"
            weight_file = output / "model_weights.pt"
            run = json.loads((output / "run.json").read_text())
            digest = sha256(weight_file)
            if run["commit"] != COMMIT or run["sha256"][weight_file.name] != digest:
                raise ValueError(f"DS³M checkpoint metadata mismatch for seed {seed}")
            model = DSSSM(1, 1, 10, 2, 2, 1, torch.device("cpu"))
            model.load_state_dict(torch.load(weight_file, weights_only=True, map_location="cpu"))
            model.eval()
            base = model.TransitionMatrix().detach()
            changed = increased_switching(base)
            checkpoints.append({"seed": seed, "weights_sha256": digest, "base": base.tolist(),
                                "changed": changed.tolist()})
            for scenario in SCENARIOS:
                print(f"DS3M checkpoint {seed}, {scenario}", flush=True)
                for method in METHODS:
                    rows.extend(evaluate(model, seed, scenario, base, changed, method, args.particles))

    write_csv(args.output / "ds3m_extension_summary.csv", summarize(rows))
    raw = args.output / "ds3m_extension_scores.csv"
    write_csv(raw, rows)
    with raw.open("rb") as stream, raw.with_suffix(".csv.gz").open("wb") as target:
        with gzip.GzipFile(filename="", fileobj=target, mode="wb", mtime=0) as compressed:
            shutil.copyfileobj(stream, compressed)
    raw.unlink()
    protocol = {
        "checkpoints": checkpoints, "ds3m_commit": COMMIT, "torch": torch.__version__,
        "particles_and_forecast_members": args.particles, "streams_per_checkpoint": STREAMS,
        "length": LENGTH, "break_index": BREAK, "scored_origins": ORIGINS, "horizons": [1, HORIZON],
        "adaptation": {"decay": 0.95, "prior_strength": 10, "window": 32},
        "shift_off_diagonal_multiplier": 1.6, "std_multiplier": 2,
        "simulation_seed_base": 14000, "filter_seed_base": 24000, "forecast_seed_base": 34000,
    }
    (args.output / "ds3m_extension_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-results", type=Path, default=ROOT.parent / "ds3m" / "results",
                        help="Directory containing the seed-specific DS³M training results")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--source", help="Local clone with the pinned upstream DS³M revision")
    parser.add_argument("--particles", type=int, choices=(64, 128, 256), default=128)
    main(parser.parse_args())
