"""Fit 4414 output heads on partial-observation demonstrations."""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def load_rows(paths, width):
    rows = np.concatenate([np.fromfile(p, dtype='<f4').reshape(-1, width + 7) for p in paths])
    if not len(rows) or not np.isfinite(rows).all():
        raise ValueError('Expected finite demonstrations')
    return rows[:, :width], rows[:, width:]


def features(data, checkpoint, weights):
    mean = np.asarray(checkpoint['obsMean'], dtype=np.float32)
    std = np.asarray(checkpoint['obsStd'], dtype=np.float32)
    h = np.clip((data - mean) / std, -10, 10)
    offset = 0
    activation = {'tanh': np.tanh, 'relu': lambda z: np.maximum(z, 0),
                  'elu': lambda z: np.where(z > 0, z, np.expm1(np.minimum(z, 0)))}
    for width in checkpoint['hidden']:
        end = offset + h.shape[1] * width
        layer = weights[offset:end].reshape(width, h.shape[1])
        bias = weights[end:end + width]
        h = activation[checkpoint.get('activation', 'tanh')](h @ layer.T + bias)
        offset = end + width
    return np.column_stack((h, np.ones(len(h), np.float32))), offset


def heads(weights, width):
    split = 3 * width
    move = np.column_stack((weights[:split - 3].reshape(3, width - 1), weights[split - 3:split]))
    buttons = np.column_stack((weights[split:-4].reshape(4, width - 1), weights[-4:]))
    return np.concatenate((move, buttons)).T


def fit(train, target, prior, penalty):
    gram = (train.T @ train).astype(np.float64)
    prior = prior.astype(np.float64)
    gram.flat[::len(gram) + 1] += penalty
    movement = np.linalg.solve(gram, train.T @ target[:, :3] + penalty * prior[:, :3])
    binary = target[:, 3:].astype(np.float64)
    train = train.astype(np.float64)
    baseline = prior[:, 3:]

    def loss(flat):
        candidate = flat.reshape(baseline.shape)
        logits = train @ candidate
        delta = candidate - baseline
        value = (np.logaddexp(0, logits) - binary * logits).sum() + penalty * np.square(delta).sum() / 2
        jacobian = train.T @ (expit(logits) - binary) + penalty * delta
        return value, jacobian.ravel()

    result = minimize(loss, baseline.ravel(), jac=True, method='L-BFGS-B', options={'maxiter': 110})
    return np.concatenate((movement, result.x.reshape(baseline.shape)), axis=1)


def metrics(samples, labels, weight):
    output = samples @ weight
    result = {'drive_mae': np.abs(np.clip(output[:, :3], -1, 1) - labels[:, :3]).mean(axis=0).round(4).tolist()}
    for i, button in enumerate(('intake', 'shoot', 'pass', 'outtake'), 3):
        on = output[:, i] > 0
        expected = labels[:, i] == 1
        result[button] = {'f1': round(float(2 * (on & expected).sum() / max(1, on.sum() + expected.sum())), 4),
                          'positive': int(expected.sum())}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, default=Path('js/nn/shared/all-robot-model.json'))
    parser.add_argument('--prior-adapter', type=Path, help='start from existing heads for this checkpoint')
    parser.add_argument('--replay-teacher', action='store_true', help='enable replay-trained guidance in adaptive cycles')
    parser.add_argument('--train', nargs='+', type=Path, required=True)
    parser.add_argument('--validation', nargs='+', type=Path, required=True)
    parser.add_argument('--penalty', type=float, default=8.)
    parser.add_argument('--blend', type=float, default=1., help='fraction of the learned correction to apply')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if set(p.resolve() for p in args.train) & set(p.resolve() for p in args.validation):
        parser.error('training and validation must use different matches')
    if not 0 < args.penalty < float('inf'):
        parser.error('penalty must be positive and finite')
    if not 0 < args.blend <= 1.:
        parser.error('blend must be in (0, 1]')
    raw = args.policy.read_bytes()
    checkpoint = json.loads(raw)
    if checkpoint.get('arch', 'mlp') != 'mlp':
        parser.error('expected an exported MLP')
    width = checkpoint['obsDim']
    weights = np.frombuffer(base64.b64decode(checkpoint['weights']), dtype='<f4')
    data, target = load_rows(args.train, width)
    validation, expected = load_rows(args.validation, width)
    train, offset = features(data, checkpoint, weights)
    valid, _ = features(validation, checkpoint, weights)
    initial = weights[offset:]
    if args.prior_adapter:
        adapter = json.loads(args.prior_adapter.read_bytes())
        if adapter.get('format') != 'frsim-mlp-heads' or adapter.get('base_sha256') != sha256(raw).hexdigest():
            parser.error('prior adapter must match the checkpoint')
        initial = np.frombuffer(base64.b64decode(adapter['weights'], validate=True), dtype='<f4')
        if len(initial) != 7 * train.shape[1] or not np.isfinite(initial).all():
            parser.error('invalid prior adapter output heads')
    prior = heads(initial, train.shape[1])
    fitted = fit(train, target, prior, args.penalty)
    trained = (prior + args.blend * (fitted - prior)).T.astype('<f4')
    comparison = {'before': metrics(valid, expected, prior), 'after': metrics(valid, expected, trained.T)}
    tail = b''.join(layer.tobytes() for i, j in ((0, 3), (3, 7))
                    for layer in (trained[i:j, :-1], trained[i:j, -1]))
    output = {'format': 'frsim-mlp-heads', 'base_sha256': sha256(raw).hexdigest(),
              'training': {'samples': len(data), 'validation_samples': len(validation),
                           'train_matches': [p.stem for p in args.train],
                           'validation_matches': [p.stem for p in args.validation],
                           'penalty': args.penalty, 'blend': args.blend, 'metrics': comparison,
                           **({'replay_teacher': True} if args.replay_teacher else {})},
              'weights': base64.b64encode(tail).decode('ascii')}
    args.out.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output['training'], indent=2))


if __name__ == '__main__':
    main()
