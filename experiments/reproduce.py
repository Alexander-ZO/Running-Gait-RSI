"""离线重建模拟开发集、留出集与消融实验，逐轮验证检测器和策略状态。"""
from check_loop import ROOT, np, json
from dataclasses import asdict
from src.rsi.evaluator import Config, evaluate
from src.rsi.v3 import search_v3, utility
from src.rsi.loop import ACTIONS
from statistics import mean


def sample(index, cycles, period, noise, amplitude):
    # 每个完整周期左右脚各触地一次，真值由生成机制给出。
    rng = np.random.default_rng(2026 + index)
    t = np.arange(cycles * period) * (2*np.pi/period)
    hip = np.stack([400 + amplitude*np.cos(3*t)]*2)
    ankle = hip + 250 + np.stack([40*np.cos(t), -40*np.cos(t)])
    ankle += rng.normal(0, noise, ankle.shape)
    ankle[index % 2, 41:44] = np.nan
    return (f'sim{index}', (ankle, hip), 30, cycles*2)


def audit(dev, log):
    cfg, parent = Config(), 0
    best = utility(evaluate(dev, cfg)[1], True)
    A = np.stack([np.eye(5) for _ in ACTIONS])
    b = np.zeros((len(ACTIONS), 5))
    assert len(log['history']) == 50 and best == log['initial']
    for t, h in enumerate(log['history'], 1):
        assert (t, parent, asdict(cfg), best) == (h['iteration'], h['parent'], h['before'], h['previous'])
        trial = Config(**h['candidate'])
        rows = evaluate(dev, trial)[1]
        score = utility(rows, True)
        assert rows == h['metrics'] and score == h['score']
        assert score-best == h['reward'] and (score > best) == h['accepted']
        x = np.array(h['context'])
        j = ACTIONS.index(h['action'])
        z = np.stack([np.linalg.solve(a, x) for a in A])
        ucb = (z*b).sum(axis=1) + .12*h['factor']*np.sqrt(z@x)
        np.testing.assert_allclose(ucb, h['ucb'], atol=1e-10)
        assert np.isclose(ucb[j], ucb.max())
        if log['learn']:
            A[j] += np.outer(x, x)
            b[j] += (score-best)*x
        if score > best:
            best, parent, cfg = score, t, trial
    assert (parent, best, asdict(cfg)) == (log['version'], log['score'], log['best'])
    np.testing.assert_allclose(A, log['state']['A'])
    np.testing.assert_allclose(b, log['state']['b'])
    return cfg


def main():
    if not __debug__:
        raise RuntimeError('请勿使用 -O')
    dev = [sample(0, 12, 30, 1, 30), sample(1, 14, 26, 2, 24)]
    test = [sample(2, 13, 28, 3, 28), sample(3, 11, 32, 4, 18)]
    out = ROOT/'results/synthetic/paired'
    out.mkdir(parents=True, exist_ok=True)
    result = []
    for seed in range(5):
        for learn in (False, True):
            log = search_v3(dev, seed, learn=learn)
            cfg = audit(dev, log)
            score, rows = evaluate(test, cfg)
            log.update(held_out=rows, dev=[d[0] for d in dev])
            name = ('learn' if learn else 'frozen') + str(seed)
            (out/(name+'.json')).write_text(json.dumps(log, allow_nan=False), encoding='utf8')
            result.append(dict(seed=seed, learn=learn, version=log['version'],
                               accepted=sum(h['accepted'] for h in log['history']), loss=1-score))
    (out/'summary.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print('initial held-out loss %.4f' % (1-evaluate(test, Config())[0]))
    for learn in (False, True):
        print('learn=%s held-out loss %.4f' % (learn,mean(r['loss'] for r in result if r['learn']==learn)))
    print('Verified 500 candidate evaluations and 10 final policy states.')


if __name__ == '__main__':
    main()
