"""Watch one game using the project's own renderer and a trusted local checkpoint."""
import argparse
from importlib import import_module
from pathlib import Path


def play(env, model, seed, delay, wait):
    obs, _ = env.reset(seed=seed)
    steps = lines = 0
    paused = done = False
    env.render()
    while True:
        key = wait(40 if paused else delay) & 255
        if key in (27, ord('q'), ord('Q')):
            break
        if key == 32:
            paused = not paused
            continue
        if key in (ord('+'), ord('='), ord('-')):
            delay = max(25, delay // 2) if key != ord('-') else min(2000, delay * 2)
            continue
        if paused and key != ord('n'):
            continue
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(int(action.item()))
        steps += 1
        lines += int(info.get('lines_cleared', 0))
        env.render()
        print(f'\rSteps {steps}   Lines cleared {lines}    ', end='', flush=True)
        done = terminated or truncated
        if done:
            print('\n' + ('Game over' if terminated else 'Episode limit reached'))
            wait(2500)
            break
    print(f'\nFinished with {steps} steps and {lines} lines.')
    return steps, lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version', choices=['v8', 'v10'], nargs='?', default='v10')
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--delay', type=int, default=200, help='Milliseconds between placements')
    args = parser.parse_args()
    if args.delay < 1 or args.seed < 0:
        parser.error('Choose a positive delay and a nonnegative seed.')
    root = Path(__file__).resolve().parent
    version = args.version
    step = {'v8':700000, 'v10':800000}[version]
    path = root / 'checkpoints' / version / f'a2c_{version}_{step}_steps.zip'
    if not path.is_file():
        parser.error(f'Missing {path}. Put watch_a2c.py in the A2C folder, next to checkpoints/.')
    import cv2
    from stable_baselines3 import A2C
    module = f'train_a2c_{version}'
    if (root / (module + '_long.py')).is_file():
        module += '_long'
    make_env = import_module(module).make_env
    model = A2C.load(str(path), device='cpu')
    print(f'{version.upper()} at {step:,} steps | seed {args.seed}')
    print('Click the game window. Space pauses or resumes, n steps while paused, +/- changes speed, q quits.')
    env = make_env(render_mode='human')
    try:
        play(env, model, args.seed, args.delay, cv2.waitKey)
    finally:
        env.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
