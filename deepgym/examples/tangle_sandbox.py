"""Score one gym on a Tangle sandbox.

Needs ``pip install "deepgym[tangle]"`` and ``TANGLE_API_KEY``.

    python examples/tangle_sandbox.py
"""

from pathlib import Path

from deepgym import DeepGym
from deepgym.registry import load_environment_dir

gym = Path(__file__).resolve().parents[1] / 'src' / 'deepgym' / 'envs' / 'python_sorting'
env = load_environment_dir(gym)
solution = (gym / 'reference_solution.py').read_text()
result = DeepGym(mode='tangle').run(env, solution)
print(result.score, result.passed, result.sandbox_id)
