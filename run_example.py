import os

from library.CEOP.bnb import solve_BNB
from library.CEOP.helpers import load_instance


instance = "tsiligirides_problem_1_budget_20.txt"
p, s, t_max = load_instance(os.path.join("resources", "OP", instance))
result = solve_BNB(p, s, t_max, r=0.5, time_limit=300, verbose=True)
print(result)
