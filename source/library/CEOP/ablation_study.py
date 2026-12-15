from library.CEOP.bnb import solve_BNB
from library.CEOP.helpers import load_instance, PATH_TO_INSTANCES, PATH_TO_BNB_ABLATION_RESULTS, RS
from typing import List, Tuple
import os 
from tqdm import tqdm
import json
from itertools import product
import random
    
def perform_ablation_study(problem_instances_and_radii: List[Tuple[str, float]]):
    """Run completion and infeasibility ablations with node filtering disabled."""
    print(problem_instances_and_radii)
    random.shuffle(problem_instances_and_radii)
    for problem_instance, r in tqdm(problem_instances_and_radii):
        p, s, t_max = load_instance(os.path.join(PATH_TO_INSTANCES, problem_instance))
        
        for removed_aspect in ("completion", "infeasibility"):
            path_to_res = os.path.join(PATH_TO_BNB_ABLATION_RESULTS, removed_aspect, problem_instance.removesuffix(".txt") + f"_{r:g}.json")
            if os.path.exists(path_to_res): # NOTE: Skip already computed combinations
                continue

            os.makedirs(os.path.dirname(path_to_res), exist_ok=True)
            res_without_aspect = solve_BNB(p, s, t_max, r, time_limit=3600 * 4, verbose=True, 
                                           apply_completion=removed_aspect != "completion", filter_nodes=False, 
                                           lazy_optimization=removed_aspect != "infeasibility")

            with open(path_to_res, "w+") as file:
                json.dump(res_without_aspect, file)


if __name__ == "__main__":
    problem_instances = [problem_instance for problem_instance in map(str, os.listdir(PATH_TO_INSTANCES))]
    problem_instances_and_radii = list(product(problem_instances, RS))
    perform_ablation_study(problem_instances_and_radii)


        
