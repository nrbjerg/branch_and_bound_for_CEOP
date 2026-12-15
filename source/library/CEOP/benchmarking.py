import os 
import json
from library.CEOP.helpers import load_instance, PATH_TO_BNC_RESULTS, PATH_TO_BNB_RESULTS, PATH_TO_INSTANCES, RS, KS, TIME_LIMIT
from tqdm import tqdm
from itertools import product
from library.CEOP.bnb import solve_BNB
import numpy as np

def optimum_already_known(filename_and_extension: str, r: float, k: int) -> bool:
    """Checks if the solution with the current highest t_max for the given pair (r, k), already includes all nodes.
       If the t_max of the current OP instance, has a greater t_max, then we know that its solution also include all nodes"""
    p, s, t_max = load_instance(os.path.join(PATH_TO_INSTANCES, filename_and_extension))
    
    for filename_and_extension_of_res in os.listdir(PATH_TO_BNC_RESULTS):
        t_max_of_res, r_of_res, k_of_res = filename_and_extension_of_res.rstrip(".json").split("_")[-3:]
        if float(t_max_of_res) <= t_max and np.isclose(float(r_of_res), r) and k == int(k_of_res):
            with open(os.path.join(PATH_TO_BNC_RESULTS, filename_and_extension_of_res), "r") as file:
                res = json.load(file)
                if len(res["incumbent"]) == len(p): # Check if a solution already includes all nodes.
                    assert np.isclose(sum(s), res["lb"])
                    return True
                
    return False
    
if __name__ == "__main__":
    print(os.listdir(PATH_TO_INSTANCES))
    FILENAME_AND_EXTENSIONS = sorted(map(str, os.listdir(PATH_TO_INSTANCES)))

    for (filename_and_extension, r) in tqdm(list(reversed(list(product(FILENAME_AND_EXTENSIONS, RS))))):
        filename = os.path.splitext(filename_and_extension)[0] + f"_{r:.1f}" 
        print(filename)
        if filename + ".json" in os.listdir(PATH_TO_BNB_RESULTS):# or optimum_already_known(filename_and_extension, r, k):
            continue

        p, s, t_max = load_instance(os.path.join(PATH_TO_INSTANCES, filename_and_extension))
        res = solve_BNB(p, s, t_max, r, time_limit=4 * 3600, verbose=True)
        with open(os.path.join(PATH_TO_BNB_RESULTS, filename + ".json"), "w+") as file:
            json.dump(res, file)


