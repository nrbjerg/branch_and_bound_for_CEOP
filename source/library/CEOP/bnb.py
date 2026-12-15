from __future__ import annotations
from library.CEOP.CE_path_TSP import solve_CE_path_TSP_under_ordering
from library.CEOP.geometry import compute_distance_between_line_segment_and_point, compute_shortest_distances_to_vertices, compute_closest_point_in_uncovered_disk_to_line_segment
from typing import Optional, Tuple, List, Set
from classes.data_types import Matrix, Vector
import heapq
from itertools import product, chain
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np
from library.CEOP.helpers import PATH_TO_INSTANCES, load_instance
import os 
from functools import lru_cache
from copy import deepcopy
from time import perf_counter
from scipy.spatial import distance_matrix
from library.CEOP.helpers import plot_solution
import gurobipy as gp
from gurobipy import GRB

def solve_BNB(p: Matrix, s: Vector, t_max: float, r: float, time_limit: Optional[float] = None, verbose: bool = False, filter_nodes: bool = True, apply_completion: bool = True, lazy_optimization: bool = True, heuristic: bool = True) -> Dict[str, Any]:
    """Solves the CEOP using an BNB approach similar to the one employed by 'A Branch-and-Bound Algorithm for the Close-Enough Traveling Salesman Problem' by Coutinho, Subramanian, Nascimento and Pessoa"""
    start_time = perf_counter()
    N = len(p)

    @lru_cache(maxsize=(N - 1) * (N - 2) * (N - 1))
    def lower_distance_bound(n_prime: int, n: int, n_star: int) -> float:
        """Computes a lower bound of the distance from the disk around n_prime, through the disk of n to the disk of n_star."""
        if n_prime != 0 and n_star != N - 1 and n_prime > n_star: # NOTE: Exploit symmetry
            return lower_distance_bound(n_star, n, n_prime)

        if n_prime == 0 and n_star == N - 1:
            return solve_CE_path_TSP_under_ordering(p[[n_prime, n, n_star]], r)[0]

        elif n_prime == 0: # NOTE: Penultimate and last waypoints are free.
            model = gp.Model()
            q = model.addVars(range(1, 3), 2, lb=-GRB.INFINITY, name="q")
            t = model.addVars(2, lb=0, name="t")
            
            model.setObjective(gp.quicksum(t[i] for i in range(2)), GRB.MINIMIZE)
            
            model.addQConstr((q[1,0] - p[0,0])*(q[1,0] - p[0,0]) + (q[1,1] - p[0,1])*(q[1,1] - p[0,1]) <= t[0]*t[0])
            model.addQConstr((q[1,0] - q[2,0])*(q[1,0] - q[2,0]) + (q[1,1] - q[2,1])*(q[1,1] - q[2,1]) <= t[1]*t[1])
            
            model.addQConstr((q[1, 0] - p[n, 0]) * (q[1, 0] - p[n, 0]) + (q[1, 1] - p[n, 1]) * (q[1, 1] - p[n, 1]) <= r**2)
            model.addQConstr((q[2, 0] - p[n_star, 0]) * (q[2, 0] - p[n_star, 0]) + (q[2, 1] - p[n_star, 1]) * (q[2, 1] - p[n_star, 1]) <= r**2)

        elif n_star == N - 1: # NOTE: First and penultimate waypoints are free.
            model = gp.Model()
            q = model.addVars(2, 2, lb=-GRB.INFINITY, name="q")
            t = model.addVars(2, lb=0, name="t")
            
            model.setObjective(gp.quicksum(t[i] for i in range(2)), GRB.MINIMIZE)
            
            model.addQConstr((q[1,0] - q[0, 0])*(q[1,0] - q[0, 0]) + (q[1,1] - q[0,1])*(q[1,1] - q[0,1]) <= t[0]*t[0])
            model.addQConstr((q[1,0] - p[-1,0])*(q[1,0] - p[-1,0]) + (q[1,1] - p[-1,1])*(q[1,1] - p[-1,1]) <= t[1]*t[1])

            model.addQConstr((q[0, 0] - p[n_prime, 0]) * (q[0, 0] - p[n_prime, 0]) + (q[0, 1] - p[n_prime, 1]) * (q[0, 1] - p[n_prime, 1]) <= r**2)
            model.addQConstr((q[1, 0] - p[n, 0]) * (q[1, 0] - p[n, 0]) + (q[1, 1] - p[n, 1]) * (q[1, 1] - p[n, 1]) <= r**2)

        else: # NOTE: All waypoints are free.
            model = gp.Model()
            q = model.addVars(3, 2, lb=-GRB.INFINITY, name="q")
            t = model.addVars(2, lb=0, name="t")
            
            model.setObjective(gp.quicksum(t[i] for i in range(2)), GRB.MINIMIZE)
            model.addQConstr((q[1,0] - q[0, 0])*(q[1,0] - q[0, 0]) + (q[1,1] - q[0,1])*(q[1,1] - q[0,1]) <= t[0]*t[0])
            model.addQConstr((q[1,0] - q[2,0])*(q[1,0] - q[2,0]) + (q[1,1] - q[2,1])*(q[1,1] - q[2,1]) <= t[1]*t[1])

            model.addQConstr((q[0, 0] - p[n_prime, 0]) * (q[0, 0] - p[n_prime, 0]) + (q[0, 1] - p[n_prime, 1]) * (q[0, 1] - p[n_prime, 1]) <= r**2)
            model.addQConstr((q[1, 0] - p[n, 0]) * (q[1, 0] - p[n, 0]) + (q[1, 1] - p[n, 1]) * (q[1, 1] - p[n, 1]) <= r**2)
            model.addQConstr((q[2, 0] - p[n_star, 0]) * (q[2, 0] - p[n_star, 0]) + (q[2, 1] - p[n_star, 1]) * (q[2, 1] - p[n_star, 1]) <= r**2)
            
        model.setParam("OutputFlag", 0)
        model.optimize()
        return model.ObjVal

    # NOTE: Shortest distance matrix, as the longest distance between two disks B(p[n], r) 
    #       and B(p[n'], r) is ||p[n] - p[n']|| - 2r we need to update it accordingly.
    @lru_cache((N - 1) * (N - 2) * (N - 1))
    def minimum_increase_in_distance_bound(n_prime: int, n: int, n_star: int) -> float:
        return max(0, lower_distance_bound(n_prime, n, n_star) - longest_distances[n_prime, n_star])

    # NOTE: Longest distance matrix, as the longest distance between two disks B(p[n], r) 
    #       and B(p[n'], r) is ||p[n] - p[n']|| + 2r we need to update it accordingly.
    longest_distances = distance_matrix(p, p)
    longest_distances[1:-1, 1:-1] += 2*r
    longest_distances[0, 1:-1] += r;  longest_distances[1:-1, 0] += r
    longest_distances[-1, 1:-1] += r; longest_distances[1:-1, -1] += r

    t = distance_matrix(p, p)

    # NOTE: Setup before the actual algorithm
    @dataclass(order=True)
    class Node:
        """Models a single node in the branch and bound search tree."""
        z: Tuple[float, float] = field(init=False)
        ub: float = field(init=False, compare=False)
        obj: float = field(init=False, compare=False)
        k: List[int] = field(compare=False) 
        q: Matrix = field(compare=False)
        length: float = field(compare=False)
        candidates: Set[int] = field(compare=False) # Candidates which have not yet been branched on 
        uncovered_candidates: List[int] = field(init=False, compare=False) # Uncovered candidates
        distances_from_curve_to_points: Vector = field(init=False, compare=False) # Distances to nodes from the curve induced by q

        def __post_init__(self):
            """Simply calls compute_upper_bound after initialization."""
            #self.distances = [np.linalg.norm(self.q[l] - self.q[l + 1]) for l in range(self.L - 1)]
            self.recompute_candidates_and_uncovered_candidates()
            self.recompute_compute_upper_bound_and_obj()

        def recompute_compute_upper_bound_and_obj(self):
            """Computes an upper bound for the score associated with the partial solution in the node."""
            # Compute the score i.e. the objective
            self.obj = sum(s[self.k]) + sum(s[n] for n in self.candidates if self.distances_from_curve_to_points[n] <= r) if apply_completion else sum(s[self.k])

            self.ub = self.compute_ignorant_upper_bound()
            self.z = (-self.ub, -self.obj / self.length)
            
        def compute_ignorant_upper_bound(self) -> float:
            """Assumes that every candidate can be included into the route."""
            return sum(s[self.k]) + sum(s[n] for n in self.candidates)

        def recompute_candidates_and_uncovered_candidates(self, k_star: Optional[int] = None):
            """Computes which candidates are uncovered."""
            # Update candidates based on conflicting nodes
            if not (k_star is None) and filter_nodes:
                filtered_candidates = set()
                remaining_distance_budget = t_max - self.length
                for n in self.candidates:#.difference(conflicting_nodes[k_star][-1]):
                    for n_prime, n_star in zip(self.k[:-1], self.k[1:]):
                        if minimum_increase_in_distance_bound(n_prime, n, n_star) <= remaining_distance_budget:
                            filtered_candidates.add(n)
                            break
                        
                self.candidates = filtered_candidates

            # Figure out what candidates are uncovered.
            self.distances_from_curve_to_points = compute_shortest_distances_to_vertices(self.k, self.q, p, r)
            if apply_completion:
                self.uncovered_candidates = [n for n in self.candidates if self.distances_from_curve_to_points[n] > r]
            else:
                self.uncovered_candidates = list(self.candidates)

        @property
        def L(self) -> int:
            """The number of pairs in the associated partial solution."""
            return len(self.k)

        def clone(self) -> Node:
            """Simply clones the node in order to generate child nodes in the search tree."""
            child = Node.__new__(Node)

            # Core state
            child.k = self.k[:]
            child.q = self.q[:]
            child.length = self.length
            child.candidates = deepcopy(self.candidates.copy())

            return child

    # Setup the root node:
    root = Node(k=[0, N - 1], q=p[[0, -1]], length=np.linalg.norm(p[0] - p[-1]), candidates=set(range(1, N - 1)))
    open_nodes = [root]
    heapq.heapify(open_nodes)

    # Perform actual search:
    lb = root.obj 
    partial_incumbent = (root.k, root.q) 
    node_count = 0
    bounds = (lb, root.ub)
    while len(open_nodes) != 0 and (time_limit is None or perf_counter() - start_time < time_limit):
        parent: Node = heapq.heappop(open_nodes)
        parent_ub = parent.ub
        node_count += 1

        # NOTE: prune based on bounds 
        if parent_ub <= lb: 
            node_count += len(open_nodes)
            bounds = (lb, lb) # We have proved optimality
            break

        # NOTE: Attempt to branch on the hardest node geometrically.

        k_star = max(parent.uncovered_candidates, key=lambda n: parent.distances_from_curve_to_points[n])# if len(conflicting_nodes[n][-1]) == 0 else len(conflicting_nodes[n][-1]) * t_max)
        parent.candidates.remove(k_star)
        parent.uncovered_candidates.remove(k_star)

        # Include the vertex at all of the indices along the route of the parent and also simply remove it from the parents candidate pool.
        remaining = t_max - parent.length
        for l in reversed(range(parent.L)):
            child = parent.clone() if l != 0 else parent
            if l != 0: # NOTE: l == 0 corresponds to the case where no insertion is made.
                if lazy_optimization and minimum_increase_in_distance_bound(parent.k[l - 1], k_star, parent.k[l]) > remaining:
                    continue

                child.k.insert(l, k_star)

                # NOTE: Actually do the optimization / insertion only if needed.
                if heuristic:
                    new_q = compute_closest_point_in_uncovered_disk_to_line_segment(parent.q[l - 1], parent.q[l], p[k_star], r)
                
                    child.length, child.q = solve_CE_path_TSP_under_ordering(p[child.k], r)
                    if child.length > t_max:
                        continue
               
                else:
                    child.length, child.q = solve_CE_path_TSP_under_ordering(p[child.k], r)
                    if child.length > t_max:
                        continue

                # Update the child accordingly since k_star was inserted
                child.recompute_candidates_and_uncovered_candidates(k_star=k_star)

            # Recompute upper bounds and obj, since k_star was either disregarded or inserted.
            child.recompute_compute_upper_bound_and_obj()
            
            if lb < child.obj:
                lb = child.obj
                partial_incumbent = (child.k[:], child.q[:])

            if (apply_completion and len(child.uncovered_candidates) != 0 and child.ub > lb) or (not apply_completion and len(child.candidates) != 0 and child.ub > lb):
                heapq.heappush(open_nodes, child)

        if lb > bounds[0] or parent_ub < bounds[1]:
            bounds = (lb, parent_ub)
            if verbose:
                print(f"Time: {perf_counter() - start_time:.2f}s, LB: {lb:.1f}, UB: {parent_ub:.1f}, Number of nodes: {node_count}")
    else:
        if len(open_nodes) == 0: # NOTE: If the loop terminated because there was no open nodes, we have proved optimality. 
            bounds = (bounds[0], bounds[0])  
    
    # Extract actual solution from the partial_incumbent
    k = partial_incumbent[0] 
    q = partial_incumbent[1]
    insertion_indices_and_minimum_distances = {n: None for n in range(N) if n not in k}
    for l in range(1, len(k)):
        for n in insertion_indices_and_minimum_distances.keys():
            d = compute_distance_between_line_segment_and_point(q[l - 1], q[l], p[n]) 
            if insertion_indices_and_minimum_distances[n] is None or d < insertion_indices_and_minimum_distances[n][1]:
                insertion_indices_and_minimum_distances[n] = (l, d)

    # Extract places in which n can be inserted
    vertex_insertion_map = defaultdict(list) 
    for n, (l, d) in insertion_indices_and_minimum_distances.items():
        if d <= r:
            vertex_insertion_map[l].append(n)
    
    # Do the actual insertion
    for l in sorted(vertex_insertion_map.keys(), reverse=True):
        vertices = sorted(vertex_insertion_map[l], key=lambda n: -np.dot(q[l] - q[l - 1], q[l] - p[n]) / np.dot(q[l - 1] - q[l], q[l - 1] - q[l]))
        k = k[:l] + vertices + k[l:]

    q = solve_CE_path_TSP_under_ordering(p[k], r)[1]

    return {"lb": float(lb), "ub": float(bounds[1]), "incumbent": list(map(lambda pair: (pair[0], pair[1].tolist()), zip(k, q))), "total_runtime": perf_counter() - start_time, "node_count": node_count}

def run_preliminary_experiments():
    op_instance_ids = ["tsiligirides_problem_1_budget_46", "tsiligirides_problem_1_budget_25", "tsiligirides_problem_3_budget_110"]#, "set_64_1_30"]
    rs = [0.5]

    for r, op_instance_id in product(rs, op_instance_ids):
        path = os.path.join(PATH_TO_INSTANCES, f"{op_instance_id}.txt")
        p, s, t_max = load_instance(path)

        res = solve_BNB(p, s, t_max, r, time_limit=None)

        print(f"\t#    + Set {op_instance_id.split("_")[2]} T_max={t_max:g}, {r=}: LB: {res["lb"]:.1f}, runtime: {res["total_runtime"]:.1f}s, #nodes={res["node_count"]}")
        
if __name__ == "__main__":
    #import cProfile
    #cProfile.run("run_preliminary_experiments()", sort="cumtime")
    run_preliminary_experiments()

    #p = np.array([
        #[-0.75, -0.95],
        #[-1.9, 0.8],
        #[-1.8, -0.1],
        #[-1.2, -0.6],
        #[-1.1,  0.7],
        #[-0.7,  0.9],
        #[-0.3,  0.3],
        #[0.4,  -0.4],
        #[0.9, 0.8],
        #[1.2, -0.3],
        #[1.5, 0.4],
        #[1.7, 0.9],
        #[1.9, -0.5],
        #[0.9, 0.6],
    #])

    #op_instance_id = "tsiligirides_problem_1_budget_10"
    #r = 1.0
    #path = os.path.join(PATH_TO_INSTANCES, f"{op_instance_id}.txt")
    #p, s, t_max = load_instance(path)

    #res = solve_BNB(p, s, t_max, r, time_limit=300) #verbose=True)

    #print(f"\t#    + Set {op_instance_id.split("_")[2]} T_max={t_max:g}, {r=}: LB: {res["lb"]:.1f}, UB: {res["ub"]:.1f}, runtime: {res["total_runtime"]:.1f}s, #nodes={res["node_count"]}")
    #incumbent = res["incumbent"]

    #gamma = np.array([q for (_, q) in incumbent])
    #print(f"length: {sum(np.linalg.norm(gamma[i] - gamma[i + 1]) for i in range(len(gamma) - 1))}")
    #plot_solution(p, s, r, gamma)
    # Runtime logs:

    #    V0.0.1 (baseline more or less ported directly from the CETSP paper.)
    #    + Set 1 T_max=46, r=0.5: LB: 210.0, runtime: 22.3s, #nodes=6397
    #    + Set 1 T_max=25, r=0.5: LB: 110.0, runtime: 2.0s, #nodes=1357
    #    + Set 3 T_max=110, r=0.5: LB: 800.0, runtime: 1.3s, #nodes=142

    #   V0.0.6 (conflict graph, SDR tie-breaker, lazy SOCP evaluation)
    #    + Set 1 T_max=46, r=0.5: LB: 210.0, runtime: 17.6s, #nodes=5922
    #    + Set 1 T_max=25, r=0.5: LB: 100.0, runtime: 1.7s, #nodes=28
    #    + Set 3 T_max=110, r=0.5: LB: 800.0, runtime: 0.4s, #nodes=104

    #   V0.0.8 (High fidelity minimum insertion costs, removed conflict graph.)
    #    + Set 1 T_max=46, r=0.5: LB: 210.0, runtime: 14.4s, #nodes=2670
    #    + Set 1 T_max=25, r=0.5: LB: 110.0, runtime: 1.6s, #nodes=459
    #    + Set 3 T_max=110, r=0.5: LB: 800.0, runtime: 0.5s, #nodes=18

    #   V0.0.9 (Minimum insertion cost screening before insertion.)
    #    + Set 1 T_max=46, r=0.5: LB: 210.0, runtime: 6.0s, #nodes=2634
    #    + Set 1 T_max=25, r=0.5: LB: 110.0, runtime: 1.0s, #nodes=466
    #    + Set 3 T_max=110, r=0.5: LB: 800.0, runtime: 0.5s, #nodes=18

    #   Final version
    #    + Set 1 T_max=46, r=0.5: LB: 210.0, runtime: 6.2s, #nodes=5149
    #    + Set 1 T_max=25, r=0.5: LB: 110.0, runtime: 1.0s, #nodes=815
    #    + Set 3 T_max=110, r=0.5: LB: 800.0, runtime: 0.5s, #nodes=153