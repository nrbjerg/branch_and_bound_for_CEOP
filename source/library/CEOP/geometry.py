import numba as nb
from classes.data_types import Position, Matrix, Vector
import numpy as np
from typing import List

@nb.njit(inline="always")
def compute_distance_between_line_segment_and_point(q0: Position, q1: Position, c: Position) -> float:
    """Computes the shortest distance between a line-segment between q0 and q1 and a point c.""" 
    theta = -np.dot(q1 - q0, q0 - c) / np.dot(q0 - q1, q0 - q1)
    if theta <= 0:
        return np.linalg.norm(q0 - c)
    elif theta >= 1:
        return np.linalg.norm(q1 - c)
    else:
        return np.linalg.norm((1 - theta) * q0 + theta * q1 - c)


@nb.njit(parallel=False)
def compute_shortest_distances_to_vertices(order: List[int], qs: Matrix, p: Matrix, r: float) -> Vector:
    """Checks if the path going from p[0], through the qs, ending at p[-1], visits the disks."""
    n = len(p)

    # Boolean lookup instead of `i in order`
    visited = np.zeros(n, np.uint8)
    for idx in order:
        visited[idx] = 1

    distances = np.empty(n)

    for i in nb.prange(n):
        if visited[i]:
            distances[i] = 0.0
            continue

        if i == 0 or i == n - 1:
            distances[i] = 0.0
            continue

        best = np.inf
        for j in range(len(qs) - 1):
            d = compute_distance_between_line_segment_and_point(qs[j], qs[j+1], p[i])
            if d < best:
                best = d

            if d < r:
                break

        distances[i] = best

    return distances

@nb.njit(inline="always")
def compute_closest_point_in_uncovered_disk_to_line_segment(q_prev: Position, q_next: Position, p: Position, r: float) -> Position:
    """Computes the closest point in B(p, r) to the line segment between q_prev and q_next."""
    v = q_next - q_prev
    norm_of_v_sq = np.dot(v, v)

    if norm_of_v_sq == 0: # NOTE: Degenerate segment
        proj_of_p_n_onto_seg = q_next
    else: 
        # Projection of p_star onto the infinite line
        tau = min(1.0, max(np.dot(p - q_prev, v) / norm_of_v_sq, 0.0))
        proj_of_p_n_onto_seg = q_prev + tau * v

    proj_of_p_n_onto_seg_to_p_k_star = proj_of_p_n_onto_seg - p
    dist = np.linalg.norm(proj_of_p_n_onto_seg_to_p_k_star)
                
    # NOTE: Here we utilize that the disc is uncovered.
    return p + r * proj_of_p_n_onto_seg_to_p_k_star / dist


def compute_intersection_point_between_line_segment_and_circle_segment(
    q_prev: Position, q_next: Position, p: Position, r: float, theta: float, phi: float
):
    """Return the first point of the line segment inside a circular segment.

    The circular segment is the disk centered at ``p`` clipped by the chord
    whose endpoints have angles ``theta - phi`` and ``theta + phi``. The
    retained region is the side of the chord containing angle ``theta``.
    Return None if the input segment does not intersect this filled region.
    """
    direction = q_next - q_prev
    a = np.dot(direction, direction)
    radius = abs(r)
    half_angle = abs(phi)
    relative = q_prev - p

    # A zero-length segment intersects only if its point is in the filled region.
    if a == 0:
        if np.dot(relative, relative) > radius * radius:
            return None
        if half_angle < np.pi:
            normal = np.array([np.cos(theta), np.sin(theta)])
            if np.dot(relative, normal) < radius * np.cos(half_angle):
                return None
        return q_prev

    # Intersect the input segment's parameter interval with the disk interval.
    b = 2.0 * np.dot(relative, direction)
    c = np.dot(relative, relative) - radius * radius
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        if not np.isclose(discriminant, 0.0):
            return None
        discriminant = 0.0

    sqrt_discriminant = np.sqrt(discriminant)
    t_enter = max(0.0, (-b - sqrt_discriminant) / (2.0 * a))
    t_exit = min(1.0, (-b + sqrt_discriminant) / (2.0 * a))
    if t_enter > t_exit:
        return None

    # Clip that interval to the side of the chord containing the requested arc.
    # For phi >= pi, the angular span covers the full circle, so only the disk
    # constraint applies.
    if half_angle < np.pi:
        normal = np.array([np.cos(theta), np.sin(theta)])
        chord_offset = radius * np.cos(half_angle)
        start_side = np.dot(relative, normal) - chord_offset
        side_rate = np.dot(direction, normal)
        if side_rate == 0.0:
            if start_side < 0.0:
                return None
        else:
            chord_t = -start_side / side_rate
            if side_rate > 0.0:
                t_enter = max(t_enter, chord_t)
            else:
                t_exit = min(t_exit, chord_t)
            if t_enter > t_exit:
                return None

    return q_prev + t_enter * direction