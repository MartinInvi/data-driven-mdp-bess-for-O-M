"""Upward-monotone policy reporting for the IMPERIAL weekly MDP."""

import numpy as np

from data_driven_mdp_bess.mdp import evaluate_policy


def best_upward_monotone_policy(p, reward, gamma, global_policy):
    """Find an upward-monotone policy with a final replacement region.

    Operating DoD indices cannot fall as damage rises. At each policy
    improvement step, a dynamic program finds the best feasible nondecreasing
    action sequence for every replacement threshold, and exact policy
    evaluation selects among the resulting candidates.
    """
    p = np.asarray(p, dtype=float)
    reward = np.asarray(reward, dtype=float)
    global_policy = np.asarray(global_policy, dtype=int)
    n_states = len(global_policy)
    replacement = p.shape[1] - 1
    if global_policy.shape != (n_states,):
        raise ValueError("Global policy has the wrong number of states")

    feasible = (np.isfinite(reward) & np.isfinite(p).all(axis=2))
    safe_p = np.where(feasible[:, :, None], p, 0.0)
    best = np.full(n_states, replacement, dtype=int)
    best_value = float(evaluate_policy(p, reward, best, gamma)[0])
    reference_policy = np.asarray(global_policy, dtype=int)

    # Seed policy improvement with feasible constant-DoD staircases. This is
    # essential when the free optimum zigzags and isotonic pooling lands on an
    # action that has no empirical transition support at some states.
    for action in range(replacement):
        supported = feasible[:, action]
        missing = np.flatnonzero(~supported)
        cutoff = int(missing[0]) if len(missing) else n_states - 1
        if cutoff == 0:
            continue
        candidate = np.full(n_states, replacement, dtype=int)
        candidate[:cutoff] = action
        value = float(evaluate_policy(p, reward, candidate, gamma)[0])
        if value > best_value:
            best, best_value = candidate, value

    # Keep the global solution when it already satisfies the requested shape.
    sold = np.flatnonzero(reference_policy == replacement)
    free_stop = int(sold[0]) if len(sold) else n_states
    if (np.all(np.diff(reference_policy[:free_stop]) >= 0) and
            np.all(reference_policy[free_stop:] == replacement) and
            np.all(feasible[np.arange(n_states), reference_policy])):
        return reference_policy.copy()

    reference = evaluate_policy(p, reward, best, gamma)

    for _ in range(20):
        continuation = gamma * np.einsum("iaj,j->ia", safe_p, reference)
        q_value = np.where(feasible, reward + continuation, -np.inf)
        improved, improved_value = best, best_value

        # The EOL state must be replaced. Each candidate has a single final
        # replacement cutoff; the operating DoD sequence before it is sorted.
        for replace_from in range(1, n_states):
            scores = np.full((replace_from, replacement), -np.inf)
            next_action = np.full((replace_from, replacement), -1, dtype=int)
            scores[-1] = q_value[replace_from - 1, :replacement]

            for state in range(replace_from - 2, -1, -1):
                # Action at the next, more damaged state must be >= this one.
                suffix = np.maximum.accumulate(scores[state + 1, ::-1])[::-1]
                best_next = np.empty(replacement, dtype=int)
                for action in range(replacement):
                    allowed = np.arange(action, replacement)
                    if not len(allowed):
                        continue
                    offset = int(np.argmax(scores[state + 1, allowed]))
                    best_next[action] = int(allowed[offset])
                next_action[state] = best_next
                scores[state] = q_value[state, :replacement] + suffix

            if not np.isfinite(scores[0]).any():
                continue
            first_action = int(np.argmax(scores[0]))
            candidate = np.full(n_states, replacement, dtype=int)
            candidate[0] = first_action
            for state in range(replace_from - 1):
                candidate[state + 1] = next_action[state, candidate[state]]
            value = float(evaluate_policy(p, reward, candidate, gamma)[0])
            if value > improved_value + 1e-9:
                improved, improved_value = candidate, value

        if improved_value <= best_value + 1e-9:
            break
        best, best_value = improved, improved_value
        reference = evaluate_policy(p, reward, best, gamma)
    return best
