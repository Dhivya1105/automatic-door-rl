import numpy as np

states = ['empty', 'person_near', 'person_inside']
actions = ['open', 'close', 'wait']

gamma = 0.9

policy = {s: np.random.choice(actions) for s in states}
value = {s: 0 for s in states}

def reward(state, action):
    if state == 'person_near' and action == 'open':
        return 10
    elif state == 'empty' and action == 'open':
        return -5
    elif state == 'person_inside' and action == 'close':
        return -10
    return 0

def policy_evaluation():
    for _ in range(10):
        for s in states:
            a = policy[s]
            value[s] = reward(s, a) + gamma * value[s]

def policy_improvement():
    stable = True
    for s in states:
        old_action = policy[s]
        best_action = max(actions, key=lambda a: reward(s, a))
        policy[s] = best_action
        if old_action != best_action:
            stable = False
    return stable

while True:
    policy_evaluation()
    if policy_improvement():
        break

print("Optimal Policy:")
for s in states:
    print(s, "→", policy[s])
