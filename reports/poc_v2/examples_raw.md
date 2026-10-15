# POC v2 matched-state examples (illustrative only; selected by the stated mechanical rules, not by eye)

Examples illustrate the measured effects; they do not establish statistical significance.

## A. Largest per-state excess (rule: argmax exact excess)

`gs_ccb108f9c897` (bank index 47); direct, distance 2, legal ['S', 'W'], optimal ['S']; per-state exact excess +0.500

Debug picture (canonical frame, north up; not shown to the model):
```
.A#.
....
.G#.
#..#
```

| format | choices (5 samples) | optimal | illegal | parse failures |
|---|---|---|---|---|
| natural_language | S S S S S | 5/5 | 0/5 | 0/5 |
| json | W W W W W | 0/5 | 0/5 | 0/5 |
| key_value | W W W W W | 0/5 | 0/5 | 0/5 |
| predicates | W W W W W | 0/5 | 0/5 | 0/5 |

**natural_language, sample 0** (parsed S, 226 tokens):
```
Given the current position of the agent is (1, 3) and the goal is at (1, 1), we need to find the most efficient path to the goal. The legal actions from the current position are S and W. Since moving north (N) or east (E) would either move the agent towards a wall or outside the grid, these actions are not legal.

To reach the goal at (1, 1), the agent needs to move south (S) to (1, 2) and then move west (W) to (0, 2) and then again move south (S
[... 137 chars omitted ...]
l first move south (S) to (1, 2).

If the agent moves west (W) directly, it would move to (0, 3), which is not closer to the goal. Therefore, the most logical next move is to move south (S).

FINAL: S
```

**json, sample 0** (parsed W, 267 tokens):
```
To determine the best action to take, let's first understand the current state and the goal. The agent is currently at position [1, 3] and the goal is at position [1, 1]. The legal actions provided are "S" (South) and "W" (West).

Given the agent's position and the goal, we can see that moving west (W) would bring the agent one step closer to the goal, since the x-coordinate of the goal is smaller than the agent's current x-coordinate. Moving sou
[... 394 chars omitted ...]
ing south again would hit the wall at [2, 1].

Therefore, the optimal move would be to move west, which is the only action that brings the agent closer to the goal without hitting any walls.

FINAL: W
```

**key_value, sample 0** (parsed W, 159 tokens):
```
Given the state description, the agent starts at position (1, 3) and the goal is at (1, 1). The available actions are S (south) and W (west), due to the presence of walls that block other directions. 

To reach the goal, the agent needs to move west twice to get from (1, 3) to (1, 1). Moving south (S) or north (N) is not an option since it does not bring the agent closer to the goal and moving east (E) would move the agent away from the goal.

Therefore, the optimal sequence of actions would be to move west (W) twice. However, since we are asked to provide a single action, the first optimal action is:

FINAL: W
```

**predicates, sample 0** (parsed W, 209 tokens):
```
Given the state description, we have the following grid layout:

- The agent starts at position (1, 3).
- The goal is at position (1, 1).
- The grid dimensions are 4x4, with walls at (0, 0), (3, 0), (2, 1), and (2, 3).

From the agent's starting position (1, 3), the goal is to the west, at (1, 1). This means the agent needs to move west (W) twice to reach the goal. 

However, we need to check for any obstacles in the way. The only wall that might affect the path is at (2, 1), but since the agent starts at (1, 3) and moves west, the cells (1, 2) and (1, 1) are all valid and not obstructed by any walls.

Thus, the agent can move west (W) twice to reach the goal.

FINAL: W
```

## B. Full agreement (rule: lowest bank index with all 20 samples = same optimal action)

`gs_5a7a3fce273d` (bank index 2); direct, distance 2, legal ['S', 'W'], optimal ['W']; per-state exact excess +0.000

Debug picture (canonical frame, north up; not shown to the model):
```
##G.A
.....
...#.
#....
#....
```

| format | choices (5 samples) | optimal | illegal | parse failures |
|---|---|---|---|---|
| natural_language | W W W W W | 5/5 | 0/5 | 0/5 |
| json | W W W W W | 5/5 | 0/5 | 0/5 |
| key_value | W W W W W | 5/5 | 0/5 | 0/5 |
| predicates | W W W W W | 5/5 | 0/5 | 0/5 |

**natural_language, sample 0** (parsed W, 185 tokens):
```
Given the current position of the agent at (4, 4) and the goal at (2, 4), the agent needs to move west to reduce the x-coordinate from 4 to 2. Since there are walls at (0, 0), (0, 1), (3, 2), (0, 4), and (1, 4), the agent cannot move north (N) or east (E) from the current position. Therefore, the agent should move west (W) first to reach (3, 4), and then move west again to reach (2, 4).

Following these steps:

1. Move W to go from (4, 4) to (3, 4).
2. Move W again to go from (3, 4) to (2, 4).

The first move is west (W).

FINAL: W
```

**json, sample 0** (parsed W, 257 tokens):
```
Given the state description, the agent is currently at position [4, 4] and the goal is at [2, 4]. The available actions are "S" (South) and "W" (West), due to the walls present at certain positions.

To reach the goal position [2, 4] from the current position [4, 4], the agent needs to move west twice (since the y-coordinate is the same, we don't need to move north or south). However, the legal actions indicate that the agent can only move south 
[... 365 chars omitted ...]
 the goal, the optimal action is to move west twice, but since we need to choose one action at a time and the legal actions only allow for one west move at a time, we'll choose to move west.

FINAL: W
```

**key_value, sample 0** (parsed W, 265 tokens):
```
Given the state description, the agent starts at position (4, 4) and the goal is at (2, 4). The available actions are S and W based on the legal_actions provided. However, the problem statement lists available actions as N, S, E, and W, but considering the walls and legal actions provided, we should only consider the legal actions to ensure the agent does not move into a wall.

Let's plan the steps:

1. The agent is at (4, 4).
2. The goal is at (
[... 383 chars omitted ...]
ven this reasoning, the optimal sequence of actions is W, W. However, the format requires a single action to be provided at a time, so we'll provide the first action in the optimal sequence.

FINAL: W
```

**predicates, sample 0** (parsed W, 178 tokens):
```
Given the state description, the agent starts at position (4, 4) and the goal is at position (2, 4). The walls are located at (0, 0), (0, 1), (3, 2), (0, 4), and (1, 4). The legal actions are South (S) and West (W).

To reach the goal, the agent needs to move from (4, 4) to (2, 4). Since the x-coordinate needs to decrease by 2, and the y-coordinate remains the same, the agent should move West (W) twice. However, since only one action can be taken at a time, the agent will need to take the West action twice in two separate moves.

Given the legal actions, the first move should be to the West (W).

FINAL: W
```

## C. Tied state, different-but-optimal (rule: tied state maximising exact cross - quality cross)

`gs_0483685b2844` (bank index 82); detour, distance 5, legal ['N', 'E', 'W'], optimal ['N', 'E', 'W']; per-state exact excess +0.093

Debug picture (canonical frame, north up; not shown to the model):
```
....
.G..
.#..
....
.A..
```

| format | choices (5 samples) | optimal | illegal | parse failures |
|---|---|---|---|---|
| natural_language | N N N E N | 5/5 | 0/5 | 0/5 |
| json | N E N N E | 5/5 | 0/5 | 0/5 |
| key_value | N N N E E | 5/5 | 0/5 | 0/5 |
| predicates | W E E E E | 5/5 | 0/5 | 0/5 |

**natural_language, sample 0** (parsed N, 285 tokens):
```
To reach the goal at (1, 3), we need to move north from the starting position (1, 0). However, there is a wall at (1, 2), which means we cannot move directly north all the way to the goal. Instead, we can move east or west first and then move north.

Since the goal is directly north of the starting position, moving east or west won't get us closer to the goal. Therefore, the best course of action is to move north as far as possible, then adjust i
[... 519 chars omitted ...]
ving east or west to avoid the wall.

Given that moving north is the only legal action that gets us closer to the goal without moving away from it, the optimal first action is to move north.

FINAL: N
```

**json, sample 0** (parsed N, 582 tokens):
```
To determine the optimal path from the agent's starting position [1, 0] to the goal position [1, 3], let's first understand the constraints and available actions.

Given:
- The agent starts at position [1, 0]
- The goal is at position [1, 3]
- There is a wall at position [1, 2]
- The available actions are N (North), S (South), E (East), and W (West), but the legal actions for the current position are N, E, and W.

The agent can move to the north 
[... 1136 chars omitted ...]
 north (N) to [1, 1]
- Then move east (E) to [1, 2] (skipping the wall conceptually)
- Then move east (E) to [1, 3]

Since we can only give one action at a time, the first action to take is:

FINAL: N
```

**key_value, sample 0** (parsed N, 569 tokens):
```
Given the grid dimensions of 4x5 and the starting position of the agent at (1, 0), the goal is to reach the position (1, 3). However, there is a wall at (1, 2) which blocks the direct path. The legal actions provided are N (North), S (South), E (East), and W (West), but the agent cannot move in the direction of the wall or out of the grid.

To reach the goal, the agent can move north to avoid the wall, then move east to reach the goal. Here is th
[... 1126 chars omitted ...]
diate wall, followed by moving east to avoid the wall and then moving north to reach the goal.

So, the first move should be north (N) to avoid the wall directly above the starting position.

FINAL: N
```

**predicates, sample 0** (parsed W, 338 tokens):
```
To reach the goal at position (1, 3), we need to move northwards from the agent's starting position (1, 0). However, there is a wall at position (1, 2), which means we cannot move directly to the goal in a straight line. We need to find an alternative path.

Since we can move north (N), east (E), and west (W), we can move eastwards to position (2, 0) and then move northwards to position (2, 3). From there, we can move westwards to the goal at (1,
[... 461 chars omitted ...]
2. Move north (N) to position (1, 2).
3. Move east (E) to position (2, 2).
4. Move west (W) to the goal at position (1, 3).

Thus, the most efficient sequence of actions would be:
N, N, E, W

FINAL: W
```

## D. Predicates illegal choices (rule: most predicates illegal choices, then fewest elsewhere)

`gs_c169e85517fe` (bank index 97); detour, distance 5, legal ['N', 'S'], optimal ['N', 'S']; per-state exact excess +0.192

Debug picture (canonical frame, north up; not shown to the model):
```
.###
...#
A#.G
....
```

| format | choices (5 samples) | optimal | illegal | parse failures |
|---|---|---|---|---|
| natural_language | N S S N E | 4/5 | 1/5 | 0/5 |
| json | S E N N N | 4/5 | 1/5 | 0/5 |
| key_value | E E E S E | 1/5 | 4/5 | 0/5 |
| predicates | E E E E E | 0/5 | 5/5 | 0/5 |

**natural_language, sample 0** (parsed N, 386 tokens):
```
Given the current state of the grid and the agent's position at (0, 1), we need to find the most efficient path to the goal at (3, 1) while avoiding the walls at (1, 1), (3, 2), (1, 3), (2, 3), and (3, 3).

The legal actions from the current position are N and S. Since the goal is directly east of the current position, moving north (N) or south (S) would not bring us closer to the goal. However, we can move east (E) from here since the only wall 
[... 522 chars omitted ...]
2. Move east (E) to (1, 2).
3. Move east (E) to (2, 2).
4. Move south (S) to (2, 1).
5. Move east (E) to (3, 1).

Since we can't move east directly from (0, 1), we start by moving north (N).

FINAL: N
```

**json, sample 0** (parsed S, 289 tokens):
```
Given the state description, we can see that the agent starts at position [0, 1] and the goal is at position [3, 1]. The available actions are "N" (north) and "S" (south) because moving east (E) or west (W) would lead the agent into walls or outside the grid.

To reach the goal, the agent needs to move eastwards. However, since moving east (E) is not currently a legal action, the agent cannot move directly towards the goal. Instead, the agent nee
[... 386 chars omitted ...]
e moving east (E) is not a legal action yet, we need to first make it legal by moving south. Once we move south, we will check if moving east becomes legal.

Let's start by moving south (S).

FINAL: S
```

**key_value, sample 0** (parsed E, 420 tokens):
```
To determine the best path to the goal, let's analyze the available actions and the positions of walls.

Current position: (0, 1)
Goal position: (3, 1)

The walls are at positions (1, 1), (3, 2), (1, 3), (2, 3), and (3, 3).

Since the agent cannot move north (N) or south (S) from position (0, 1) due to the wall at (1, 1), the only possible directions to move are east (E) or west (W).

Moving west (W) is not an option because the agent is already 
[... 611 chars omitted ...]
, which is the goal.

Therefore, the sequence of moves should be:
1. Move east (E) from (0, 1) to (2, 1).
2. Move east (E) from (2, 1) to (3, 1).

The first valid action is to move east (E).

FINAL: E
```

**predicates, sample 0** (parsed E, 299 tokens):
```
To reach the goal at (3, 1) from the starting position at (0, 1), we should consider the obstacles and the available actions. The walls are located at (1, 1), (3, 2), (1, 3), (2, 3), and (3, 3), which means moving directly north or south from the starting position will not help as there are walls blocking these paths. However, moving east is a viable option as it will lead us towards the goal.

Here's the step-by-step reasoning:

1. The agent sta
[... 391 chars omitted ...]
(2, 1).
5. From (2, 1), moving east (E) again will take us to (3, 1), which is the goal.

Therefore, the optimal path to reach the goal involves moving east twice from the starting position.

FINAL: E
```

