# Seeded pillar walls

Each run gets a shared seven-floor tower. The [generator](../physics/src/garage.cpp)
enumerates pillar pairs 7–32 m apart and ranks them using a separate pseudorandom
stream per floor. It alternates diagonal and straight candidates up to six links,
skipping blocked pairs. Links stay inside the ramp dividers, away from the launch
lane, and have extra clearance around unrelated columns and previously placed walls.
Roof posts next to planters use a shorter end margin. The same oriented boxes drive
the mesh, car collisions, observation rays and pickup placement. They count as low
barriers. Only the original pillars give clip bonuses.

Game reset and course selection roll a new layout. Ramp crossings keep the current
one. Training uses a single tower per invocation, shared by all environments and
evaluation. Vary the seed between invocations to test other layouts. The classic
tower remains available to repeat existing benchmarks and via `--classic-layout`.
The trainer writes each segment as `[x1,y1,x2,y2]` under `floors[].links` in JSONL
metadata. Older logs have no links and render as before.

## Collision cost

At `39eef18`, the Metal path used a fixed list of 512 grid references per floor.
A long diagonal box can span many cells even though it is only one obstacle.
Discarding an overflowing grid also disabled pillar queries. The new broad phase
builds four conservative one-metre bounds tables per floor, each with one bit per
obstacle. Intersecting the four masks yields candidates for the existing exact
box tests in index order. Pillar distance uses a separate pillar mask. Camera
clipping retains its compact pillar-only grid. Upload rejects towers over 64
obstacles or 512 pillar cell references per floor. The CPU grid is built after
all the walls have been placed.

## Route checks

[The collision test](../tests/test_collision.cpp) checks repeatability, seed
variation, both wall directions, pillar endpoints, collisions, spawn clearance
and a path to all portals and all four pickups. It floods a one-metre grid with
a 5 m square envelope and tests against pickup capture range. Extending that
test to seeds 0–511 caught two inaccessible Slalom pickups. Increasing the
clearance between links from 5.5 to 7.5 m passed all 3,584 floor cases. The
regular suite includes both regressions (405 and 464) plus seeds 0–31.

This is sampled geometric reachability. It gives no guarantee that a learned policy
can execute those turns or that every independent pickup seed will be reachable.
Use the Metal trainer self-test to check simulated observations and rewards against
CPU physics, and compare score and impacts on separate layouts before promoting weights.
