# Notes

Project notes. Based on Le Nguyen's mobile-agent disease simulation [1].
Friendship, correction, avoidance and the subject are our additions, not exact
parts of the article.

## States

$$
\text{Unaware} \rightarrow \text{Spreader or Stifler},
\qquad
\text{Spreader} \rightarrow \text{Stifler or Corrector},
\qquad
\text{Corrector} \rightarrow \text{Stifler}.
$$

- Spreaders share the rumour.
- Correctors share the correction.
- Stiflers are inactive.
- Belief, sharing, friendship and avoidance are separate.
- Correction removes belief/avoidance but does not fix friendships.

There are four groups in a 100x100 world. One patient zero starts in group A.
One subject starts in group D. Some friends start near the subject.

## Rumour and correction

For agent $i$:

- $g_i$ = gullibility
- $o_i$ = correction openness
- $\beta_r$ = rumour strength
- $\beta_c$ = correction strength
- $n^r_i$ = nearby active spreaders
- $n^c_i$ = nearby active correctors

$$
P_r(i)=1-(1-g_i\beta_r)^{n^r_i}
$$

$$
P_c(i)=1-(1-o_i\beta_c)^{n^c_i}
$$

This is the usual "at least one success" calculation:

$$
P(\text{at least one})=1-\prod_j(1-p_j).
$$

If both rumour and correction succeed, a coin decides which one is used.
Sender credit is picked from nearby active senders. We sample from the old
states, then apply changes after the step.

If a rumour is accepted, the agent shares it with probability:

$$
P(\text{share})=m+(1-m)s_i,
$$

where $m$ is minimum interest and $s_i$ is sharing tendency. If they accept but
do not share, they become a silent believer.

The basic spreader/stifler idea comes from rumour models such as Maki-Thompson [3].
The article's main idea is that spreaders can pass rumours to unaware agents and
then stop spreading. [1][2]

## Friends and avoidance

When a friend first believes the rumour:

$$
P(\text{friendship ends})=1-\ell_i,
$$

where $\ell_i$ is loyalty. They then avoid the subject.

Non-friends may also start avoiding with some probability. Loyal friends can
stay nearby.

Avoidance has a hard radius and a soft outer zone. If $d$ is the distance from
the subject, $r_h$ is the hard radius and $r_o$ is the outer radius:

$$
\Delta p=\text{step}\cdot\frac{r_o-d}{r_o-r_h}.
$$

## Movement

Agents start inside their group circle using:

$$
\theta=2\pi U_1,
\qquad
r=R\sqrt{U_2}.
$$

The square root is needed so points are spread evenly over the circle area,
not clustered in the middle. [4]

Agents random walk. Group members can visit another group, stay there, then go
home. No-group agents move anywhere.

## Update order

1. Subject notices avoiders.
2. Subject moves.
3. Everyone else moves / avoids.
4. Timers expire.
5. Rumour and correction are sampled from the old states.
6. State changes are applied.
7. Counts are recorded.

## Counts

$$
N_k(t)=\sum_i \mathbf{1}\{s_i(t)=k\}.
$$

Direct people told by agent $j$:

$$
T_j=\sum_i \mathbf{1}\{\text{infector}_i=j\}.
$$

This is direct recipients only, not everyone further down the chain.

## Settings

| Setting | Value |
|---|---:|
| Population | 500 |
| Steps | 400 |
| Seed | 42 |
| Group radius | 15 |
| Correction strength | 0.03 |
| Correction duration | 50 |
| Rumour strength | 0.06 |
| Rumour duration | 50 |

Contact radius:

$$
r_c=4\sqrt{\frac{500}{N}}.
$$

## Random numbers

Every random draw depends only on where and when it happens, not on how many
draws came before it:

$$
u = H(\text{seed},\ \text{step},\ \text{agentId},\ \text{stream})
$$

$H$ is a hash, not a generator. It takes four integers and returns a value in
$[0,1)$. Nothing is stored between calls, so there is no state to keep in sync
and no draw order to protect.

### The mixer

The mixer is SplitMix64 [5], applied once:

$$
z = \left(\text{seed} + C_1 s + C_2 a + C_3 k\right) \bmod 2^{64}
$$

$$
z \leftarrow \left(z \oplus (z \gg 30)\right) C_4 \bmod 2^{64}
$$

$$
z \leftarrow \left(z \oplus (z \gg 27)\right) C_5 \bmod 2^{64}
$$

$$
u = \left(z \oplus (z \gg 31)\right) \gg 11 \times 2^{-53}
$$

where $s$ is the step, $a$ is the agent id and $k$ is the stream. The last line
keeps the top 53 bits, which is what a float64 holds exactly, so $u$ is uniform
on $[0,1)$ with no rounding error.

Three helpers sit on top:

- `hashIndex(..., count)` $= \lfloor u \cdot \text{count} \rfloor$, to choose one of $n$ things.
- `hashUniform(..., low, high)` $= \text{low} + (\text{high} - \text{low})u$.
- `hashPickMany(..., count, k)` chooses $k$ distinct values out of `count`: each
  position gets its own probe hash, the pairs are sorted by value, and the first
  $k$ are kept. Sorting replaces the usual "draw until you have $k$ different
  ones" loop, which would need a variable number of draws.

### Streams

Every random quantity has its own stream number. The numbers are fixed in
`rng.py` and never reused, so adding a new random quantity later does not change
the values already drawn by the others:

| Stream | Used for |
|---|---|
| 0-6 | agent setup: group, gullibility, interest, openness, loyalty, start point |
| 7-10 | hearing the rumour, hearing the correction, rumour vs correction |
| 11-14 | sharing, picking the sender, friendship breakup, avoidance |
| 15-18 | walking, travelling, travel group |
| 19-20 | wandering |
| 21-24 | seeding spreaders and correctors, picking the subject, subject's friends |

### Why this removes the order dependence

The old code called `np.random`, which keeps one global stream. A draw's value
therefore depended on how many draws had happened before it, so changing the
order of the update loop, or running the same loop in parallel, changed the
results even with the same seed.

With $H$ there is nothing to advance. Agent 57 at step 12 always gets the same
number, whether it is computed first, last, or in a different thread.

### Result

| Check | Result |
|---|---|
| Unit tests | 27 tests, OK (about 1 s) |
| Same seed, two separate processes, $N=200$, 50 steps | both `[190, 5, 0, 5]` |
| Different seed, same settings | different counts |
| `np.random` left in the code | none |

One exception is worth writing down: the first version of the mixer only used
three constants and the two runs still agreed, but neighbouring agents showed
correlated values, so the mixer was changed to the full SplitMix64 sequence
above. The test that catches this compares a whole run rather than a single
draw.

### In the parallel version

`rng_numba.py` reimplements the same mixer with `np.uint64` constants and
`@njit(cache=True)`, because plain Python cannot be compiled. It is a separate
file rather than a shared one: the serial run never imports numba, and the two
implementations cannot drift without `tests/test_rng_numba.py` failing, which
asserts that the compiled functions return bit-identical values to the Python
ones.

## Problems

- Serial contact checking uses dense $N \times N$ matrices, so it is $O(N^2)$
  in time and memory. The parallel count is still $O(N^2)$ in time but $O(N)$
  in memory; see [parallel.md](parallel.md).
- Social rules are our assumptions, not proof from the article.

## To do


- [x] Agents, groups, no-group agents, movement, visiting
- [x] Rumour + correction spread, stifling
- [x] Live window + headless mode + plots
- [x] Seeded RNG per (seed, step, agent)
- [x] Compiled RNG with the same values for the parallel run (`rng_numba.py`)
- [x] Parallel version (Numba): movement, timers, neighbour counts and decision step, see [parallel.md](parallel.md)
- [x] Serial vs parallel equivalence test (`tests/test_parallel_run.py`)
- [x] Benchmarks (absolute time, speed-up, efficiency), see [parallel.md](parallel.md)
- [x] README, licence and documentation

## References

1. Le Nguyen, *Simulation 102: Agent-Based Disease Modeling*, Medium, 2023.  
   https://medium.com/@ln8378/simulation-102-agent-based-disease-modeling-17307f2de2f3
2. Hayes, *Rumours and Errours*, American Scientist.  
   https://www.americanscientist.org/article/rumours-and-errours
3. *The Maki-Thompson rumour model: a detailed analysis*.  
   https://www.sciencedirect.com/science/article/abs/pii/S1364815200000293
4. Uniform random points in a circle.  
   https://math.stackexchange.com/questions/1307287/random-uniformly-distributed-points-in-a-circle
5. Steele, Lea, Flood, *Fast Splittable Pseudorandom Number Generators*, OOPSLA 2014.  
   https://doi.org/10.1145/2660193.2660195
