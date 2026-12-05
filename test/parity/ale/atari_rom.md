# Atari ROM notes

What `flashrl/env/atari_pong/atari_pong.h` and `flashrl/env/atari_breakout/atari_breakout.h` reproduce, and
where each piece comes from. After any physics or render change: `pytest --parity test/parity/ale`, and update
this file.

- `$Fxxx` = ROM address, `sub_Fxxx` = ROM subroutine, `ramNN` = ALE RAM byte (decimal).
- **[M]** = measured against live ALE. Counts like `428/428` are matching cases / all cases.

## Pong

- `test_pong_lockstep` is the standing lockstep: a bot drives ALE and ours (frameskip 1) with the same raw
  actions through 16 games (130k frames); ball, paddles, score, rewards, done and every observation mode agree on
  every frame.
- Policy lockstep (a trained net plays ALE, ours gets its raw actions): state-identical under strong nets
  (16 games, 497k frames).

### Sides and actions

- The bot (CPU) paddle is LEFT, the agent's is RIGHT.
- Our actions: 0 NOOP, 1 up (ALE RIGHT), 2 down (ALE LEFT).

### RAM map and ROM y

| C field | ALE RAM | Screen relation |
|---|---|---|
| `ball_row` | `ram54` | top row = `ram54 - 14`; `ram54 == 0` while the ball is hidden |
| `ball_col` | `ram49` | left col = `ram49 - 49` |
| `paddle_rom_y_right` | `ram51` | center row = `ram51 - 6.5`, one row lower on odd y |
| `paddle_row_left` | `ram50` | center row = ROM y - 7 (measured `ram50 - 7.5`; the bot's byte is always even) |
| `score[0]` / `score[1]` | `ram13` / `ram14` | the RAM score updates a frame before the drawn digit |

- The physics compares in ROM y: ball ROM y = ball row + 14, left paddle ROM y = center row + 7.
- `paddle_row_right` clamps the right paddle's center to rows 31.5..197.5.

### One raw frame (`tick`)

1. Bot paddle: the serve-time snap, or the climb while the ball is hidden.
2. The player's servoed paddle.
3. Ball move, wall bounces, paddle hits.
4. The bot's tracking step (on 7 of 8 ticks), then scoring.

### Bot paddle (left)

- Moves only on ticks where `bot_tick` (a counter mod 8) is not 0, i.e. 7 of 8 ticks. A game starts at
  `bot_tick` 6 (ALE's phase; every game, `reset_game` restarts it).
- Target is `ball_row + BOT_OFFSET` (7); it steps by `BOT_STEP` (2) when further away than
  `BOT_DEADZONE` (0.5).
- A step that would leave rows 37..199 is reversed instead.
- During the serve delay it climbs by 2 per tick until parked at row -7 (off the top).
- When the serve delay ends it snaps to `ball_row + 7 + lead`, with `lead = 2 * ball_vel_row`
  unless `bot_tick == 0`. It moves only after this snap to mid-field, so it stays in bounds.
- While the ball is parked after a point (`ball_phase == -2`) it moves up ("hiding").
- At reset it is parked off the top (row 14.5) until the first serve.

### Player paddle (right)

- A virtual knob, 0..`KNOB_MAX` (100), starts at 50; up/down moves it by 3.
- `paddle_read(knob)` is the ROM y the controller reads (37..203), a measured table.
- On every other frame (`frame_parity`) the paddle's ROM y moves halfway, rounding up, toward the
  PREVIOUS frame's knob reading. This gives the paddle its momentum when releasing or reversing.
  A game starts at parity 1, so the paddle moves on its even ticks, as in ALE.

### Ball

- Moves by its velocity each tick once the serve delay is over.
- **Walls**: if the previous row is <= 31 or >= 192 (the field's first and last rows), the new row
  is the previous one -/+ (|vel_row| + 1) and vel_row turns away from the wall. The wall wins a
  corner tick outright: no paddle bounce on the same tick. A parked ball (vel_col 0) does not bounce,
  so it keeps its vertical direction for the serve.
- **Paddle hits** use TIA-latched windows on the PREVIOUS ball column and on
  `dy = ball ROM y - paddle ROM y` (paddle y before this tick's move):
  - right: col 139..143, dy in [odd - 2, odd + 15], where odd = paddle y & 1 (the player's
    window shifts down a row on odd y)
  - left: col 15..19, dy in [-4, 14] (the sprites' overlap); the right paddle takes precedence
- **Angle**: `a = ((6 + paddle y - ball y) & 0x3F) >> 1`, sign-extended from 5 bits;
  `vel_row = -a >> 1`. vel_col turns toward the other side, and the new position is the previous
  one plus the new velocity.

### Points and serves

- The ball parks at a side wall (col 3 or 156) with vel_col = 0. It stays there for two more ticks
  (row frozen), then the point counts: the bot scores if it parked on the right.
- `ball_phase` holds the cycle: > 0 the serve's countdown (hidden), 0 in play, -1 and -2 the parked ticks.
- Serve from row 114, col 79, toward the side that conceded, keeping the vertical direction.
  The ball stays hidden for `SERVE_DELAY` (62) raw ticks.
- The first serve of a game: delay 59 (3 ticks sooner), always downward (as in ALE) and toward the
  bot. That anchors the bot paddle's start row to 115.

### Rendering

- Walls: top rows 24..33, bottom rows 194..209.
- Paddles and the ball are clipped to the field between the walls (rows 34..193), which cover them.
- ALE leaves an 8px black TIA residue at the start of row 0 (cols 0-7).
- Scores: tens digits at cols 20 / 100, ones digits 16 to the right; glyphs 3x5 scaled by 4.
- Pixel-exact to ALE at pixel_scale 1, 4 and 8 and as patches (lockstep: 130k frames, all but a game's
  first two, which ALE draws on a green field, 109 118 43). Every pixel_scale is area-exact: a cell sums
  the clipped, disjoint boxes' coverages (paddles minus the ball in front of them), so it equals the box
  average of the scale-1 frame.
- Priority (CTRLPF $15): the TIA residue, scores, walls and ball over the paddles.
- **The ball's lines** (`enabl_pixel`): the kernel ($F5D0, a 2-line loop over ROM y x0 = 38, 40, ..)
  enables the ball with a PHP into ENABL at $F61E, right before WSYNC, when (x0 + 2 - ball y) & $FC == 0.
  The write lands at CPU cycle 56 + b1 + e1 + e2 of its line, where b1 is 3 if the pot read charged by
  x0 (x0 > ram4, `kernel_pot`) else 5, e1 / e2 are 3 if the player's / bot's paddle is drawn on x0 /
  x0 + 2 else 4. Pixels x >= 3 * cycle - 68 change on that line, so on odd ball y the ball's right part
  starts a line early (x0 = y - 1) and ends a line early (x0 = y + 3). On even y VDELBL holds the write
  until the next iteration's GRP1 store ($F5F4, cycle 66 + b1 + e1 of its first line, pixel 3 * cycle - 67;
  x0 = y and y + 4). `ram4` is the player's paddle reading + 1 on frames ending at frame_parity 0, else
  110 (the unused paddle).

### ALE-v5 wrapper semantics (`env_step`)

- Frameskip is drawn per decision from `[min, max)`.
- Sticky actions: as in ALE, each raw tick independently risks repeating the last action.
- The game ends when a side reaches `win_score`.

## Breakout

Lockstep-exact against ALE-v5, every frame, up to game over.

### Fidelity

- Free-runs state-identical to ALE to game over and renders pixel-exact over 230k coverage-bot frames, and
  under strong nets (64 games, every obs of 3979 decisions identical). Policy lockstep (a trained net plays
  ALE, ours gets its raw actions) found what the bot missed: the game-start NOOP that sticky actions repeat
  (see ALE-v5 wrapper semantics). Remaining ALE losses are policy weakness, not env inaccuracy: games below
  50 points start from a missed first serve, and state and obs stay bit-identical.
- Unexplained: the `rel = 5` brick edge (TIA sub-scanline timing, proven not a function of RAM). It would
  need cycle-level emulation.
- Untested: the refill frame's collision skip (removing it passes), since a refill always follows a paddle
  hit, with nothing to collide with (`test_breakout_second_wall_never_refills`).

### One raw frame (`tick`), in the ROM's order

1. Snapshot the HUD (score, lives). It lags the internal state by one frame: **[M]** the drawn
   lives digit is the previous frame's `ram57`.
2. Serve on FIRE, or always with `fire_reset` (like Baselines' `FireResetEnv`).
3. A pending wall refill rebuilds every brick and skips this frame's collisions.
4. Life loss, tested on the row BEFORE the move.
5. Collisions, from the TIA latches, i.e. where the ball was DRAWN: top wall, bricks, paddle,
   side walls.
6. The ball moves LAST, so a bounce frame already steps with the new velocity.
   **[M]** brick 1089/1089, wall 1169/1169, paddle 1202/1202.
7. The paddle eases toward LAST frame's target; the action steps ALE's paddle resistance.

The frame counter `ram90` increments at the very end; the serve reads it before that.

### Rows: linear vs drawn

- Ball rows are LINEAR: `ball_row = ram101 + 8`.
- ALE draws the screen in two halves: **[M]** the drawn row gains +1 below `RENDER_SPLIT_ROW` (92).
- Everything the TIA sees (collisions, pixels) uses drawn rows.
- Linear row 92 is drawn twice, so a ball top at 92 stays on drawn row 92. A ball straddling the
  split covers five drawn rows instead of four.

### RAM map

| C field (`EnvObsRam`) | ALE RAM | Notes |
|---|---|---|
| `ball_row` | `ram101 + 8` | linear row |
| `ball_col` | `ram99 - 49` | |
| `ball_row_frac` / `ball_col_frac` | `ram102` / `ram100` | fractional bytes of the 16-bit accumulators |
| `frame_count` | `ram90` | `& 3` picks the serve |
| `paddle_raw` | `ram72` | **[M]** `paddle_col = ram72 - 47` |
| `paddle_target` | `ram70 / 2` | |
| `paddle_w` | `ram97` bit 7 | narrow after a top-wall hit |
| `refill_pending` | `ram94` bit 7 | rebuild the wall next frame |
| `brick_lock` | `ram107` bit 7 | one brick per trip |
| `speed_level` | `ram107` bits 0-5 | paddle-hit counter |
| `last_hit_offset` | `ram109` | 0 or 2 |
| `hud_lives` | `ram57` | previous frame's value |
| `paddle_res` | (ALE, not RAM) | ALE's analog paddle resistance |

### Constants

| Constant | Value | Source |
|---|---|---|
| `LIFE_LOSS_ROW` | 216 | **[M]** `$F3DB CMP #$D0`: `ram101 >= 208` (+8) at frame START |
| `BALL_PARK_ROW` | 227 | pre-launch ball row; **[M]** the last ball row before a life-loss reset is 216 (121/122) |
| `PADDLE_W_NARROW` | 12 | **[M]** from the first top-wall hit (`$F4B1`: `ram97` bit 7) to a life loss (`sub_F1E1`) |
| `MAX_SCORE` / `WALL_SCORE` | 864 / 432 | two full walls: the ROM rebuilds the wall once, at 432 |
| `BRICK_HIT_ROW_ORIGIN` | 58 | **[M]** cell origin for collision, `$F4C8` |
| `BRICK_HIT_COL_ORIGIN` | 8 | **[M]** `$F4E2 SBC #$39`, with `ram99 = ball_col + 49` |
| `BRICK_TOPWALL_ROW` | 48 | **[M]** `$F4AD CMP #$28`: `ram101 < 40` takes the top-wall path |
| `PADDLE_RAW_TO_COL` | -47 | **[M]** `paddle_col = ram72 - 47` |
| `PADDLE_DELTA` | 23000 | **[M]** ALE's paddle resistance step (`ale_state.hpp`); `ram70 = f(resistance)`, 6300/6300 |
| `PADDLE_RES_MIN/MAX/INIT` | 27450 / 790196 / 408823 | the range spans 33.16 steps, so the clamps are OFF the step lattice |
| `RENDER_SPLIT_ROW` | 92 | **[M]** the drawn row gains +1 below this |
| `SPEED_LEVEL_MAX` | 12 | **[M]** `$F47F CMP #$0C` caps the paddle-hit counter |
| `BALL_SPEED_ROW_MAX` | 3.375 | **[M]** fastest row speed the ROM's table produces (`$F7DC[17] = 0x63`) |
| `BALL_LAST_ROW` | 195 | **[M]** the ball's last drawn row is cut mid-scanline, see Rendering |
| `PADDLE_TARGET_INIT` | 44 | **[M]** ALE resets with `ram70 = 88` |

### Paddle

- **Resistance -> `ram70`** (`ram70_for`): **[M]** a table covering every reachable resistance.
  Reachable resistances form 3 interleaved lattices of step `PADDLE_DELTA`, starting from
  `RES_MIN`, `RES_MAX` and `RES_INIT`, hence 3 table entries per step.
- **Easing** (`$F6E9-$F706`): `ram72` moves halfway to LAST frame's `ram70` each frame, done
  after the collisions. **[M]** 903/903.
- The paddle collision uses last frame's paddle: `$F42A-$F542` run before `$F58D`.

### Ball speed

- **Speed table** `$F7DC`, read via `sub_F6A8`. Each byte decodes as bits 0-1 integer, bits 2-7
  fraction. `T[y]` is the column speed and `T[y + 1]` the row speed, with
  `y = (ram107 & 0x3C) + ram109`.
- Tiers of 4 by paddle-hit counter: 0-3, 4-7, 8-11, 12. Counter 16 is forced by a hit on one of
  the TOP 3 brick rows (`$F526 ORA #$10`, see Bricks).
- **Movement**: each axis is the ROM's 16-bit accumulator (integer + fraction byte); the fraction
  carries from frame to frame.

### Serve

- **[M]** one of FOUR serves, picked by `ram90 & 3` (428/428 real serves):
  columns 78, 80, 142, 16 with column directions -1, +1, -1, +1; row 121, moving down.
- Speed 1 until the first paddle hit.
- **[M]** `$F401-$F418` leaves `ram100`/`ram102` alone: the last rally's fractions carry over.

### Wall refill

- `$F494-$F4A2`: set on a paddle hit when the score is EXACTLY 432.
- `$F41E`: the refill frame skips the collisions (`$F428-$F55E`), but not the move.

### Life loss (`$F3D7-$F3F1`)

- Tested on the row before the move (see `LIFE_LOSS_ROW`).
- `sub_F1E1` zeroes the velocity: the ball stays put, and `ram100`/`ram102` survive (measured).
- `sub_F1E1` clears `ram97` (paddle back to full width).

### Top wall

- `$F4BE AND #$3F` clears the brick lock.
- `$F4B1 STA ram97 = #$80` narrows the paddle.

### Bricks (`$F4AB-$F502`)

- Collision checks ONE cell, taken from the ball's origin.
- `$F4A4 BIT CXBLPF`: gated on the drawn ball touching ANY brick (the TIA latch), but the ORIGIN
  cell's brick breaks. Measured: at offset 5 within cell r the ball touches brick r+1, yet
  brick r breaks.
- `$F4D8-$F4E2`: `SBC #$39` inherits the carry of `CLC; ADC #5` on -row, which is clear only for
  ROW 0. There the column is read one pixel further left (measured).
- `ram107` bit 7 allows 1 brick per trip between paddle/top-wall hits (0/1057 violations). Set at
  `$F540`; cleared at `$F47D AND #$3F` (paddle) and `$F4BE` (top wall).
- **Row values** 7, 7, 4, 4, 1, 1 (top to bottom), **[M]** every brick reward in the lockstep.
- A hit on rows 0-2: `$F51E-$F528` forces the COUNTER (not a speed) to 0x10, past the cap 12,
  and resets `ram109`.
- **[M]** a brick bounce flips the row direction only; there are no side hits.

### Paddle hit (`$F438-$F479`)

- Tested on drawn rows: linear 192 (drawn 193-196) misses a paddle on rows 189-192.
- Offset = `ram72 + ram108 - ram99`; in C units the +47/-49 collapse to -2.
- Offset 0: the ball column is nudged by 4 against its direction (`$F440-$F44B`).
- `ram109` alternates in BLOCKS OF FOUR of |offset| (clamped to 1-8), not in halves.
- The counter increments, capped at 12 (`$F47F`).
- Column direction (`$F44F-$F453`): compares the offset BYTE's bit 7 with `ram105`'s bit 7,
  not a signed `> 0`.

### Side walls (`$F542`)

- Run AFTER the paddle, whose column test reads the pre-wall direction.
- No clamp: `ball_col` reaches 6..154.

### Rendering

- Ball colour by drawn row (**[M]**): gray above the bricks, the
  brick row's colour inside the wall, red below.
- **[M]** `BALL_LAST_ROW` 195 is cut mid-scanline: at x=46 (`STX ENABL`, `$F65D`), at x=56 on
  even rows (`VDELBL`, `$F5D0`).
- The HUD shows last frame's score and lives (see frame order step 1).

### ALE-v5 wrapper semantics (`env_step`)

- Frameskip is drawn per decision from `[min, max)`, as in ALE-v5.
- Sticky actions (`repeat_action_probability`) apply per raw frame, as in ALE-v5.
- A game starts with ALE's NOOP as the last action (`last_applied_action` -1), which a sticky first frame
  repeats. With `fire_reset` the serve waits for the first applied agent action, as ale_breakout.py's
  FIRE variants do in ALE, so a sticky first frame moves the first serve to another of the four columns.
- `max_episode_frames`: 0 = off; ALE-v5 uses 108000.
- `episodic_life`: done on every life loss, but reset only at game over (Baselines'
  `EpisodicLifeEnv`).

## Porting another Atari game

What the Pong and Breakout ports cost the most time:

- Build the free-run lockstep (ALE and ours on the same raw actions, state compared every frame) on day one.
  Per-tick scores re-sync the state and miss what compounds: a wrong bounce rule cost one 0.08%, the lockstep
  93 points.
- Fidelity is the metric; ALE return is an acceptance test for milestones, since single fixes move it less
  than seed noise.
- Suspect the instrument before the physics. Quote a score with its floor (the instrument against a copy of
  our own engine), break one known-good constant to see that each check notices, never score a variable that
  is seeded from ALE, and only compare numbers from the same harness, policy and granularity.
- Diff state vectors, not summary scores, and bisect the first divergence.
- Measure in the machine's units (RAM bytes, ROM y), and pin the clock once: `ram[t]` is the state before
  `act[t]`.
- Run the ROM early: a 6502 core (py65) with a stubbed TIA answers "who writes RAM byte X", and ale-py ships
  the ROMs. A ROM reading stays a hypothesis until a trace confirms it.
- Trust no third-party port: an existing "pixel-identical" Breakout was wrong on the paddle ramp, the brick
  scores and the life-loss reward.
- Take observations from pixels; use RAM only for hidden state (velocities, timers, counters).
- Force coverage early (targeted bots, RAM injection): ordinary play never reaches the rare states.
- A residual declared irreducible was a bug every time.
- Rule out the RL setup before blaming the env: hparams moved ALE return more than any physics fix.
