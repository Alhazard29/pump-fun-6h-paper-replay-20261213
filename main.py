"""Deterministic Pump.fun paper-replay bot.

Protocol: the harness sends a hello line, then one batch per slot; this bot
replies to each batch with orders. Strategy, measured on the dev window:

- Core leg: when a coin's real quote reserves first cross LEVEL_SOL, buy a
  capped stake (the harness caps any order at 1% of real reserves, so the
  stake is that cap with headroom). Coins that reach this band are on the
  only path that can complete the curve; exits are a fixed take-profit /
  stop-loss / maximum hold in slots, because runners that are not sold
  into strength usually dump back down the curve.
- Filler leg: small paced momentum trades so the distinct-mint guardrail
  (20 mints with a >= 0.01 SOL round trip) is met even in a quiet 6h
  window. Filler coins stay eligible for the core leg later: the two legs
  keep separate "already tried" sets, and filler never takes the last
  position slots, so it cannot block a core entry.

Safety under the 2-slot latency: pending buys and in-flight sells
("exiting") are tracked per mint, so a position is never sold twice and a
coin is never bought twice in the same leg. A rejected sell clears the
exiting flag and retries at half size. No clock, environment, randomness,
network or file reads; iteration is insertion order only.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# Core leg parameters (dev-window measurements in the repo README).
LEVEL_SOL = 54.0          # first crossing of real reserves, in SOL
CORE_STAKE_SOL = 0.65     # target stake; the 1%-of-reserves cap binds first
CORE_TP = 1.42            # take profit at +42% over entry price
CORE_SL = 0.80            # stop loss at -20%
CORE_HOLD_SLOTS = 9000    # maximum hold, in slots
CORE_MAX_OPEN = 3
CANDIDATE_TTL_SLOTS = 3000  # a blocked crossing stays buyable this long

# Filler leg parameters.
FILLER_STAKE_SOL = 0.012
FILLER_TP = 1.08
FILLER_SL = 0.94
FILLER_HOLD_SLOTS = 400
FILLER_MAX_OPEN = 2
FILLER_PACE_SLOTS = 1800  # at most one filler buy per this many slots
FILLER_MIN_SOL = 6.0
FILLER_MAX_SOL = 45.0
FILLER_LOOKBACK_SLOTS = 500
FILLER_MIN_RISE = 1.03
FILLER_MAX_RISE = 1.35

MIN_STAKE_LAMPORTS = SOL // 100  # 0.01 SOL guardrail round-trip floor
CAP_HEADROOM_NUM = 95  # stake at most 95% of the harness size cap
CAP_HEADROOM_DEN = 100
BUY_SLIPPAGE_BPS = 1500
SELL_SLIPPAGE_BPS = 2500

# Per-mint bookkeeping, all insertion-ordered dicts.
prev_real = {}       # mint -> real reserves (SOL) at its previous trade
history = {}         # mint -> list of (slot, real_sol), trimmed
crossed_at = {}      # mint -> slot its reserves first crossed LEVEL_SOL
core_done = {}       # mint -> True once a core buy was sent (or expired)
filler_done = {}     # mint -> True once a filler buy was sent
pending_buy = {}     # mint -> (kind, decided_slot)
exiting = {}         # mint -> True while a sell order is in flight
sell_frac = {}       # mint -> fraction to sell next attempt (halves on reject)
meta = {}            # mint -> {"kind": str, "entry_slot": int}
last_filler_slot = [-10 ** 9]
first_slot = [None]


def real_ago(mint, slot, lookback):
    """Real reserves of mint at the first trade at or after slot-lookback."""
    h = history.get(mint)
    if not h:
        return None
    target = slot - lookback
    lo, hi = 0, len(h) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if h[mid][0] < target:
            lo = mid + 1
        else:
            hi = mid
    return h[lo][1]


def note_fills(batch):
    """Fold fill outcomes into pending/exiting bookkeeping."""
    for f in batch["fills"]:
        mint = f.get("mint")
        if mint is None:
            continue
        status = f.get("status")
        side = f.get("side")
        if side == "buy":
            pending_buy.pop(mint, None)
            if status == "rejected":
                # A rejected core buy may be retried while its crossing
                # candidate is still fresh; filler simply moves on.
                core_done.pop(mint, None)
        elif side == "sell":
            exiting.pop(mint, None)
            if status == "rejected":
                sell_frac[mint] = sell_frac.get(mint, 1.0) / 2.0


def on_batch(state, batch):
    slot = batch["slot"]
    if first_slot[0] is None:
        first_slot[0] = slot
    note_fills(batch)

    # Record curve history from this batch's trade events, in order, and
    # note first crossings of the core level.
    traded = []
    seen_in_batch = {}
    for e in batch["events"]:
        if e["event"] != "TradeEvent":
            continue
        mint = e["mint"]
        curve = state.curves.get(mint)
        if curve is None:
            continue
        real_sol = curve.real_quote_reserves / SOL
        prev = prev_real.get(mint)
        if prev is not None and prev < LEVEL_SOL <= real_sol and mint not in crossed_at:
            crossed_at[mint] = slot
        prev_real[mint] = real_sol
        h = history.setdefault(mint, [])
        h.append((slot, real_sol))
        if len(h) > 6000:
            del h[:3000]
        if mint not in seen_in_batch:
            seen_in_batch[mint] = True
            traded.append(mint)

    orders = []
    caps = state.hello["caps"]
    max_orders = caps["max_orders_per_batch"]
    tx_fee = state.tx_fee_lamports()
    free = state.free_cash_lamports()

    # Attach metadata to positions that have appeared since their buy.
    for mint in state.positions:
        if mint not in meta:
            kind = pending_buy.get(mint, ("core", slot))[0]
            meta[mint] = {"kind": kind, "entry_slot": slot}
    for mint in list(meta):
        if mint not in state.positions and mint not in pending_buy:
            del meta[mint]
            sell_frac.pop(mint, None)

    # Exits first: one sell per position, never while a sell is in flight.
    for mint, holding in state.positions.items():
        if len(orders) >= max_orders:
            break
        if mint in exiting or mint in pending_buy:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete or curve.virtual_token_reserves == 0:
            continue
        if holding.token_amount == 0 or holding.cost_lamports == 0:
            continue
        price = curve.virtual_quote_reserves / curve.virtual_token_reserves
        entry = holding.cost_lamports / holding.token_amount
        ratio = price / entry
        m = meta.get(mint, {"kind": "core", "entry_slot": slot})
        if m["kind"] == "filler":
            tp, sl, hold = FILLER_TP, FILLER_SL, FILLER_HOLD_SLOTS
        else:
            tp, sl, hold = CORE_TP, CORE_SL, CORE_HOLD_SLOTS
        if ratio >= tp or ratio <= sl or slot - m["entry_slot"] >= hold:
            amount = int(holding.token_amount * sell_frac.get(mint, 1.0))
            if amount <= 0:
                amount = holding.token_amount
            orders.append({
                "side": "sell", "mint": mint, "token_amount": amount,
                "max_slippage_bps": SELL_SLIPPAGE_BPS,
            })
            exiting[mint] = True
            free -= tx_fee

    # Entries, in the order coins traded in this batch.
    committed = state.committed_position_count()
    core_open = sum(1 for m in meta.values() if m["kind"] == "core")
    core_open += sum(1 for kind, _ in pending_buy.values() if kind == "core")
    filler_open = sum(1 for m in meta.values() if m["kind"] == "filler")
    filler_open += sum(1 for kind, _ in pending_buy.values() if kind == "filler")

    for mint in traded:
        if len(orders) >= max_orders:
            break
        if mint in state.positions or mint in pending_buy or mint in exiting:
            continue
        curve = state.curves.get(mint)
        if curve is None or curve.complete:
            continue
        real_sol = curve.real_quote_reserves / SOL
        cap = state.max_buy_lamports(mint)
        if cap <= 0:
            continue

        kind = None
        stake_target = 0
        cross_slot = crossed_at.get(mint)
        if (
            cross_slot is not None
            and mint not in core_done
            and slot - cross_slot <= CANDIDATE_TTL_SLOTS
            and real_sol >= LEVEL_SOL - 3.0
            and core_open < CORE_MAX_OPEN
            and committed < caps["max_open_positions"]
        ):
            kind = "core"
            stake_target = int(CORE_STAKE_SOL * SOL)
        elif (
            mint not in filler_done
            and slot - last_filler_slot[0] >= FILLER_PACE_SLOTS
            and FILLER_MIN_SOL <= real_sol <= FILLER_MAX_SOL
            and filler_open < FILLER_MAX_OPEN
            and committed < caps["max_open_positions"] - 2
        ):
            ago = real_ago(mint, slot, FILLER_LOOKBACK_SLOTS)
            if ago and ago > 0 and FILLER_MIN_RISE <= real_sol / ago <= FILLER_MAX_RISE:
                kind = "filler"
                stake_target = int(FILLER_STAKE_SOL * SOL)

        if kind is None:
            continue
        stake = min(stake_target, cap * CAP_HEADROOM_NUM // CAP_HEADROOM_DEN)
        if stake < MIN_STAKE_LAMPORTS or free < stake + tx_fee:
            continue
        orders.append({
            "side": "buy", "mint": mint, "quote_lamports": stake,
            "max_slippage_bps": BUY_SLIPPAGE_BPS,
        })
        pending_buy[mint] = (kind, slot)
        if kind == "core":
            core_done[mint] = True
            core_open += 1
        else:
            filler_done[mint] = True
            filler_open += 1
            last_filler_slot[0] = slot
        committed += 1
        free -= stake + tx_fee

    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
