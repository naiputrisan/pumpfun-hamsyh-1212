"""Momentum-breakout paper-trading bot for agent-fun/replay/v2 (pump.fun).

Protocol recap: the harness sends a hello line, then one batch per slot
grouping; we answer each batch with orders. This bot only buys a coin when
three things line up in the same batch:

  1. Breakout  - the curve price (virtual quote / virtual token reserves)
                 prints a fresh local high, at least 2% above every price
                 seen in the trailing window before this batch.
  2. Flow surge - buy-side SOL in the recent window overwhelms sell-side
                 SOL (ratio and absolute size), spread over several
                 distinct buyers, so one wallet painting the tape is not
                 enough.
  3. Reserve floor - the real quote reserve is deep enough that the
                 per-order size cap (1% of real reserve) still allows a
                 meaningful stake and the exit has somewhere to go.

Exits are mechanical: a tight stop, a scaled take-profit (half off into
strength), a trailing exit once a position has run, a flow-reversal exit,
and a time stop so capital recycles into fresh breakouts. A pacing
guardrail relaxes the entry bar if distinct-coin round trips are falling
behind the pace needed for the minimum-activity guardrail, and tightens
back up once ahead. Everything is deterministic: no clock, no randomness,
sorted candidate ranking.
"""

import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bot  # noqa: E402

SOL = makefun_bot.LAMPORTS_PER_SOL

# --- entry parameters -------------------------------------------------------
WINDOW_SLOTS = 1600          # trailing window for the local-high / flow stats
FLOW_SLOTS = 800             # shorter window for the buy-flow surge
MIN_TRADES = 8               # trades in window before a breakout counts
MIN_BUYERS = 5               # distinct buyers in the flow window
BREAKOUT_BPS = 200           # new high must clear the old high by 2%
MIN_RUN_BPS = 1200           # price must be up >=12% across the window
FLOW_RATIO = 2.2             # buy SOL / sell SOL in the flow window
MIN_FLOW_SOL = 0.8           # absolute buy flow, in SOL
RESERVE_FLOOR = 4 * SOL      # real quote reserve floor for a normal entry
MAX_STAKE = 350_000_000      # 0.35 SOL ceiling per entry
MIN_STAKE = 40_000_000       # 0.04 SOL floor (guardrail round trip is 0.01)
MAX_BUYS_PER_BATCH = 2
BUY_SLIPPAGE_BPS = 800
SELL_SLIPPAGE_BPS = 1500

# --- exit parameters --------------------------------------------------------
STOP_RATIO = 0.87            # -13% from average entry price: out, all of it
TAKE_PROFIT_RATIO = 1.40     # +40%: sell half into strength
TRAIL_ARM_RATIO = 1.25       # trailing exit arms once up 25%
TRAIL_DROP = 0.82            # ... and fires 18% below the peak price
MOON_RATIO = 2.60            # +160%: take everything off the table
TIME_STOP_SLOTS = 7500       # recycle capital that is going nowhere
FLOW_EXIT_RATIO = 2.0        # sell flow this many times buy flow: leave

# --- guardrail pacing -------------------------------------------------------
TARGET_DISTINCT = 24         # aim past the 20-coin minimum with headroom
PACE_SLOTS_PER_COIN = 1400   # desired cadence of fresh round trips


class Coin:
    """Rolling per-mint tape: (slot, price, buy_lamports, sell_lamports, buyer)."""

    __slots__ = ("tape", "last_slot", "created_slot")

    def __init__(self, slot):
        self.tape = deque()
        self.last_slot = slot
        self.created_slot = slot


class Position:
    __slots__ = ("entry_slot", "peak_ratio", "took_profit")

    def __init__(self, slot):
        self.entry_slot = slot
        self.peak_ratio = 1.0
        self.took_profit = False


coins = {}
positions_meta = {}
traded_mints = set()         # mints we have sent a buy for (distinct count)
blacklist = set()            # stopped out once: never chase it again
cooldown_until = {}          # mint -> slot; a rejected buy may retry after this
MAX_EXTENSION = 0.25         # never chase a breakout already 25% past the high
EQUITY_BRAKE = 7 * SOL       # below this estimated equity, halve every stake
first_slot = None
batch_count = 0


def price_of(curve):
    if curve is None or curve.virtual_token_reserves <= 0:
        return 0.0
    return curve.virtual_quote_reserves / curve.virtual_token_reserves


def prune(coin, slot):
    tape = coin.tape
    while tape and tape[0][0] < slot - WINDOW_SLOTS:
        tape.popleft()


def window_stats(coin, slot, span):
    """(high, first_price, buy_sol, sell_sol, buyers, trades) over `span` slots."""
    high = 0.0
    first_price = 0.0
    buy = sell = 0
    buyers = set()
    trades = 0
    for t_slot, t_price, t_buy, t_sell, t_user in coin.tape:
        if t_slot < slot - span:
            continue
        if trades == 0:
            first_price = t_price
        if t_price > high:
            high = t_price
        buy += t_buy
        sell += t_sell
        if t_buy > 0 and t_user:
            buyers.add(t_user)
        trades += 1
    return high, first_price, buy, sell, buyers, trades


def behind_pace(slot):
    """True when distinct-coin round trips lag the guardrail cadence."""
    if first_slot is None or len(traded_mints) >= TARGET_DISTINCT:
        return False
    elapsed = max(0, slot - first_slot)
    expected = 3 + elapsed // PACE_SLOTS_PER_COIN
    return len(traded_mints) < min(expected, TARGET_DISTINCT)


def ingest(state, batch):
    """Fold this batch's events into the rolling tapes.

    Returns the set of mints that traded in this batch, with each mint's
    pre-batch local high captured before its new trades land, so a breakout
    is measured against history rather than against itself.
    """
    slot = batch["slot"]
    pre_high = {}
    touched = []
    for e in batch["events"]:
        mint = e["mint"]
        coin = coins.get(mint)
        if coin is None:
            coin = coins[mint] = Coin(e.get("slot", slot))
        if e["event"] == "CreateEvent":
            coin.created_slot = e.get("slot", slot)
            continue
        if e["event"] != "TradeEvent":
            continue
        if mint not in pre_high:
            prune(coin, slot)
            pre_high[mint] = window_stats(coin, slot, WINDOW_SLOTS)[0]
            touched.append(mint)
        vt = int(e.get("virtual_token_reserves") or 0)
        vq = int(e.get("virtual_quote_reserves") or 0)
        if vt <= 0:
            continue
        amount = int(e.get("sol_amount") or e.get("quote_amount") or 0)
        is_buy = bool(e.get("is_buy"))
        coin.tape.append((
            e.get("slot", slot),
            vq / vt,
            amount if is_buy else 0,
            0 if is_buy else amount,
            e.get("user") or "",
        ))
        coin.last_slot = e.get("slot", slot)
    return touched, pre_high


def exit_orders(state, batch, budget):
    """Mechanical exits for everything held. Returns (orders, sold_mints)."""
    slot = batch["slot"]
    orders = []
    pending_sell = {p.order["mint"] for p in state.pending.values()
                    if p.order["side"] == "sell"}
    for mint in sorted(state.positions):
        if len(orders) >= budget:
            break
        if mint in pending_sell:
            continue
        holding = state.positions[mint]
        curve = state.curves.get(mint)
        meta = positions_meta.get(mint)
        if meta is None:
            meta = positions_meta[mint] = Position(slot)
        if curve is None or curve.complete or holding.cost_lamports <= 0:
            continue
        entry_price = holding.cost_lamports / holding.token_amount
        now = price_of(curve)
        if now <= 0 or entry_price <= 0:
            continue
        ratio = now / entry_price
        if ratio > meta.peak_ratio:
            meta.peak_ratio = ratio

        sell_frac = 0.0
        if ratio <= STOP_RATIO:
            sell_frac = 1.0
            blacklist.add(mint)
        elif ratio >= MOON_RATIO:
            sell_frac = 1.0
        elif (meta.peak_ratio >= TRAIL_ARM_RATIO
              and now <= meta.peak_ratio * entry_price * TRAIL_DROP):
            sell_frac = 1.0
        elif ratio >= TAKE_PROFIT_RATIO and not meta.took_profit:
            sell_frac = 0.5
            meta.took_profit = True
        elif slot - meta.entry_slot >= TIME_STOP_SLOTS and ratio < 1.10:
            sell_frac = 1.0
        else:
            coin = coins.get(mint)
            if coin is not None and ratio < 1.05:
                _, _, buy, sell, _, _ = window_stats(coin, slot, FLOW_SLOTS)
                if sell > FLOW_EXIT_RATIO * max(buy, 1) and sell >= SOL // 2:
                    sell_frac = 1.0
        if sell_frac <= 0:
            continue
        amount = int(holding.token_amount * sell_frac)
        if amount <= 0:
            continue
        orders.append({
            "side": "sell",
            "mint": mint,
            "token_amount": amount,
            "max_slippage_bps": SELL_SLIPPAGE_BPS,
        })
    # Forget metadata for positions that are gone.
    for mint in list(positions_meta):
        if mint not in state.positions:
            del positions_meta[mint]
    return orders


def entry_candidates(state, batch, touched, pre_high):
    """Score breakout candidates from this batch's traded mints."""
    slot = batch["slot"]
    relaxed = behind_pace(slot)
    reserve_floor = (3 * SOL // 2) if relaxed else RESERVE_FLOOR
    flow_ratio = 1.6 if relaxed else FLOW_RATIO
    min_flow = (SOL // 3) if relaxed else int(MIN_FLOW_SOL * SOL)
    breakout_bps = 50 if relaxed else BREAKOUT_BPS
    min_run_bps = 600 if relaxed else MIN_RUN_BPS

    pending_buy = {p.order["mint"] for p in state.pending.values()
                   if p.order["side"] == "buy"}
    scored = []
    for mint in touched:
        if (mint in state.positions or mint in pending_buy
                or mint in blacklist or mint in traded_mints):
            continue
        if slot < cooldown_until.get(mint, 0):
            continue
        curve = state.curves.get(mint)
        coin = coins.get(mint)
        if curve is None or coin is None or curve.complete:
            continue
        if curve.real_quote_reserves < reserve_floor:
            continue
        now = price_of(curve)
        old_high = pre_high.get(mint, 0.0)
        if now <= 0 or old_high <= 0:
            continue
        if now < old_high * (1 + breakout_bps / 10_000):
            continue
        if now > old_high * (1 + MAX_EXTENSION):
            continue  # the move already happened; buying here is exit liquidity
        _, first_price, _, _, _, trades = window_stats(coin, slot, WINDOW_SLOTS)
        if trades < MIN_TRADES or first_price <= 0:
            continue
        if now < first_price * (1 + min_run_bps / 10_000):
            continue
        _, _, buy, sell, buyers, _ = window_stats(coin, slot, FLOW_SLOTS)
        if buy < min_flow or len(buyers) < MIN_BUYERS:
            continue
        if buy < flow_ratio * max(sell, 1):
            continue
        cap = state.max_buy_lamports(mint)
        if cap < MIN_STAKE:
            continue
        # Rank: flow dominance, breakout extension, and depth, in that order
        # of importance. Deterministic tie-break on the mint string.
        extension = now / old_high - 1.0
        dominance = buy / max(sell, SOL // 20)
        depth = min(curve.real_quote_reserves / SOL, 60.0)
        score = dominance * (1.0 + 8.0 * extension) * (1.0 + depth / 40.0)
        scored.append((score, mint, cap, dominance, extension))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return scored


def on_batch(state, batch):
    global first_slot, batch_count
    slot = batch["slot"]
    if first_slot is None:
        first_slot = slot
    batch_count += 1

    # A rejected buy never became a round trip: hand the mint back to the
    # candidate pool after a short cooldown instead of counting it toward
    # the distinct-coin pace or banning it for the whole window.
    for fill in batch.get("fills", []):
        if fill.get("side") == "buy" and fill.get("status") == "rejected":
            traded_mints.discard(fill.get("mint"))
            positions_meta.pop(fill.get("mint"), None)
            cooldown_until[fill.get("mint")] = slot + 300

    touched, pre_high = ingest(state, batch)
    caps = state.hello["caps"]
    budget = caps["max_orders_per_batch"]
    tx = state.tx_fee_lamports()
    free = state.free_cash_lamports()

    orders = exit_orders(state, batch, budget)
    free -= tx * len(orders)

    slots_open = caps["max_open_positions"] - state.committed_position_count()
    buys = 0
    for score, mint, cap, dominance, extension in entry_candidates(
            state, batch, touched, pre_high):
        if buys >= MAX_BUYS_PER_BATCH or slots_open <= 0:
            break
        if len(orders) >= budget:
            break
        # Size with conviction: stronger flow and a cleaner breakout earn a
        # bigger stake, always inside the reserve cap and the cash on hand.
        conviction = 0.45 + 0.12 * min(dominance, 4.0) + 2.0 * min(extension, 0.15)
        stake = int(MAX_STAKE * min(conviction, 1.0))
        # Drawdown brake: mark held positions at curve price; if estimated
        # equity has sagged well under starting capital, trade half size
        # until it recovers, protecting the max-drawdown guardrail.
        equity = state.cash
        for held_mint, holding in state.positions.items():
            held_curve = state.curves.get(held_mint)
            if held_curve is not None and holding.token_amount > 0:
                equity += int(price_of(held_curve) * holding.token_amount)
        if equity < EQUITY_BRAKE:
            stake //= 2
        stake = max(MIN_STAKE, min(stake, cap))
        if free < stake + tx:
            stake = free - tx
            if stake < MIN_STAKE:
                break
        orders.append({
            "side": "buy",
            "mint": mint,
            "quote_lamports": stake,
            "max_slippage_bps": BUY_SLIPPAGE_BPS,
        })
        traded_mints.add(mint)
        positions_meta[mint] = Position(slot)
        free -= stake + tx
        slots_open -= 1
        buys += 1

    # Occasionally drop stale tapes so memory stays flat on a long window.
    if batch_count % 2000 == 0:
        stale = [m for m, c in coins.items()
                 if slot - c.last_slot > 40_000 and m not in state.positions]
        for mint in stale:
            del coins[mint]
    return orders


if __name__ == "__main__":
    makefun_bot.run(on_batch)
