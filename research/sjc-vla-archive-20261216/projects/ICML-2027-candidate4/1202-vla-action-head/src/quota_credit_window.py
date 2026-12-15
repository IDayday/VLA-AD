"""Run the public quota watcher and redeem the one specifically authorized December credit."""

import argparse
import asyncio
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from uuid import uuid4

sys.path.insert(0, "/mnt/workspace/codex-quota-monitor")
import watch

TASK = Path(__file__).resolve().parents[1]
RECORDS = TASK / "records"
STATE = RECORDS / "quota-dec06-window.json"
INTENT = RECORDS / "quota-dec06-redemption.private.json"
EVENTS = RECORDS / "quota-dec06-window-events.jsonl"
INVENTORY = RECORDS / "quota-dec06-reset-inventory.json"
SOCKET = Path(os.environ.get("CODEX_HOME") or watch.DEFAULT_CODEX_HOME) / "app-server-control/app-server-control.sock"
BEIJING = timezone(timedelta(hours=8))
TARGET_DATE = "2026-12-13"


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    temp = path.with_suffix(".pending")
    with temp.open("w") as output:
        os.fchmod(output.fileno(), 0o600)
        json.dump(record, output, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    temp.replace(path)


def event(kind, **items):
    row = dict(utc=utc(), event=kind, **items)
    with EVENTS.open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps(row), flush=True)


def choose(credits, fingerprint):
    matches = [card for card in credits if card.get("status") == "available"
               and card.get("resetType") == "codexRateLimits" and card.get("expiresAt") is not None
               and datetime.fromtimestamp(card["expiresAt"], BEIJING).date().isoformat() == TARGET_DATE
               and digest(card["id"]) == fingerprint]
    if len(matches) != 1:
        raise ValueError("The specified December 13 credit is unavailable or ambiguous")
    return matches[0]


def fresh_state():
    rows = [card for card in read(INVENTORY)["credits"]
            if card["status"] == "available" and card["kind"] == "codexRateLimits"
            and card["expires_beijing"] and card["expires_beijing"][:10] == TARGET_DATE]
    if len(rows) != 1:
        raise ValueError("The read-only inventory must identify exactly one authorized credit")
    return dict(phase="before_reset", threshold=1, created_utc=utc(), remaining=None,
                credit_sha256=rows[0]["identity_sha256"], expires_beijing=rows[0]["expires_beijing"])


async def read_limits(connection, number, details):
    result = await watch.rpc(connection, number, "account/rateLimits/read",
                             {"excludeResetCreditDetails": not details})
    return watch.weekly_sample(result), result.get("rateLimitResetCredits") or {}


def account_matches(state, sample):
    fingerprint = digest(sample.account_id) if sample.account_id else None
    if "account_sha256" in state and state["account_sha256"] != fingerprint:
        raise ValueError("Signed-in account changed")
    state["account_sha256"] = fingerprint


async def step(state):
    async with watch.unix_connect(str(SOCKET), close_timeout=1) as connection:
        await watch.rpc(connection, 1, "initialize", {"clientInfo": {"name": "candidate4_quota_window", "version": "1.0"}})
        await connection.send('{"jsonrpc":"2.0","method":"initialized"}')
        sample, _ = await read_limits(connection, 2, False)
        account_matches(state, sample)
        prev = state["remaining"]
        if prev != sample.remaining:
            event("reading", phase=state["phase"], remaining=sample.remaining, previous=prev)
        state.update(remaining=sample.remaining, last_sample_utc=utc(), resets_utc=sample.resets_at_utc)
        save(STATE, state)
        if state["phase"] == "after_reset":
            if sample.remaining <= 75:
                state.update(phase="wind_down", threshold=75)
                save(STATE, state)
                event("wind_down", remaining=sample.remaining, threshold=75)
            return
        if state["phase"] == "before_reset" and sample.remaining > 1:
            return
        sample, summary = await read_limits(connection, 3, True)
        account_matches(state, sample)
        cards = summary.get("credits") or []
        if state["phase"] == "before_reset":
            if sample.remaining > 1:
                return
            card = choose(cards, state["credit_sha256"])
            if INTENT.exists():
                intent = read(INTENT)
                if digest(intent["creditId"]) != state["credit_sha256"]:
                    raise ValueError("Previously prepared intent has a different credit")
            else:
                intent = dict(creditId=card["id"], idempotencyKey=str(uuid4()))
                save(INTENT, intent)
            state.update(phase="requested", trigger_remaining=sample.remaining,
                         before_available=summary.get("availableCount"), trigger_utc=utc())
            save(STATE, state)
            event("one_percent_trigger", remaining=sample.remaining, expires_beijing=state["expires_beijing"])
        if state["phase"] == "requested":
            intent = read(INTENT)
            if digest(intent["creditId"]) != state["credit_sha256"] or not intent["idempotencyKey"]:
                raise ValueError("Persisted transaction identity changed")
            available = any(card.get("status") == "available" and card.get("id") == intent["creditId"] for card in cards)
            if sample.remaining > 1:
                if (state.get("send_started_utc") and summary.get("credits") is not None and not available
                        and state.get("before_available") is not None
                        and summary.get("availableCount") == state["before_available"] - 1):
                    state.update(phase="after_reset", threshold=75, after_remaining=sample.remaining,
                                 remaining=sample.remaining, after_available=summary["availableCount"],
                                 verified_utc=utc(), outcome="observed_recovery_after_unacknowledged_send")
                    save(STATE, state)
                    event("reset_recovered_from_account_readback", before=state["trigger_remaining"],
                          after=sample.remaining, credit_no_longer_available=True, next_threshold=75)
                return
            if not available and not state.get("send_started_utc"):
                raise ValueError("The targeted credit disappeared before the request")
            # A definite ineligible response can be tried again on an actually changed weekly reading.
            if state.get("ineligible_at") == sample.remaining:
                return
            state["send_started_utc"] = state.get("send_started_utc") or utc()
            save(STATE, state)
            answer = await watch.rpc(connection, 4, "account/rateLimitResetCredit/consume", intent)
            outcome = answer.get("outcome")
            if outcome == "nothingToReset":
                state["ineligible_at"] = sample.remaining
                save(STATE, state)
                event("not_yet_eligible", remaining=sample.remaining)
                return
            if outcome not in ("reset", "alreadyRedeemed"):
                raise ValueError("Selected credit redemption returned " + str(outcome))
            state.update(phase="verify_reset", outcome=outcome, acknowledged_utc=utc())
            save(STATE, state)
            event("redemption_acknowledged", outcome=outcome)
        if state["phase"] == "verify_reset":
            after, inventory = await read_limits(connection, 5, True)
            account_matches(state, after)
            if after.remaining <= state["trigger_remaining"]:
                return
            state.update(phase="after_reset", threshold=75, after_remaining=after.remaining,
                         remaining=after.remaining, after_available=inventory.get("availableCount"),
                         verified_utc=utc(), resets_utc=after.resets_at_utc)
            save(STATE, state)
            event("reset_verified", before=state["trigger_remaining"], after=after.remaining,
                  available_before=state["before_available"], available_after=state["after_available"],
                  expires_beijing=state["expires_beijing"], next_threshold=75)


def stop_child(proc):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


async def supervise():
    state = read(STATE) if STATE.exists() else fresh_state()
    child = None
    threshold = None
    failures = 0
    with (RECORDS / "quota-dec06-public.log").open("a") as public_log:
        try:
            while state["phase"] != "wind_down":
                if child is None or child.poll() is not None or threshold != state["threshold"]:
                    stop_child(child)
                    threshold = state["threshold"]
                    child = subprocess.Popen([sys.executable, "-u", "-B", watch.__file__, "--threshold", str(threshold)],
                                             cwd=TASK, stdout=public_log, stderr=public_log)
                    event("public_monitor_started", threshold=threshold, pid=child.pid)
                try:
                    await asyncio.wait_for(step(state), timeout=45)
                    failures = 0
                except (OSError, TimeoutError, watch.QueryError, watch.WebSocketException) as exc:
                    failures += 1
                    if failures in (3, 10) or failures % 60 == 0:
                        event("query_or_transport_failed", count=failures, kind=type(exc).__name__)
                if state["phase"] == "wind_down":
                    break
                if threshold != state["threshold"]:
                    continue
                interval = 10 if state.get("remaining") in (0, 1, 2) and state["phase"] != "after_reset" else 60
                await asyncio.sleep(interval)
        finally:
            stop_child(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        state = fresh_state()
        assert state["threshold"] == 1 and state["expires_beijing"].startswith(TARGET_DATE)
        print("Designated card", state["expires_beijing"], "pre/post-reset thresholds", 1, 75)
        return
    with (RECORDS / "quota-dec06-window.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(143))
        try:
            asyncio.run(supervise())
        except ValueError as error:
            event("needs_attention", reason=str(error))
            raise


if __name__ == "__main__":
    main()
