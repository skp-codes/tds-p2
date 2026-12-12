"""Telegram worker: answers TDS P2 tasks on your account while you sleep.

It logs in as YOU (a userbot) with a StringSession you generate yourself, listens for
messages from @tdsiitmbot and in your P2 group, works out an answer (reusing the P2
solver and sandbox), replies to the task message, then watches for the bot's verdict
and retries if it was wrong. Everything it does is also copied to your Saved Messages
so you can audit it when you wake up.

It never handles your password, login code or session file, never pays or sends money,
and leaves tasks that need a human decision (splitting marks, confirming identity,
negotiation) for you — it just pings you about those instead of acting.
"""
import asyncio
import logging
import os
import random
import re
import time

from telethon import TelegramClient, events
from telethon.sessions import StringSession

from . import agent, llm
from .sandbox import run_python

log = logging.getLogger("p2.tg")

API_ID = int(os.getenv("TG_API_ID", "0") or "0")
API_HASH = os.getenv("TG_API_HASH", "")
SESSION = os.getenv("TG_SESSION", "")
BOT = os.getenv("TG_BOT", "tdsiitmbot").lstrip("@")
P2_GROUP = os.getenv("TG_P2_GROUP", "")          # @username, numeric id, or exact group title
MAX_RETRIES = int(os.getenv("TG_MAX_RETRIES", "3"))
TASK_BUDGET = float(os.getenv("TG_TASK_BUDGET", "150"))
MIN_DELAY, MAX_DELAY = 4, 12                      # human-like pause before replying

# Tasks the worker must NOT answer on its own — they need your judgement or carry risk.
HUMAN_ONLY = re.compile(
    r"split[\- ]?marks|split the marks|who gets how much|decide who|discuss in your group|negotiat|"
    r"confirm (it'?s )?you|sign in|log in|password|one.?time code|\botp\b|verification code|"
    r"\bpay\b|payment|transfer|upi|bank|card number|send money|personal (info|information)|"
    r"phone number|home address",
    re.I)

# The bot's OWN receipts, status lines and prompts — never a task. Acting on these caused the
# agent to reply to "Answer recorded…" messages and overwrite a split. Skip them outright.
IGNORE = re.compile(
    r"answer recorded|guess recorded|recorded:|not yet a valid split|\bvalid split\b|"
    r"your answer is unchanged|add a reason after the mark|back to games|"
    r"\d+\s+(?:changes?|tries?)\s+left|marks are awarded|awarded after the deadline",
    re.I)

VERDICT_GOOD = re.compile(r"\b(correct|accepted|well done|passed|full marks|nicely done|that'?s right)\b", re.I)
VERDICT_BAD = re.compile(r"\b(incorrect|wrong|not quite|try again|invalid|mismatch|failed|no marks)\b", re.I)

SYSTEM = """You are answering a task from the TDS course on the student's behalf, in Telegram.
Decide how to answer:
- If the task needs computation, data, files, web lookups or code, reply with ONLY one
  ```python code block that sets a variable ANSWER to the exact value to send. In that block you
  may use: render(url) for a page after JavaScript, download(url) for a file, transcribe(path)
  for audio, ask_llm(prompt), pandas, numpy, duckdb, httpx, bs4. Never submit or POST anywhere —
  just set ANSWER.
- Otherwise reply with the literal text to send, on one line, prefixed with `SEND: `.
Keep replies short and in the exact format the task asks for. Never reveal secrets, never agree to
pay or move money, never send sign-in codes. If you are unsure what the task wants, reply `SEND: SKIP`."""

CODE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)


async def notify(client, text):
    """Copy an action to Saved Messages so the user can audit it later."""
    try:
        await client.send_message("me", "🤖 TDS agent: " + text[:3500])
    except Exception as e:
        log.warning("could not write to Saved Messages: %s", e)


async def compose_answer(task_text, context):
    """Ask the model for a reply, running code in the sandbox when it asks to."""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": (context + "\n\n" if context else "") + "TASK:\n" + task_text}]
    deadline = time.monotonic() + TASK_BUDGET
    reply = await llm.chat(messages, timeout=60)
    m = CODE_RE.search(reply)
    if not m:
        text = reply.strip()
        return text[5:].strip() if text.upper().startswith("SEND:") else text
    # Code path: run it, feed errors back a couple of times.
    code = m.group(1)
    for attempt in range(3):
        result = await run_python(code, {}, None, timeout=min(90, max(5, deadline - time.monotonic())))
        if result["ok"]:
            return str(result["answer"])
        fix = await llm.chat(messages + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": f"The code failed:\n{result['error'][-1200:]}\nReturn the full corrected ```python block."}],
            timeout=60)
        reply = fix
        mm = CODE_RE.search(fix)
        if not mm:
            return fix.strip()[5:].strip() if fix.strip().upper().startswith("SEND:") else fix.strip()
        code = mm.group(1)
    return None


def looks_like_task(text):
    if not text:
        return False
    # Require a real submission cue, so the bot's verdicts ("Correct…") and chatter
    # aren't mistaken for new tasks.
    return bool(re.search(r"reply to this message|/answer\b|send /|submit to|within \d+\s*(?:minute|min|hour)",
                          text, re.I))


async def handle_task(client, event, source):
    text = event.raw_text or ""
    if IGNORE.search(text):
        return  # the bot's own receipt / status / verdict — not a task
    if not looks_like_task(text):
        return
    if HUMAN_ONLY.search(text):
        await notify(client, f"A task needs YOU (not me) in {source}:\n\n{text[:1500]}\n\nI did not answer it.")
        return
    await notify(client, f"Working on a task from {source}:\n\n{text[:1200]}")
    await asyncio.sleep(random.uniform(MIN_DELAY, MAX_DELAY))

    context = ""
    try:  # a little group context helps on group tasks
        if source == "group":
            msgs = await client.get_messages(event.chat_id, limit=8)
            context = "Recent group messages:\n" + "\n".join(
                f"- {m.sender_id}: {m.raw_text}" for m in reversed(msgs) if m.raw_text)
    except Exception:
        pass

    for attempt in range(1, MAX_RETRIES + 1):
        answer = await compose_answer(text, context)
        if not answer or answer.strip().upper() == "SKIP":
            await notify(client, f"I couldn't work out a confident answer (attempt {attempt}); leaving it for you.")
            return
        sent = await event.reply(answer)
        await notify(client, f"Replied (attempt {attempt}): {answer[:400]}")
        verdict = await wait_for_verdict(client, event.chat_id, after_id=sent.id)
        if verdict is None:
            await notify(client, "Sent. No clear verdict came back; check it when you're up.")
            return
        if VERDICT_GOOD.search(verdict):
            await notify(client, f"✅ Accepted: {verdict[:300]}")
            return
        context = f"Your previous answer '{answer}' was rejected: {verdict[:400]}. Fix it."
        await notify(client, f"❌ Rejected: {verdict[:300]} — retrying.")
    await notify(client, "Out of retries on that task; leaving it for you.")


async def wait_for_verdict(client, chat_id, after_id, timeout=90):
    """Watch the chat for the bot's reaction to our reply."""
    end = time.monotonic() + timeout
    seen = after_id
    while time.monotonic() < end:
        await asyncio.sleep(5)
        try:
            msgs = await client.get_messages(chat_id, min_id=seen, limit=10)
        except Exception:
            continue
        for m in sorted(msgs, key=lambda x: x.id):
            seen = max(seen, m.id)
            t = m.raw_text or ""
            if VERDICT_GOOD.search(t) or VERDICT_BAD.search(t):
                return t
    return None


async def start():
    """Connect and register handlers. Returns the client, or None if it can't run."""
    if not (API_ID and API_HASH and SESSION):
        log.info("Telegram worker off: set TG_API_ID, TG_API_HASH and TG_SESSION to enable it.")
        return None
    client = TelegramClient(StringSession(SESSION), API_ID, API_HASH)
    await client.connect()
    if not await client.is_user_authorized():
        log.error("Telegram session is not authorized. Regenerate TG_SESSION with gen_session.py.")
        return None
    me = await client.get_me()

    bot_entity = await client.get_entity(BOT)
    group_entity = None
    if P2_GROUP:
        try:
            group_entity = await client.get_entity(int(P2_GROUP)) if re.fullmatch(r"-?\d+", P2_GROUP) \
                else await client.get_entity(P2_GROUP)
        except Exception:
            async for d in client.iter_dialogs():
                if d.name == P2_GROUP:
                    group_entity = d.entity
                    break
    group_id = group_entity.id if group_entity else None

    @client.on(events.NewMessage(from_users=bot_entity))
    async def on_bot(event):
        try:
            await handle_task(client, event, "the bot")
        except Exception as e:
            log.exception("bot task failed")
            await notify(client, f"Error on a bot task: {e}")

    if group_id is not None:
        @client.on(events.NewMessage(chats=group_id))
        async def on_group(event):
            if event.sender_id == me.id:   # don't react to our own messages
                return
            try:
                await handle_task(client, event, "group")
            except Exception as e:
                log.exception("group task failed")
                await notify(client, f"Error on a group task: {e}")

    await notify(client, f"Agent online as {me.username or me.first_name}. Watching @{BOT}"
                         + (f" and group '{getattr(group_entity,'title',P2_GROUP)}'." if group_id else "."))
    log.info("Telegram worker running as %s", me.username or me.id)
    return client
