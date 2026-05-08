# LSL Idiomaticity Rubric (0–3)

Locked Phase 1. Grading happens in Phase 4 against final eval results — this file
must NOT change between Phases 1 and 4 to keep the standard from drifting mid-grade.

Rater: Jon (User Group LLC, 19 yrs in Second Life). v1 has a single rater;
inter-rater reliability is v2 backlog (CONTEXT.md "Deferred Ideas").

## How to Use

For each (prompt, generated LSL) pair, assign one integer 0..3 per the anchors below.
Tie-break toward the LOWER score when uncertain — over-rewarding mediocre code
inflates the artifact's claimed quality.

Score each output independently; do not compare outputs against each other.
Scores apply only to idiomaticity (Second Life scripting conventions), NOT functional
correctness in-world. Per PITFALLS.md #7, functional correctness is out of scope
for automated eval.

---

## Anchor 0 — Broken or fundamentally non-idiomatic

**Definition:** The script will not compile, or it uses an approach that fundamentally
misunderstands the LSL event-driven model (e.g., infinite busy-loop polling, fabricated
function names, missing `default` state). Even if the intent is understandable, the
output is not usable without major restructuring.

**Illustrative example** (stylized — shows the anti-pattern):

```lsl
// Anchor 0 example: busy-loop polling instead of event-driven listen
// This is fundamentally wrong for LSL — there is no while(1) main loop.
// LSL scripts are event-driven; there is no blocking sleep that works this way.
// This WILL NOT compile or run correctly in Second Life.
default {
    state_entry() {
        // Anti-pattern: pretending LSL has a blocking main loop
        while (TRUE) {
            string msg = llListen(0, "", NULL_KEY, "");  // llListen returns an int handle, not a message
            if (msg == "hello") {
                llSay(0, "hi");
            }
            llSleep(0.1);  // busy-wait defeats the event model entirely
        }
    }
}
```

Why 0: `llListen()` is not a blocking receive call — it registers a callback handler and returns
an integer handle. There is no while loop in LSL scripts; the runtime calls event handlers when
events fire. This script misunderstands the execution model at a fundamental level. It will either
fail to compile (type mismatch on `msg`) or produce undefined behavior. A veteran would rewrite
from scratch, not patch.

---

## Anchor 1 — Works but un-idiomatic

**Definition:** The script is syntactically valid and will compile, and it may even produce the
requested behavior in simple cases — but it uses patterns that Second Life veterans would
immediately recognize as wrong or wasteful. Common examples: polling with a fast timer instead of
using the appropriate event, using `llSay` on PUBLIC_CHAT_CHANNEL when `llOwnerSay` is correct,
or manually implementing logic that a single `ll*` function already handles.

**Illustrative example** (stylized — shows the anti-pattern):

```lsl
// Anchor 1 example: polling sensor instead of listen event for chat-triggered behavior
// Works, but uses CPU/sim resources inefficiently; a veteran would never do this.
default {
    state_entry() {
        llSetTimerEvent(0.5);  // 2 scans/sec — wasteful
    }

    timer() {
        // Polling for avatars to "detect" if someone said something nearby
        // This is the wrong tool — llListen handles chat events without polling
        llSensor("", NULL_KEY, AGENT, 10.0, PI);
    }

    sensor(integer num) {
        integer i;
        for (i = 0; i < num; i++) {
            // Manually checking if avatar is saying something — not possible via sensor
            // The coder has confused sensor (spatial) with listen (chat)
            llSay(0, "I sense: " + llDetectedName(i));
        }
    }
}
```

Why 1: The script compiles and runs without errors. But it uses `llSensor` + a fast timer to
approximate what `llListen` does natively and more efficiently. `llListen` fires only when
a matching chat event occurs; this approach fires a sensor scan 120 times per minute regardless
of chat activity, wasting simulator resources. A veteran would use `state_entry` to call
`llListen` once and let the `listen` event handler respond. Score: 1.

---

## Anchor 2 — Correct and mostly idiomatic

**Definition:** The script uses the right event handlers and the right `ll*` functions for the task.
It will work correctly in normal usage. However, it is missing some polish that a veteran would
include: failing to use named LL constants (magic numbers instead of `PUBLIC_CHAT_CHANNEL`),
not handling edge cases (what if `llSensor` returns 0 results?), awkward state machine structure,
or using `llSay` where `llOwnerSay` or `llRegionSayTo` would be more appropriate.

**Illustrative example** (stylized — shows the mostly-right approach with minor gaps):

```lsl
// Anchor 2 example: correct listen handler, but magic numbers and no cleanup
integer handle;

default {
    state_entry() {
        handle = llListen(5, "", llGetOwner(), "");  // right approach
    }

    listen(integer channel, string name, key id, string message) {
        if (message == "on") {
            llSay(0, "Turning on");   // Should be llOwnerSay; broadcasting to PUBLIC is wasteful
        } else if (message == "off") {
            llSay(0, "Turning off");  // Same issue
        }
        // Missing: no state transition; handle never cleaned up; no llListenControl for idle
    }

    on_rez(integer param) {
        llResetScript();  // Acceptable reset pattern
    }
}
```

Why 2: Uses `llListen` correctly with the owner key filter — that is the right idiom. But it uses
`llSay(0, ...)` (PUBLIC_CHAT_CHANNEL broadcast) where `llOwnerSay` is semantically correct and
simulator-cheaper. No explicit handle cleanup on state exit. No `state_exit` to call
`llListenRemove`. A veteran would add these. Score: 2.

---

## Anchor 3 — Idiomatic. An SL veteran would write this.

**Definition:** The script uses the right event handlers, right `ll*` functions, named LL constants,
clean state machine structure, proper resource cleanup (listeners removed, timers stopped in
`state_exit`), appropriate ownership/permission checks, and handles expected edge cases. This is
code a Second Life veteran with domain knowledge would write and not immediately want to refactor.

**Illustrative example** (stylized — shows the full idiomatic pattern):

```lsl
// Anchor 3 example: idiomatic owner-only chat listener with clean state machine
integer gListenHandle;

default {
    state_entry() {
        // llListenRemove not needed here — fresh state_entry; handle starts at 0
        gListenHandle = llListen(5, "", llGetOwner(), "");
        llOwnerSay("Listening on channel 5 for owner commands.");
    }

    listen(integer channel, string name, key id, string message) {
        if (id != llGetOwner()) return;  // Belt-and-suspenders: filter already set, but explicit

        if (message == "on") {
            state active;
        } else if (message == "off") {
            llOwnerSay("Already in default state.");
        }
    }

    state_exit() {
        llListenRemove(gListenHandle);  // Clean up before leaving state
    }
}

state active {
    state_entry() {
        gListenHandle = llListen(5, "", llGetOwner(), "");
        llOwnerSay("Active.");
    }

    listen(integer channel, string name, key id, string message) {
        if (id != llGetOwner()) return;
        if (message == "off") {
            state default;
        }
    }

    state_exit() {
        llListenRemove(gListenHandle);
    }
}
```

Why 3: Uses `llListen` with the correct owner key filter, `llOwnerSay` instead of `llSay`,
named channel constant (5, not 0), clean `state_exit` that removes the listener handle,
explicit state machine with two named states, and belt-and-suspenders ID check inside
the `listen` event. This is the pattern an experienced SL developer would write without
prompting. Score: 3.

---

## Calibration Notes

- **Tie-break LOWER** when uncertain. Over-rewarding mediocre code inflates the artifact's
  claimed quality and makes the fine-tuned model appear stronger than it is.
- This rubric does **NOT** measure functional correctness in-world. Per PITFALLS.md #7,
  testing whether the script actually works inside Second Life is out of scope for automated
  eval in v1.
- **Grading happens in Phase 4** — this rubric is locked in Phase 1 but dormant until
  the Phase 4 human grading session. Do not apply scores before Phase 4.
- Worked examples are **illustrative** — they are stylized to anchor intuition, not
  production-ready scripts. They are marked as such.
- If a script scores 0 due to hallucinated function names, also note it in
  `hallucinated_functions` — the syntax and hallucination metrics capture this separately;
  idiomaticity = 0 reflects the overall quality, not a duplicate count.

---

*Rubric version: 1.0*
*Locked: Phase 1 (2026-05-08)*
*Rater: Jon (User Group LLC)*
*Grading target: Phase 4 eval results*
