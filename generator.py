"""Synthetic support-ticket generator with a planted domain shift.

Two distributions over the same 4 intents (billing / technical / account /
shipping):

- SOURCE ("pretraining" distribution): a general support desk.
- TARGET (fine-tuning distribution): a payments-heavy product desk where
  three ambiguous phrases change meaning. In the source desk they were
  labelled one way; in the target desk the SAME phrases belong to a
  different intent. A model pretrained on the source therefore fails on
  the target in a specific, measurable way — that gap is what the LoRA
  fine-tune has to close, and the eval harness measures whether it did.

The shift phrases (phrase -> source intent, target intent):
  "card declined"      technical -> billing
  "charged twice"      technical -> billing
  "locked out"         technical -> account

Everything is synthetic, generated from templates with a fixed seed.
No real tickets, no real text from any support system.
"""
import random

INTENTS = ["billing", "technical", "account", "shipping"]
INTENT_ID = {name: i for i, name in enumerate(INTENTS)}

# Unambiguous per-intent phrases (same meaning in both distributions).
CORE_PHRASES = {
    "billing": [
        "my invoice total looks wrong",
        "refund for last month please",
        "why is there a fee on my bill",
        "update my payment method",
        "question about my subscription price",
        "receipt does not match the charge",
        "cancel my paid plan and refund me",
        "discount code was not applied to my bill",
    ],
    "technical": [
        "the app crashes when i open it",
        "page keeps loading forever",
        "error 500 on the dashboard",
        "the export button does nothing",
        "videos will not play in the player",
        "search returns no results at all",
        "the integration times out every time",
        "screen freezes after the update",
    ],
    "account": [
        "change the email on my profile",
        "delete my account permanently",
        "merge my two profiles into one",
        "update my display name",
        "add a teammate to my workspace",
        "my role should be admin not viewer",
        "close the account for a former employee",
        "change my notification preferences",
    ],
    "shipping": [
        "my package has not arrived yet",
        "tracking number shows no movement",
        "delivery went to the wrong address",
        "the box arrived damaged",
        "change the delivery date please",
        "where is my order right now",
        "return label for my parcel please",
        "customs is holding my shipment",
    ],
}

# Phrases whose intent FLIPS between source and target.
SHIFT_PHRASES = {
    "card declined": ("technical", "billing"),
    "charged twice": ("technical", "billing"),
    "locked out": ("technical", "account"),
}

FILLERS = [
    "hi there", "hello", "please help", "urgent", "thanks in advance",
    "this is frustrating", "second time asking", "need this fixed today",
    "", "", "",
]


def _make_ticket(rng, intent, phrase):
    filler = rng.choice(FILLERS)
    text = f"{filler} {phrase}".strip()
    return {"text": text, "intent": intent}


def generate(split, seed, n_core_per_intent, n_shift):
    """split: 'source' or 'target'. Returns a shuffled list of tickets.

    n_shift tickets are drawn from the shift phrases and labelled with the
    split's intent for that phrase; the rest are core-phrase tickets.
    """
    if split not in ("source", "target"):
        raise ValueError(f"unknown split {split!r}")
    rng = random.Random(seed)
    tickets = []
    for intent, phrases in CORE_PHRASES.items():
        for _ in range(n_core_per_intent):
            tickets.append(_make_ticket(rng, intent, rng.choice(phrases)))
    shift_items = list(SHIFT_PHRASES.items())
    for _ in range(n_shift):
        phrase, (src_intent, tgt_intent) = rng.choice(shift_items)
        intent = src_intent if split == "source" else tgt_intent
        tickets.append(_make_ticket(rng, intent, phrase))
    rng.shuffle(tickets)
    return tickets


def source_train(seed=101):
    return generate("source", seed, n_core_per_intent=150, n_shift=90)


def target_train(seed=202):
    return generate("target", seed, n_core_per_intent=45, n_shift=60)


def target_test(seed=303):
    return generate("target", seed, n_core_per_intent=60, n_shift=80)


def target_test_shift_only(seed=404):
    """Held-out tickets built ONLY from shift phrases (target labels)."""
    rng = random.Random(seed)
    tickets = []
    for phrase, (_, tgt_intent) in SHIFT_PHRASES.items():
        for _ in range(25):
            tickets.append(_make_ticket(rng, tgt_intent, phrase))
    rng.shuffle(tickets)
    return tickets


def source_test(seed=505):
    return generate("source", seed, n_core_per_intent=60, n_shift=80)


def source_test_core_only(seed=606):
    """Source-distribution tickets with NO shift phrases: pure retention."""
    return generate("source", seed, n_core_per_intent=80, n_shift=0)
