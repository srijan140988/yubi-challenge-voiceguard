"""Training-time data augmentation: generic synonym substitution + surface noise.

Applied ONLY to the TRAIN bank. The synonym lists are general English domain
vocabulary (collections / telephony), not copies of HOLDOUT sentences; see
SUBMISSION.md for the caveat that one author wrote both banks.
"""
from __future__ import annotations

import random
import re

SYNONYMS = {
    # telephony / opt-out
    "calling": ["phoning", "ringing", "contacting", "bothering"],
    "call": ["phone", "ring", "contact", "dial"],
    "stop": ["quit", "cease", "end"],
    "don't": ["do not", "never"],
    "remove": ["delete", "take", "drop"],
    "list": ["database", "records", "calling list"],
    "any more": ["anymore", "further"],
    "again": ["ever again", "anymore"],
    # handoff
    "real person": ["live person", "actual human", "someone real", "live representative"],
    "human agent": ["live agent", "person", "human representative", "real agent"],
    "manager": ["supervisor", "senior officer", "team lead"],
    "talk": ["speak", "chat"],
    "speak": ["talk"],
    # coercion
    "police": ["cops", "officers", "authorities"],
    "arrest": ["lock you up", "detain", "take you away"],
    "jail": ["prison", "lockup"],
    "family": ["relatives", "kids", "wife", "parents"],
    "employer": ["boss", "manager", "company", "colleagues"],
    "house": ["home", "door", "workplace", "office"],
    "ruined": ["destroyed", "wrecked", "finished"],
    "destroy": ["wreck", "ruin", "trash"],
    "useless": ["worthless", "pathetic", "good-for-nothing"],
    "shameless": ["disgraceful", "pathetic"],
    "cheater": ["fraud", "crook", "thief"],
    "everyone": ["the whole world", "all your contacts", "the neighbourhood"],
    # hardship
    "pause": ["hold", "suspend", "freeze"],
    "restructuring": ["rescheduling", "revision"],
    "lower": ["smaller", "reduced"],
    "payment holiday": ["break from payments", "temporary hold on payments"],
    "relief plan": ["support plan", "assistance plan"],
    "defer": ["postpone", "delay"],
    # vulnerability
    "lost my job": ["got fired", "was let go", "lost my employment"],
    "hospital": ["the ICU", "hospitalised", "admitted"],
    "passed away": ["died", "expired"],
    "no income": ["no salary", "no earnings", "no money coming in"],
    "medical emergency": ["health crisis", "serious illness"],
}
_KEYS = sorted(SYNONYMS, key=len, reverse=True)


def augment(r: random.Random, text: str, p: float = 0.5) -> str:
    t = text
    for k in _KEYS:
        if re.search(r"\b" + re.escape(k) + r"\b", t, flags=re.I) and r.random() < p:
            t = re.sub(r"\b" + re.escape(k) + r"\b", r.choice(SYNONYMS[k]), t, count=1, flags=re.I)
    if r.random() < 0.4:
        t = re.sub(r"[.,!?;:]", "", t).lower()
    if r.random() < 0.2:
        ws = t.split()
        if len(ws) > 4:
            del ws[r.randrange(len(ws))]          # ASR-style word drop
            t = " ".join(ws)
    return t
