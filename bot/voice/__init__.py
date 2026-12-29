"""Discord voice: wake-word detection, conversation state machine, DeepSeek speech.

``session`` is deliberately not imported here: it pulls in the Discord voice
receive extension and is only needed when a voice session is started.
"""

from .dialog import (
    AssembledUtterance,
    ConversationDirector,
    Utterance,
    UtteranceAssembler,
    VoiceDecision,
)
from .wake import detect_wake_word, normalize_text

__all__ = [
    "AssembledUtterance",
    "ConversationDirector",
    "Utterance",
    "UtteranceAssembler",
    "VoiceDecision",
    "detect_wake_word",
    "normalize_text",
]
