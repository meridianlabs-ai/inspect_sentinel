from pydantic import TypeAdapter

from ._state import Conversation

_CONVERSATION = TypeAdapter(Conversation)


def write_conversation(conversation: Conversation) -> bytes:
    """A conversation as the JSON it is saved as, which `read_conversation` reads back. Each message it keeps is written once, in its pool."""
    return _CONVERSATION.dump_json(conversation)


def read_conversation(written: bytes) -> Conversation:
    """The conversation that `write_conversation` wrote: equal to the one written, and written again as the same JSON."""
    return _CONVERSATION.validate_json(written)
