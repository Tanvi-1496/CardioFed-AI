"""An in-process Flower ``Grid``.

Flower's own simulation engine needs Ray, which Flower does not install on Windows with
Python 3.13 or later. Strategies only ever talk to a ``Grid``, so this class hands their
messages straight to the ClientApp, one hospital at a time. The strategies, the message types
and the ClientApp interface are Flower's own.
"""

import itertools
import logging
import time
from collections.abc import Iterable

from flwr.app import Context, Error, Message, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid
from flwr.supercore.task_identity import TaskIdentity

log = logging.getLogger("cardiofed")


class InProcessGrid(Grid):
    def __init__(self, client_app: ClientApp, node_configs: list[dict], run_config: dict):
        # Flower's runtimes set this when they start a task, and messages cannot be built
        # without it. It is not public API, hence the narrow flwr pin in requirements.txt.
        TaskIdentity.run_id, TaskIdentity.task_id, TaskIdentity.node_id = 1, 1, 0
        self._client_app = client_app
        # Every hospital has its own Context, hence its own private state between rounds.
        self._contexts = {
            node: Context(
                run_id=1,
                node_id=node,
                node_config=node_config,
                state=RecordDict(),
                run_config=run_config,
            )
            for node, node_config in enumerate(node_configs, start=1)
        }
        self._replies: dict[str, Message] = {}
        self._ids = (f"message-{number}" for number in itertools.count(1))
        self.bytes_down = 0  # model weights sent to hospitals
        self.bytes_up = 0  # model weights returned by hospitals

    def set_run(self, run) -> None:
        raise NotImplementedError("an in-process grid serves a single run")

    @property
    def run(self):
        raise NotImplementedError("an in-process grid serves a single run")

    def create_message(self, content, message_type, dst_node_id, group_id, ttl=None) -> Message:
        return Message(content, dst_node_id, message_type, ttl=ttl, group_id=group_id)

    def get_node_ids(self) -> Iterable[int]:
        return list(self._contexts)

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        sent = []
        for message in messages:
            # Strategies match replies to requests by this id, which the transport assigns.
            message_id = next(self._ids)
            message.metadata.__dict__["_message_id"] = message_id
            self.bytes_down += _array_bytes(message)
            try:
                reply = self._client_app(message, self._contexts[message.metadata.dst_node_id])
            except Exception as error:  # reported as Flower does, so the strategy can react
                reason = f"{type(error).__name__}: {error}"
                log.exception("hospital node %d failed", message.metadata.dst_node_id)
                reply = Message(Error(code=0, reason=reason), reply_to=message)
            self.bytes_up += _array_bytes(reply)
            self._replies[message_id] = reply
            sent.append(message_id)
        return sent

    def pull_messages(self, reply_to_message_ids=None, *, message_ids=None) -> Iterable[Message]:
        wanted = reply_to_message_ids if reply_to_message_ids is not None else message_ids
        wanted = list(self._replies) if wanted is None else list(wanted)
        return [self._replies.pop(key) for key in wanted if key in self._replies]

    def send_and_receive(self, messages, *, timeout=None) -> Iterable[Message]:
        started = time.monotonic()
        replies = list(self.pull_messages(self.push_messages(messages)))
        if timeout is not None and time.monotonic() - started > timeout:
            raise TimeoutError(f"the hospitals took longer than {timeout:.0f} seconds")
        return replies


def _array_bytes(message: Message) -> int:
    if message.has_error():
        return 0
    return sum(record.count_bytes() for record in message.content.array_records.values())
