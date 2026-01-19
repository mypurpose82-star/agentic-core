"""
Multi-Agent Interface - Shared memory, negotiation, coordination

Enables multiple agents to work together through:
- Shared memory pools
- Message passing
- Negotiation protocols
- Coordination mechanisms
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Optional
import uuid
import threading
from queue import Queue, Empty


class MessageType(Enum):
    """Types of inter-agent messages."""
    BROADCAST = "broadcast"  # To all agents
    DIRECT = "direct"  # To specific agent
    REQUEST = "request"  # Request for action/info
    RESPONSE = "response"  # Response to request
    NEGOTIATE = "negotiate"  # Negotiation message
    COORDINATE = "coordinate"  # Coordination signal
    ALERT = "alert"  # Urgent notification


class NegotiationOutcome(Enum):
    """Outcome of a negotiation."""
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    COUNTER = "counter"
    PENDING = "pending"
    TIMEOUT = "timeout"


@dataclass
class AgentMessage:
    """Message between agents."""

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    sender_id: str = ""
    receiver_id: Optional[str] = None  # None for broadcast
    message_type: MessageType = MessageType.DIRECT
    content: Any = None
    timestamp: datetime = field(default_factory=datetime.now)

    # Request/Response tracking
    in_reply_to: Optional[str] = None
    requires_response: bool = False
    timeout_seconds: float = 30.0

    # Priority
    priority: int = 0  # Higher = more urgent

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    def create_response(self, content: Any) -> "AgentMessage":
        """Create a response to this message."""
        return AgentMessage(
            sender_id=self.receiver_id or "",
            receiver_id=self.sender_id,
            message_type=MessageType.RESPONSE,
            content=content,
            in_reply_to=self.id,
        )


@dataclass
class SharedMemoryEntry:
    """Entry in shared memory pool."""

    key: str
    value: Any
    owner_id: str
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    version: int = 1

    # Access control
    read_agents: Optional[list[str]] = None  # None = all can read
    write_agents: Optional[list[str]] = None  # None = only owner can write


class SharedMemoryPool:
    """
    Shared memory pool for multi-agent coordination.

    Allows agents to share information while respecting
    access controls and maintaining consistency.
    """

    def __init__(self):
        self._memory: dict[str, SharedMemoryEntry] = {}
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[Callable[[str, Any], None]]] = {}

    def write(
        self,
        key: str,
        value: Any,
        agent_id: str,
        read_agents: Optional[list[str]] = None,
        write_agents: Optional[list[str]] = None,
    ) -> bool:
        """
        Write to shared memory.

        Args:
            key: Memory key
            value: Value to store
            agent_id: Writing agent's ID
            read_agents: Agents allowed to read (None = all)
            write_agents: Agents allowed to write (None = owner only)

        Returns:
            True if successful
        """
        with self._lock:
            existing = self._memory.get(key)

            if existing:
                # Check write permission
                if existing.write_agents and agent_id not in existing.write_agents:
                    if agent_id != existing.owner_id:
                        return False

                # Update
                existing.value = value
                existing.updated_at = datetime.now()
                existing.version += 1

                if write_agents is not None:
                    existing.write_agents = write_agents
                if read_agents is not None:
                    existing.read_agents = read_agents

            else:
                # Create new entry
                self._memory[key] = SharedMemoryEntry(
                    key=key,
                    value=value,
                    owner_id=agent_id,
                    read_agents=read_agents,
                    write_agents=write_agents,
                )

            # Notify subscribers
            self._notify_subscribers(key, value)

            return True

    def read(self, key: str, agent_id: str) -> Optional[Any]:
        """
        Read from shared memory.

        Args:
            key: Memory key
            agent_id: Reading agent's ID

        Returns:
            Value if accessible, None otherwise
        """
        with self._lock:
            entry = self._memory.get(key)

            if entry is None:
                return None

            # Check read permission
            if entry.read_agents and agent_id not in entry.read_agents:
                return None

            entry.access_count += 1
            return entry.value

    def delete(self, key: str, agent_id: str) -> bool:
        """Delete entry (owner only)."""
        with self._lock:
            entry = self._memory.get(key)

            if entry is None:
                return False

            if entry.owner_id != agent_id:
                return False

            del self._memory[key]
            return True

    def subscribe(self, key: str, callback: Callable[[str, Any], None]) -> None:
        """Subscribe to changes on a key."""
        with self._lock:
            if key not in self._subscribers:
                self._subscribers[key] = []
            self._subscribers[key].append(callback)

    def _notify_subscribers(self, key: str, value: Any) -> None:
        """Notify subscribers of a change."""
        subscribers = self._subscribers.get(key, [])
        for callback in subscribers:
            try:
                callback(key, value)
            except Exception:
                pass  # Don't let subscriber errors affect memory pool

    def get_keys(self, agent_id: str) -> list[str]:
        """Get all keys accessible to an agent."""
        with self._lock:
            accessible = []
            for key, entry in self._memory.items():
                if entry.read_agents is None or agent_id in entry.read_agents:
                    accessible.append(key)
            return accessible


class MessageBus:
    """Message bus for inter-agent communication."""

    def __init__(self):
        self._queues: dict[str, Queue] = {}
        self._broadcast_subscribers: list[Callable[[AgentMessage], None]] = []
        self._lock = threading.Lock()

    def register_agent(self, agent_id: str) -> None:
        """Register an agent with the message bus."""
        with self._lock:
            if agent_id not in self._queues:
                self._queues[agent_id] = Queue()

    def unregister_agent(self, agent_id: str) -> None:
        """Unregister an agent."""
        with self._lock:
            if agent_id in self._queues:
                del self._queues[agent_id]

    def send(self, message: AgentMessage) -> bool:
        """Send a message."""
        with self._lock:
            if message.message_type == MessageType.BROADCAST:
                # Send to all agents
                for agent_id, queue in self._queues.items():
                    if agent_id != message.sender_id:
                        queue.put(message)

                # Notify broadcast subscribers
                for subscriber in self._broadcast_subscribers:
                    try:
                        subscriber(message)
                    except Exception:
                        pass

                return True

            else:
                # Direct message
                if message.receiver_id not in self._queues:
                    return False

                self._queues[message.receiver_id].put(message)
                return True

    def receive(
        self,
        agent_id: str,
        timeout: Optional[float] = None,
    ) -> Optional[AgentMessage]:
        """
        Receive a message for an agent.

        Args:
            agent_id: Agent's ID
            timeout: Timeout in seconds (None = non-blocking)

        Returns:
            Message or None if no message available
        """
        queue = self._queues.get(agent_id)
        if queue is None:
            return None

        try:
            return queue.get(block=timeout is not None, timeout=timeout)
        except Empty:
            return None

    def subscribe_broadcast(
        self,
        callback: Callable[[AgentMessage], None],
    ) -> None:
        """Subscribe to all broadcast messages."""
        with self._lock:
            self._broadcast_subscribers.append(callback)


class NegotiationProtocol:
    """Protocol for agent negotiation."""

    def __init__(self, message_bus: MessageBus):
        self._bus = message_bus
        self._active_negotiations: dict[str, dict] = {}

    def propose(
        self,
        proposer_id: str,
        responder_id: str,
        proposal: Any,
        timeout: float = 30.0,
    ) -> tuple[NegotiationOutcome, Any]:
        """
        Make a proposal to another agent.

        Args:
            proposer_id: Proposing agent's ID
            responder_id: Responding agent's ID
            proposal: The proposal content
            timeout: Timeout for response

        Returns:
            Tuple of (outcome, response_content)
        """
        negotiation_id = str(uuid.uuid4())

        message = AgentMessage(
            sender_id=proposer_id,
            receiver_id=responder_id,
            message_type=MessageType.NEGOTIATE,
            content={"negotiation_id": negotiation_id, "proposal": proposal},
            requires_response=True,
            timeout_seconds=timeout,
        )

        self._active_negotiations[negotiation_id] = {
            "proposer": proposer_id,
            "responder": responder_id,
            "proposal": proposal,
            "status": NegotiationOutcome.PENDING,
        }

        self._bus.send(message)

        # Wait for response (simplified - real impl would use async)
        import time
        start = time.time()

        while time.time() - start < timeout:
            response = self._bus.receive(proposer_id, timeout=1.0)
            if response and response.in_reply_to == message.id:
                outcome = response.content.get("outcome", NegotiationOutcome.REJECTED)
                return outcome, response.content.get("counter_proposal")

            time.sleep(0.1)

        return NegotiationOutcome.TIMEOUT, None

    def respond(
        self,
        responder_id: str,
        negotiation_id: str,
        accept: bool,
        counter_proposal: Optional[Any] = None,
    ) -> None:
        """
        Respond to a negotiation proposal.

        Args:
            responder_id: Responding agent's ID
            negotiation_id: ID of the negotiation
            accept: Whether to accept
            counter_proposal: Counter-proposal if not accepting
        """
        negotiation = self._active_negotiations.get(negotiation_id)
        if not negotiation:
            return

        if accept:
            outcome = NegotiationOutcome.ACCEPTED
        elif counter_proposal:
            outcome = NegotiationOutcome.COUNTER
        else:
            outcome = NegotiationOutcome.REJECTED

        negotiation["status"] = outcome

        message = AgentMessage(
            sender_id=responder_id,
            receiver_id=negotiation["proposer"],
            message_type=MessageType.RESPONSE,
            content={
                "negotiation_id": negotiation_id,
                "outcome": outcome,
                "counter_proposal": counter_proposal,
            },
        )

        self._bus.send(message)


class MultiAgentInterface:
    """
    Interface for multi-agent coordination.

    Provides shared memory, message passing, and negotiation
    capabilities for agent collaboration.
    """

    def __init__(self):
        self.shared_memory = SharedMemoryPool()
        self.message_bus = MessageBus()
        self.negotiation = NegotiationProtocol(self.message_bus)
        self._agents: dict[str, dict[str, Any]] = {}

    def register_agent(
        self,
        agent_id: str,
        capabilities: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Register an agent with the interface."""
        self._agents[agent_id] = {
            "capabilities": capabilities or [],
            "metadata": metadata or {},
            "registered_at": datetime.now(),
        }
        self.message_bus.register_agent(agent_id)

    def unregister_agent(self, agent_id: str) -> None:
        """Unregister an agent."""
        if agent_id in self._agents:
            del self._agents[agent_id]
        self.message_bus.unregister_agent(agent_id)

    def find_agents(
        self,
        capability: Optional[str] = None,
    ) -> list[str]:
        """Find agents with a specific capability."""
        if capability is None:
            return list(self._agents.keys())

        return [
            agent_id
            for agent_id, info in self._agents.items()
            if capability in info["capabilities"]
        ]

    def broadcast(self, sender_id: str, content: Any) -> None:
        """Broadcast a message to all agents."""
        message = AgentMessage(
            sender_id=sender_id,
            message_type=MessageType.BROADCAST,
            content=content,
        )
        self.message_bus.send(message)

    def send_request(
        self,
        sender_id: str,
        receiver_id: str,
        request: Any,
        timeout: float = 30.0,
    ) -> Optional[Any]:
        """Send a request and wait for response."""
        message = AgentMessage(
            sender_id=sender_id,
            receiver_id=receiver_id,
            message_type=MessageType.REQUEST,
            content=request,
            requires_response=True,
            timeout_seconds=timeout,
        )

        self.message_bus.send(message)

        # Wait for response
        import time
        start = time.time()

        while time.time() - start < timeout:
            response = self.message_bus.receive(sender_id, timeout=1.0)
            if response and response.in_reply_to == message.id:
                return response.content

            time.sleep(0.1)

        return None

    def coordinate_action(
        self,
        coordinator_id: str,
        participant_ids: list[str],
        action: str,
        params: dict[str, Any],
    ) -> dict[str, bool]:
        """
        Coordinate an action across multiple agents.

        Args:
            coordinator_id: Coordinating agent's ID
            participant_ids: IDs of participating agents
            action: Action to coordinate
            params: Action parameters

        Returns:
            Dict mapping agent IDs to success status
        """
        results = {}

        # Send coordination message to all participants
        for participant_id in participant_ids:
            message = AgentMessage(
                sender_id=coordinator_id,
                receiver_id=participant_id,
                message_type=MessageType.COORDINATE,
                content={"action": action, "params": params},
                requires_response=True,
            )
            self.message_bus.send(message)

        # Collect responses
        import time
        start = time.time()
        timeout = 30.0

        while len(results) < len(participant_ids) and time.time() - start < timeout:
            response = self.message_bus.receive(coordinator_id, timeout=1.0)
            if response and response.message_type == MessageType.RESPONSE:
                results[response.sender_id] = response.content.get("success", False)

        # Mark non-responders as failed
        for participant_id in participant_ids:
            if participant_id not in results:
                results[participant_id] = False

        return results
