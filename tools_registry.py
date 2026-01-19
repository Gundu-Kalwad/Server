"""
Universal Tools Registry
- Declarative tool specs (name, description, JSON input schema)
- Supports 'phone' tools (delegated to device via WebSocket commands)
- Supports 'server' tools (executed on server)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Any, Optional
import uuid


@dataclass
class ToolSpec:
    name: str
    description: str
    input_schema: Dict[str, Any]
    kind: str  # 'phone' or 'server'


class ToolsRegistry:
    def __init__(self):
        self._tools: Dict[str, ToolSpec] = {}
        self._executors: Dict[str, Callable[[Optional[str], Dict[str, Any]], Any]] = {}
        self._command_sender: Optional[Callable[[str, str, Dict[str, Any]], Any]] = None

    def set_command_sender(self, sender: Callable[[str, str, Dict[str, Any]], Any]):
        """Set callback used to send phone commands: sender(device_id, command, data)."""
        self._command_sender = sender

    def register(self, spec: ToolSpec, executor: Callable[[Optional[str], Dict[str, Any]], Any]):
        self._tools[spec.name] = spec
        self._executors[spec.name] = executor

    def list_specs(self) -> Dict[str, Dict[str, Any]]:
        return {name: {
            "description": spec.description,
            "input_schema": spec.input_schema,
            "kind": spec.kind
        } for name, spec in self._tools.items()}

    async def execute(self, name: str, device_id: Optional[str], payload: Dict[str, Any]):
        if name not in self._executors:
            raise ValueError(f"Unknown tool: {name}")
        exec_fn = self._executors[name]
        result = exec_fn(device_id, payload)
        if hasattr(result, "__await__"):
            return await result  # support async
        return result

    # -------- Built-in registrations --------
    def register_builtin_phone_tools(self):
        if not self._command_sender:
            raise RuntimeError("Command sender not set")

        def send(dev: str, command: str, data: Dict[str, Any]):
            return self._command_sender(dev, command, data)

        # open_url
        self.register(
            ToolSpec(
                name="open_url",
                description="Open a URL in the default browser.",
                input_schema={"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
                kind="phone",
            ),
            lambda dev, p: send(dev, "open_url", {"url": p["url"]})
        )

        # open_app
        self.register(
            ToolSpec(
                name="open_app",
                description="Launch an app by packageName.",
                input_schema={"type": "object", "properties": {"package_name": {"type": "string"}}, "required": ["package_name"]},
                kind="phone",
            ),
            lambda dev, p: send(dev, "open_app", {"package_name": p["package_name"]})
        )

        # back, home
        self.register(
            ToolSpec(
                name="back",
                description="Navigate back.",
                input_schema={"type": "object", "properties": {}},
                kind="phone",
            ),
            lambda dev, p: send(dev, "back", {})
        )
        self.register(
            ToolSpec(
                name="home",
                description="Go to home screen.",
                input_schema={"type": "object", "properties": {}},
                kind="phone",
            ),
            lambda dev, p: send(dev, "home", {})
        )

        # scroll
        self.register(
            ToolSpec(
                name="scroll",
                description="Scroll the screen in a direction.",
                input_schema={"type": "object", "properties": {"direction": {"type": "string", "enum": ["up", "down", "left", "right"]}}, "required": ["direction"]},
                kind="phone",
            ),
            lambda dev, p: send(dev, "scroll", {"direction": p["direction"]})
        )

        # input
        self.register(
            ToolSpec(
                name="input",
                description="Type text into the focused field.",
                input_schema={"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                kind="phone",
            ),
            lambda dev, p: send(dev, "input", {"text": p["text"]})
        )

        # click (coordinates)
        self.register(
            ToolSpec(
                name="click",
                description="Tap at screen coordinates.",
                input_schema={"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}, "required": ["x", "y"]},
                kind="phone",
            ),
            lambda dev, p: send(dev, "click", {"x": int(p["x"]), "y": int(p["y"])})
        )

        # click_element by label/description (best-effort)
        self.register(
            ToolSpec(
                name="click_element",
                description="Tap a UI element by text/contentDescription.",
                input_schema={"type": "object", "properties": {"text": {"type": "string"}, "content_description": {"type": "string"}}, "anyOf": [
                    {"required": ["text"]}, {"required": ["content_description"]}
                ]},
                kind="phone",
            ),
            lambda dev, p: send(dev, "click_element", {"text": p.get("text"), "content_description": p.get("content_description")})
        )
