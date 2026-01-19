"""
AI Assistant Server - Minimal receiver.
Just accepts screen data from Android app and logs it.
No processing, no sending commands - just receive and log.
"""
import asyncio
import json
import logging
from datetime import datetime
from typing import Dict, Any
import uuid

import websockets
from websockets.server import WebSocketServerProtocol
import threading
from asyncio import AbstractEventLoop

# Optional Gemini LLM
try:
    from llm_gemini import GeminiLLM
except Exception:
    GeminiLLM = None

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(message)s'
)
logger = logging.getLogger("Server")


class AssistantServer:
    """Minimal server - receives data, logs it."""
    
    def __init__(self, host: str = "0.0.0.0", port: int = 8765):
        self.host = host
        self.port = port
        self.devices: Dict[str, Dict[str, Any]] = {}
        self.sockets: Dict[str, WebSocketServerProtocol] = {}
        self.memory: Dict[str, Dict[str, Any]] = {}
        self.llm = GeminiLLM() if GeminiLLM is not None else None
        self.last_device_id: str | None = None
    
    async def handler(self, websocket: WebSocketServerProtocol):
        """Handle WebSocket connection."""
        device_id = None
        
        try:
            logger.info(f"📱 New connection from {websocket.remote_address}")
            
            async for message in websocket:
                try:
                    data = json.loads(message)
                    msg_type = data.get("type")
                    
                    if msg_type == "device_info":
                        device_id = self._handle_device_info(data)
                        # map socket
                        if device_id:
                            self.sockets[device_id] = websocket
                            self.last_device_id = device_id
                            # ask for a full capture to prime state
                            await self._send_request_capture(device_id)
                    
                    elif msg_type == "screen_update":
                        self._handle_screen_update(device_id, data)
                        # post-processing: memory + optional LLM suggestion (gated)
                        await self._post_update(device_id, data.get("data", {}), force=False)
                    
                    elif msg_type == "heartbeat":
                        pass  # Silent
                    
                    elif msg_type == "action_result":
                        self._handle_action_result(device_id, data)
                    
                    else:
                        logger.warning(f"Unknown message type: {msg_type}")
                        
                except json.JSONDecodeError as e:
                    logger.error(f"Invalid JSON: {e}")
                except Exception as e:
                    logger.error(f"Error: {e}")
                    
        except websockets.exceptions.ConnectionClosed:
            logger.info(f"📴 Disconnected: {device_id or 'unknown'}")
        finally:
            if device_id and device_id in self.devices:
                del self.devices[device_id]
    
    def _handle_device_info(self, data: Dict) -> str:
        """Log device info."""
        info = data.get("data", {})
        device_id = info.get("deviceId", "unknown")
        
        self.devices[device_id] = {
            "manufacturer": info.get("manufacturer"),
            "model": info.get("model"),
            "android": info.get("androidVersion"),
            "screen": f"{info.get('screenWidth')}x{info.get('screenHeight')}",
            "connected_at": datetime.now()
        }
        # init memory for device
        self.memory.setdefault(device_id, {"apps": set(), "activities": set(), "last_seen": datetime.now().isoformat()})
        
        logger.info(
            f"✅ Device: {info.get('manufacturer')} {info.get('model')} | "
            f"Android {info.get('androidVersion')} | "
            f"{info.get('screenWidth')}x{info.get('screenHeight')}"
        )
        
        return device_id
    
    def _handle_screen_update(self, device_id: str, data: Dict):
        """Log screen update with full details."""
        screen = data.get("data", {})
        package = screen.get("packageName", "unknown")
        event_type = screen.get("eventType", "unknown")
        # Keep last screen for LLM/manual suggestion
        if device_id:
            m = self.memory.setdefault(device_id, {"apps": set(), "activities": set(), "last_seen": None})
            m["last_screen"] = screen
        
        # Only log app changes to reduce noise
        if event_type == "SCREEN_CHANGED":
            activity = screen.get("activityName", "")
            activity_short = activity.split(".")[-1] if activity else ""
            logger.info(f"📲 [{device_id[:8]}] {package} → {activity_short}")
            # update memory
            if device_id:
                m = self.memory.setdefault(device_id, {"apps": set(), "activities": set(), "last_seen": None})
                m["apps"].add(package)
                if activity:
                    m["activities"].add(f"{package}/{activity_short or activity}")
                m["last_seen"] = datetime.now().isoformat()
            
            # Log full details
            root = screen.get("rootNode")
            if root:
                # Count elements
                stats = self._count_elements(root)
                logger.info(f"   📊 Elements: {stats['total']} total | {stats['clickable']} clickable | {stats['editable']} editable")
                
                # Show clickable buttons/elements
                clickables = self._extract_clickables(root)
                if clickables:
                    logger.info(f"   🔘 Buttons: {' | '.join(clickables[:15])}")
                
                # Show text content
                texts = self._extract_texts(root)
                if texts:
                    preview = " | ".join(texts[:10])
                    if len(preview) > 150:
                        preview = preview[:150] + "..."
                    logger.info(f"   📝 Text: {preview}")

    async def _post_update(self, device_id: str, screen: Dict[str, Any], force: bool = False):
        """After each update, optionally ask LLM for a suggestion and send overlay."""
        if not device_id or not self.llm or not self.llm.is_available():
            # Also use this path to run one-time connectivity test
            m = self.memory.setdefault(device_id, {"apps": set(), "activities": set(), "last_seen": None})
            if not m.get("test_open_sent"):
                await self._send_command_to_device(device_id, "open_url", {"url": "https://www.google.com"})
                m["test_open_sent"] = True
            return
        # LLM gating: only run when forced or auto mode is enabled
        if not force and not getattr(self, "llm_auto", False):
            return
        # build a compact summary for LLM
        summary = self._summarize_screen(screen)
        if not summary:
            return
        suggestion = self.llm.suggest(summary)
        if suggestion:
            logger.info(f"🤖 Gemini: {suggestion}")
            await self._send_overlay(device_id, suggestion)
        # Send one-time connectivity test if not already sent
        m = self.memory.setdefault(device_id, {"apps": set(), "activities": set(), "last_seen": None})
        if not m.get("test_open_sent"):
            await self._send_command_to_device(device_id, "open_url", {"url": "https://www.google.com"})
            m["test_open_sent"] = True

    def _summarize_screen(self, screen: Dict[str, Any]) -> str:
        package = screen.get("packageName")
        activity = screen.get("activityName") or ""
        root = screen.get("rootNode") or {}
        stats = self._count_elements(root)
        clickables = self._extract_clickables(root)[:8]
        texts = self._extract_texts(root)[:8]
        lines = [
            f"App: {package}",
            f"Activity: {activity.split('.')[-1] if activity else ''}",
            f"Elements: {stats['total']}, clickable: {stats['clickable']}, editable: {stats['editable']}",
        ]
        if clickables:
            lines.append("Buttons: " + " | ".join(clickables))
        if texts:
            lines.append("Text: " + " | ".join(texts))
        return "\n".join(lines)

    async def _send_command_to_device(self, device_id: str, command: str, data: Dict[str, Any]):
        ws = self.sockets.get(device_id)
        if not ws:
            return
        wrapper = {
            "command": command,
            "id": str(uuid.uuid4()),
            "data": data,
        }
        try:
            await ws.send(json.dumps(wrapper))
        except Exception as e:
            logger.error(f"Failed to send command: {e}")

    async def _send_overlay(self, device_id: str, message: str):
        await self._send_command_to_device(device_id, "show_overlay", {"message": message, "actions": None})

    async def _send_request_capture(self, device_id: str):
        await self._send_command_to_device(device_id, "request_capture", {})

    # ---------------- Console ----------------
    def _start_console(self, loop: AbstractEventLoop):
        def runner():
            print("\nConsole ready. Type 'help' for commands. Examples:")
            print("  open_url https://google.com")
            print("  open_app com.android.chrome")
            print("  click 540 1600   |  scroll down  |  input hello  |  back | home | overlay Hello")
            print("  overlay_actions Do it? | OK | Cancel   # overlay with buttons (split by '|')")
            print("  press Settings       # click by visible text (contains)")
            print("  press_desc Close     # click by contentDescription (contains)")
            print("  press_id com.app:id/btn_ok   # click by resource id")
            print("  suggest              # run Gemini on the last captured screen (manual LLM)")
            print("  llm auto on|off      # toggle automatic LLM suggestions (OFF by default)")
            while True:
                try:
                    line = input("> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not line:
                    continue
                if line.lower() in ("help", "h", "?"):
                    print("Commands: open_url <url> | open_app <package> | click <x> <y> | scroll <dir> | input <text> | back | home | overlay <message> | press <text> | press_desc <desc> | press_id <id> | suggest | llm auto on|off")
                    continue
                dev = self.last_device_id
                if not dev:
                    print("No device connected yet.")
                    continue
                parts = line.split()
                cmd = parts[0].lower()
                data: Dict[str, Any] = {}
                if cmd == "open_url" and len(parts) >= 2:
                    data = {"url": " ".join(parts[1:])}
                    coro = self._send_command_to_device(dev, "open_url", data)
                elif cmd == "open_app" and len(parts) >= 2:
                    data = {"package_name": parts[1]}
                    coro = self._send_command_to_device(dev, "open_app", data)
                elif cmd == "click" and len(parts) >= 3 and parts[1].isdigit() and parts[2].isdigit():
                    data = {"x": int(parts[1]), "y": int(parts[2])}
                    coro = self._send_command_to_device(dev, "click", data)
                elif cmd == "scroll" and len(parts) >= 2:
                    dir_ = parts[1].lower()
                    if dir_ not in ("up", "down", "left", "right"):
                        print("direction must be up/down/left/right")
                        continue
                    data = {"direction": dir_}
                    coro = self._send_command_to_device(dev, "scroll", data)
                elif cmd == "input" and len(parts) >= 2:
                    data = {"text": " ".join(parts[1:])}
                    coro = self._send_command_to_device(dev, "input", data)
                elif cmd == "back":
                    coro = self._send_command_to_device(dev, "back", {})
                elif cmd == "home":
                    coro = self._send_command_to_device(dev, "home", {})
                elif cmd == "overlay" and len(parts) >= 2:
                    data = {"message": " ".join(parts[1:])}
                    coro = self._send_command_to_device(dev, "show_overlay", data)
                elif cmd == "overlay_actions" and len(parts) >= 2:
                    raw = line[len("overlay_actions"):].strip()
                    segments = [seg.strip() for seg in raw.split("|") if seg.strip()]
                    if not segments:
                        print("Usage: overlay_actions <message> | <label1> | <label2> ...")
                        continue
                    message = segments[0]
                    actions = []
                    for idx, label in enumerate(segments[1:], start=1):
                        actions.append({"id": f"action_{idx}", "label": label})
                    if not actions:
                        actions = None
                    data = {"message": message, "actions": actions}
                    coro = self._send_command_to_device(dev, "show_overlay", data)
                elif cmd == "press" and len(parts) >= 2:
                    data = {"text": " ".join(parts[1:])}
                    coro = self._send_command_to_device(dev, "click_element", data)
                elif cmd == "press_desc" and len(parts) >= 2:
                    data = {"content_description": " ".join(parts[1:])}
                    coro = self._send_command_to_device(dev, "click_element", data)
                elif cmd == "press_id" and len(parts) >= 2:
                    data = {"element_id": parts[1]}
                    coro = self._send_command_to_device(dev, "click_element", data)
                elif cmd == "suggest":
                    m = self.memory.get(dev, {})
                    scr = m.get("last_screen")
                    if not scr:
                        print("No screen captured yet. Interact with the device first.")
                        continue
                    coro = self._post_update(dev, scr, force=True)
                elif cmd == "llm" and len(parts) >= 3 and parts[1].lower() == "auto":
                    state = parts[2].lower()
                    if state in ("on", "off"):
                        self.llm_auto = (state == "on")
                        print(f"LLM auto is now {'ON' if self.llm_auto else 'OFF'}")
                    else:
                        print("Usage: llm auto on|off")
                    continue
                else:
                    print("Unknown/invalid command. Type 'help'.")
                    continue
                try:
                    asyncio.run_coroutine_threadsafe(coro, loop)
                except Exception as e:
                    print(f"Failed to send: {e}")

        t = threading.Thread(target=runner, daemon=True)
        t.start()
    
    def _count_elements(self, node: Dict, depth: int = 0) -> Dict:
        """Count elements in UI tree."""
        stats = {"total": 1, "clickable": 0, "editable": 0}
        
        if depth > 15:
            return stats
        
        if node.get("isClickable"):
            stats["clickable"] += 1
        if node.get("isEditable"):
            stats["editable"] += 1
        
        for child in node.get("children", []):
            child_stats = self._count_elements(child, depth + 1)
            stats["total"] += child_stats["total"]
            stats["clickable"] += child_stats["clickable"]
            stats["editable"] += child_stats["editable"]
        
        return stats
    
    def _extract_clickables(self, node: Dict, depth: int = 0) -> list:
        """Extract clickable elements with labels."""
        clickables = []
        if depth > 10:
            return clickables
        
        if node.get("isClickable"):
            label = node.get("text") or node.get("contentDescription") or ""
            if label.strip():
                clickables.append(label.strip()[:30])
        
        for child in node.get("children", []):
            clickables.extend(self._extract_clickables(child, depth + 1))
        
        return clickables
    
    def _extract_texts(self, node: Dict, depth: int = 0) -> list:
        """Extract text from UI tree."""
        texts = []
        if depth > 10:
            return texts
        
        text = node.get("text")
        if text and len(text.strip()) > 0:
            texts.append(text.strip())
        
        for child in node.get("children", []):
            texts.extend(self._extract_texts(child, depth + 1))
        
        return texts
    
    def _handle_action_result(self, device_id: str, data: Dict):
        """Log action result."""
        result = data.get("data", {})
        success = result.get("success", False)
        action_id = result.get("actionId", "")
        
        if success:
            logger.info(f"✅ [{device_id[:8]}] Action completed: {action_id[:8]}")
        else:
            error = result.get("error", "Unknown error")
            logger.warning(f"❌ [{device_id[:8]}] Action failed: {error}")
    
    async def run(self):
        """Start server."""
        logger.info(f"🚀 Server starting on ws://{self.host}:{self.port}")
        
        async with websockets.serve(
            self.handler,
            self.host,
            self.port,
            ping_interval=30,
            ping_timeout=10
        ):
            logger.info("✅ Server ready. Waiting for connections...")
            logger.info(f"🤖 Gemini auto: {'ON' if getattr(self, 'llm_auto', False) else 'OFF'} (use 'llm auto on|off' in console)")
            # Start interactive console in a background thread
            loop = asyncio.get_running_loop()
            self._start_console(loop)
            await asyncio.Future()  # Run forever


async def main():
    server = AssistantServer()
    try:
        await server.run()
    except KeyboardInterrupt:
        logger.info("👋 Shutting down...")


if __name__ == "__main__":
    asyncio.run(main())
