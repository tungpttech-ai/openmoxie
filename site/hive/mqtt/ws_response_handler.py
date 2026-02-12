import json
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class WSRobotOutput:
    text: str = ""
    audio_url: str = ""
    media_url: str = ""
    media_type: str = ""
    media_is_loop: bool = False
    duration_ms: int = 0
    is_end_conversation: bool = False


@dataclass
class WSIngestResult:
    message_type: str = ""
    transcript: str = ""
    robot_output: Optional[WSRobotOutput] = None
    robot_outputs: List[WSRobotOutput] = field(default_factory=list)
    is_final: bool = False


def make_audio_markup(audio_url: str, fallback_text: str = "") -> str:
    # Prefer SSML audio playback and keep text fallback for engines that ignore <audio>.
    txt = fallback_text or ""
    return f'<audio src="{audio_url}"/>{txt}'


class WSResponseHandler:
    """
    Parse websocket conversation responses into:
    - transcript for zmqSTTResponse.speech (ASR result)
    - robot output payload (audio link or text) to push back to robot
    """
    _FINAL_TYPES = {"CHAT_RESPONSE"}

    def ingest(self, raw_message) -> WSIngestResult:
        payload = self._decode(raw_message)
        if not payload:
            return WSIngestResult()

        msg_type = str(payload.get("type", "")).upper()
        data = payload.get("data") if isinstance(payload.get("data"), dict) else {}

        transcript = ""
        robot_output = None
        robot_outputs = []
        is_final = msg_type in self._FINAL_TYPES

        if msg_type == "ASR":
            transcript = self._safe_str(data.get("transcript"))

        if msg_type in ("CHAT_STALLING", "CHAT_RESPONSE"):
            robot_outputs = self._extract_robot_outputs(data)
            if robot_outputs:
                robot_output = robot_outputs[-1]
            if robot_output and robot_output.is_end_conversation:
                is_final = True

        if payload.get("is_session_completed") is True:
            is_final = True

        return WSIngestResult(
            message_type=msg_type,
            transcript=transcript,
            robot_output=robot_output,
            robot_outputs=robot_outputs,
            is_final=is_final,
        )

    def _decode(self, raw_message):
        if raw_message is None:
            return None
        if isinstance(raw_message, bytes):
            try:
                raw_message = raw_message.decode("utf-8")
            except Exception:
                return None
        if not isinstance(raw_message, str):
            return None
        s = raw_message.strip()
        if not s:
            return None
        try:
            payload = json.loads(s)
            return payload if isinstance(payload, dict) else None
        except Exception:
            return None

    def _extract_robot_outputs(self, data) -> List[WSRobotOutput]:
        messages = data.get("messages")
        if not isinstance(messages, list):
            return []

        outputs = []
        is_end = bool(data.get("is_end_conversation"))
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            text = self._safe_str(msg.get("text"))
            audio_url = self._safe_str(msg.get("audio"))
            media = msg.get("media") if isinstance(msg.get("media"), dict) else {}
            media_url = self._safe_str(media.get("url"))
            media_type = self._safe_str(media.get("type")).upper()
            duration_ms = self._extract_duration_ms(msg)
            if text or audio_url or media_url:
                outputs.append(WSRobotOutput(
                    text=text,
                    audio_url=audio_url,
                    media_url=media_url,
                    media_type=media_type,
                    media_is_loop=bool(media.get("is_loop")),
                    duration_ms=duration_ms,
                    is_end_conversation=is_end,
                ))
        return outputs

    def _extract_duration_ms(self, message_data) -> int:
        emotions = message_data.get("emotions")
        if not isinstance(emotions, list):
            return 0
        total = 0
        for item in emotions:
            if not isinstance(item, dict):
                continue
            duration = item.get("duration")
            try:
                duration = int(duration)
            except Exception:
                continue
            if duration > 0:
                total += duration
        return total

    def _safe_str(self, value) -> str:
        return value.strip() if isinstance(value, str) else ""
