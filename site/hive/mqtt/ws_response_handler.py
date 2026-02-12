import json
from dataclasses import dataclass
from typing import Optional


@dataclass
class WSRobotOutput:
    text: str = ""
    audio_url: str = ""
    is_end_conversation: bool = False


@dataclass
class WSIngestResult:
    transcript: str = ""
    robot_output: Optional[WSRobotOutput] = None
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
        is_final = msg_type in self._FINAL_TYPES

        if msg_type == "ASR":
            transcript = self._safe_str(data.get("transcript"))

        if msg_type in ("CHAT_STALLING", "CHAT_RESPONSE"):
            robot_output = self._extract_robot_output(data)
            if robot_output and robot_output.is_end_conversation:
                is_final = True

        if payload.get("is_session_completed") is True:
            is_final = True

        return WSIngestResult(
            transcript=transcript,
            robot_output=robot_output,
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

    def _extract_robot_output(self, data) -> Optional[WSRobotOutput]:
        messages = data.get("messages")
        if not isinstance(messages, list):
            return None

        # Prefer the last non-empty payload if server streams multiple messages.
        best = None
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            text = self._safe_str(msg.get("text"))
            audio_url = self._safe_str(msg.get("audio"))
            if text or audio_url:
                best = WSRobotOutput(
                    text=text,
                    audio_url=audio_url,
                    is_end_conversation=bool(data.get("is_end_conversation")),
                )
        return best

    def _safe_str(self, value) -> str:
        return value.strip() if isinstance(value, str) else ""
