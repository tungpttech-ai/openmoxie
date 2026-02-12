import threading
from unittest.mock import Mock, patch

from django.test import SimpleTestCase

from .mqtt.protos.embodied.perception.audio.zmqSTT_pb2 import zmqSTTRequest
from .mqtt.zmq_stt_handler import STTHandler
from .mqtt.ws_response_handler import WSResponseHandler


class _FakeServer:
    def __init__(self):
        self.telehealth_calls = []

    def send_zmq_to_bot(self, device_id, proto):
        return None

    def send_telehealth(self, device_id, payload):
        self.telehealth_calls.append((device_id, payload))
        return None

    def send_telehealth_speech(self, device_id, speech, mood, intensity):
        return None


class STTHandlerBootstrapTests(SimpleTestCase):
    def _new_handler(self):
        return STTHandler(_FakeServer())

    def _make_client(self):
        return {
            "ws": Mock(),
            "io_lock": threading.Lock(),
            "stream_open": True,
        }

    def _build_protodata(self, req_uuid="req-1", audio=b"abc", timestamp=123456):
        req = zmqSTTRequest()
        req.uuid = req_uuid
        req.timestamp = timestamp
        req.vad = req.VADState.SPEECH
        req.audio_content = audio
        return req, req.SerializeToString()

    def test_handle_zmq_bootstraps_ws_even_when_initially_paused(self):
        handler = self._new_handler()
        device_id = "d_test_1"
        req, protodata = self._build_protodata()
        client = self._make_client()

        with patch.object(handler, "_get_ws_client", return_value=client) as get_client, \
                patch.object(handler, "_drain_ws_messages") as drain_messages, \
                patch.object(handler, "_send_ws_audio_chunks") as send_audio_chunks:
            handler.handle_zmq(device_id, "embodied.perception.audio.zmqSTTRequest", protodata)

        get_client.assert_called_once_with(device_id)
        drain_messages.assert_called_once()
        self.assertEqual(drain_messages.call_args.kwargs["fallback_audio_bytes"], len(req.audio_content))
        send_audio_chunks.assert_not_called()

    def test_handle_zmq_sends_audio_if_unpaused_by_first_drain(self):
        handler = self._new_handler()
        device_id = "d_test_2"
        req, protodata = self._build_protodata(req_uuid="req-2", audio=b"012345")
        client = self._make_client()

        drain_count = {"count": 0}

        def drain_side_effect(*args, **kwargs):
            if drain_count["count"] == 0:
                handler.on_chat_response_audio(device_id)
            drain_count["count"] += 1

        with patch.object(handler, "_get_ws_client", return_value=client), \
                patch.object(handler, "_drain_ws_messages", side_effect=drain_side_effect) as drain_messages, \
                patch.object(handler, "_send_ws_audio_chunks") as send_audio_chunks:
            handler.handle_zmq(device_id, "embodied.perception.audio.zmqSTTRequest", protodata)

        self.assertEqual(drain_messages.call_count, 2)
        send_audio_chunks.assert_called_once_with(client["ws"], bytes(req.audio_content))
        self.assertIn((device_id, req.uuid), handler._sessions)
        state = handler._state(device_id)
        self.assertEqual(state["pending_uuid"], req.uuid)
        self.assertEqual(state["pending_start_ts"], req.timestamp)
        self.assertEqual(state["pending_audio_bytes"], len(req.audio_content))

    def test_handle_zmq_drops_client_on_ws_exception(self):
        handler = self._new_handler()
        device_id = "d_test_3"
        _, protodata = self._build_protodata(req_uuid="req-3")
        client = self._make_client()

        with patch.object(handler, "_get_ws_client", return_value=client), \
                patch.object(handler, "_drain_ws_messages", side_effect=RuntimeError("ws boom")), \
                patch.object(handler, "_drop_ws_client") as drop_ws_client:
            with self.assertRaises(RuntimeError):
                handler.handle_zmq(device_id, "embodied.perception.audio.zmqSTTRequest", protodata)

        drop_ws_client.assert_called_once_with(device_id)

    def test_handle_zmq_no_ws_recreate_when_client_exists(self):
        handler = self._new_handler()
        device_id = "d_test_4"
        client = self._make_client()

        with patch.object(handler, "_create_ws_client", return_value=client) as create_ws_client:
            first = handler._get_ws_client(device_id)
            second = handler._get_ws_client(device_id)

        self.assertIs(first, second)
        create_ws_client.assert_called_once()

    def test_on_chat_response_outputs_schedules_resume_after_all_outputs(self):
        handler = self._new_handler()
        device_id = "d_test_5"
        outputs = WSResponseHandler()._extract_robot_outputs({
            "messages": [
                {"text": "a", "audio": "https://a.mp3", "emotions": [{"duration": 1000}]},
                {"text": "b", "audio": "https://b.mp3", "media": {"type": "IMAGE", "url": "https://g.jpg", "is_loop": False}, "emotions": [{"duration": 2000}]},
            ],
            "is_end_conversation": False,
        })

        with patch.object(handler, "forward_ws_outputs") as forward_outputs, \
                patch.object(handler, "_schedule_stream_resume") as schedule_resume:
            handler.on_chat_response_outputs(device_id, outputs)

        forward_outputs.assert_called_once_with(device_id, outputs)
        schedule_resume.assert_called_once()
        self.assertGreater(schedule_resume.call_args.args[1], 0.0)
        self.assertTrue(handler.is_stream_paused(device_id))

    def test_forward_ws_output_includes_media_payload(self):
        server = _FakeServer()
        handler = STTHandler(server)
        output = WSResponseHandler()._extract_robot_outputs({
            "messages": [
                {"text": "hello", "audio": "https://x.mp3", "media": {"type": "IMAGE", "url": "https://x.jpg", "is_loop": False}}
            ],
            "is_end_conversation": False,
        })[0]

        handler.forward_ws_output("d_media", output)

        self.assertEqual(len(server.telehealth_calls), 1)
        _, payload = server.telehealth_calls[0]
        self.assertEqual(payload["action"], "PLAY_OUTPUT")
        self.assertIn("media", payload["output"])
        self.assertEqual(payload["output"]["media"]["url"], "https://x.jpg")


class WSResponseHandlerTests(SimpleTestCase):
    def test_ingest_chat_response_extracts_all_outputs(self):
        parser = WSResponseHandler()
        raw = """{
            "type": "CHAT_RESPONSE",
            "data": {
                "messages": [
                    {"text":"one","audio":"https://1.mp3","emotions":[{"duration":1000}]},
                    {"text":"two","audio":"https://2.mp3","media":{"type":"IMAGE","url":"https://2.jpg","is_loop":false},"emotions":[{"duration":2000}]}
                ],
                "is_end_conversation": false
            }
        }"""

        ingest = parser.ingest(raw)

        self.assertEqual(ingest.message_type, "CHAT_RESPONSE")
        self.assertEqual(len(ingest.robot_outputs), 2)
        self.assertEqual(ingest.robot_outputs[0].audio_url, "https://1.mp3")
        self.assertEqual(ingest.robot_outputs[1].media_url, "https://2.jpg")
        self.assertEqual(ingest.robot_outputs[1].duration_ms, 2000)
        self.assertEqual(ingest.robot_output.audio_url, "https://2.mp3")
