from .moxie_zmq_handler import ZMQHandler
from .protos.embodied.perception.audio.zmqSTT_pb2 import zmqSTTRequest,zmqSTTResponse
import time
import logging
import concurrent.futures
import json
import base64
import os
import ssl
import threading
import wave
import ctypes
from .ws_response_handler import WSResponseHandler, WSRobotOutput, make_audio_markup

try:
    import websocket
except ImportError:
    websocket = None

PYOGG_IMPORT_ERROR = None
try:
    import pyogg
    from pyogg import opus as pyogg_opus
except Exception as e:
    pyogg = None
    pyogg_opus = None
    PYOGG_IMPORT_ERROR = e

LOG_WAV=True
WS_STT_ENDPOINT = os.getenv(
    'OPENMOXIE_STT_WS_ENDPOINT',
    ''
).strip()
WS_AUDIO_CHUNK_BYTES = 4096
WS_AUDIO_SAMPLE_RATE = 16000
WS_AUDIO_CHANNELS = 1
WS_AUDIO_ENCODING = os.getenv('OPENMOXIE_STT_WS_ENCODING', 'pcm').strip().lower()
if WS_AUDIO_ENCODING not in ('pcm', 'opus'):
    WS_AUDIO_ENCODING = 'pcm'
try:
    WS_OPUS_FRAME_MS = int(os.getenv('OPENMOXIE_STT_WS_OPUS_FRAME_MS', '20').strip() or '20')
except Exception:
    WS_OPUS_FRAME_MS = 20
if WS_OPUS_FRAME_MS not in (10, 20, 40, 60):
    WS_OPUS_FRAME_MS = 20
WS_OPUS_FRAME_SAMPLES = int((WS_AUDIO_SAMPLE_RATE * WS_OPUS_FRAME_MS) / 1000)
WS_OPUS_FRAME_BYTES = WS_OPUS_FRAME_SAMPLES * WS_AUDIO_CHANNELS * 2
WS_STREAM_CHUNK_BYTES = WS_OPUS_FRAME_BYTES if WS_AUDIO_ENCODING == 'opus' else WS_AUDIO_CHUNK_BYTES
WS_CONNECT_TIMEOUT = 20.0
WS_RECV_TIMEOUT = 2.0
WS_FINAL_WAIT_SECONDS = 8.0
WS_SILENCE_PUSH_ENABLED = os.getenv('OPENMOXIE_STT_WS_SILENCE_ENABLED', '1').strip().lower() not in ('0', 'false', 'off', 'no')
WS_AUDIO_BYTES_PER_SECOND = WS_AUDIO_SAMPLE_RATE * WS_AUDIO_CHANNELS * 2
WS_SILENCE_CHUNK_SECONDS = WS_AUDIO_CHUNK_BYTES / float(WS_AUDIO_BYTES_PER_SECOND)
WS_SILENCE_TICK_SECONDS = min(WS_SILENCE_CHUNK_SECONDS / 2.0, 0.1)
WS_SILENCE_CHUNK = b'\x00' * WS_AUDIO_CHUNK_BYTES

logger = logging.getLogger(__name__)

def now_ms():
    return time.time_ns() // 1_000_000


'''
An STT Session is a stream of contiguous audio coming out of the Robot's voice activity detector (VAD). This
is a simple implementation that accumulates audio frames and then sends the stream to an external
WebSocket STT endpoint at end-of-speech.
'''
class STTSession:
    def __init__(self, parent, device_id, session_id):
        self._parent = parent
        self._device_id = device_id
        self._session_id = session_id
        self._stream_bytes = bytearray()
        self._start_ts = None

    def on_request(self, req):
        # future ref, this is technically wrong in the design, this ts is realtime on robot, not audio timestamp
        if not self._start_ts:
            self._start_ts = req.timestamp
        self._stream_bytes += req.audio_content
        return len(self._stream_bytes)

    def _iter_chunks(self, data):
        for i in range(0, len(data), WS_AUDIO_CHUNK_BYTES):
            yield data[i:i + WS_AUDIO_CHUNK_BYTES]

    def _send_binary_stream(self, ws, stream_bytes):
        ws.send(json.dumps({
            "event": "start",
            "type": "start",
            "config": {
                "sample_rate": WS_AUDIO_SAMPLE_RATE,
                "channels": WS_AUDIO_CHANNELS,
                "encoding": WS_AUDIO_ENCODING,
                "chunk_size": WS_STREAM_CHUNK_BYTES,
            },
            "sample_rate": WS_AUDIO_SAMPLE_RATE,
            "channels": WS_AUDIO_CHANNELS,
            "encoding": WS_AUDIO_ENCODING,
            "chunk_size": WS_STREAM_CHUNK_BYTES,
        }))

        if WS_AUDIO_ENCODING == 'opus':
            encoder = self._parent._create_opus_encoder()
            pending = bytearray()
            for chunk in self._iter_chunks(stream_bytes):
                packets = self._parent._encode_opus_packets(encoder, pending, chunk, finalize=False)
                for packet in packets:
                    ws.send_binary(packet)
            packets = self._parent._encode_opus_packets(encoder, pending, b'', finalize=True)
            for packet in packets:
                ws.send_binary(packet)
        else:
            for chunk in self._iter_chunks(stream_bytes):
                ws.send_binary(chunk)

        ws.send(json.dumps({
            "event": "end",
            "type": "end",
            "is_final": True
        }))

    def _send_base64_stream(self, ws, stream_bytes):
        ws.send(json.dumps({
            "event": "start",
            "type": "start",
            "sample_rate": WS_AUDIO_SAMPLE_RATE,
            "channels": WS_AUDIO_CHANNELS,
            "encoding": WS_AUDIO_ENCODING,
            "chunk_size": WS_STREAM_CHUNK_BYTES,
        }))

        if WS_AUDIO_ENCODING == 'opus':
            encoder = self._parent._create_opus_encoder()
            pending = bytearray()
            for chunk in self._iter_chunks(stream_bytes):
                packets = self._parent._encode_opus_packets(encoder, pending, chunk, finalize=False)
                for packet in packets:
                    ws.send(json.dumps({
                        "event": "audio",
                        "type": "audio",
                        "audio": base64.b64encode(packet).decode('ascii')
                    }))
            packets = self._parent._encode_opus_packets(encoder, pending, b'', finalize=True)
            for packet in packets:
                ws.send(json.dumps({
                    "event": "audio",
                    "type": "audio",
                    "audio": base64.b64encode(packet).decode('ascii')
                }))
        else:
            for chunk in self._iter_chunks(stream_bytes):
                ws.send(json.dumps({
                    "event": "audio",
                    "type": "audio",
                    "audio": base64.b64encode(chunk).decode('ascii')
                }))

        ws.send(json.dumps({
            "event": "end",
            "type": "end",
            "is_final": True
        }))

    def _recv_transcript(self, ws):
        final_text = ""
        got_any_message = False
        pushed_robot_output = False
        asr_received = False
        parser = WSResponseHandler()
        started = time.time()
        while time.time() - started < WS_FINAL_WAIT_SECONDS:
            try:
                incoming = ws.recv()
            except websocket.WebSocketTimeoutException:
                if final_text:
                    break
                continue
            if incoming is None:
                break
            got_any_message = True

            ingest = parser.ingest(incoming)
            msg_type = getattr(ingest, "message_type", "")
            if ingest.transcript:
                final_text = ingest.transcript
            if msg_type == "ASR":
                asr_received = True
                self._parent.on_asr_received(self._device_id)

            outputs = ingest.robot_outputs or ([ingest.robot_output] if ingest.robot_output else [])
            if outputs:
                # After ASR arrives, suppress intermediate outputs (ex: CHAT_STALLING).
                # Only forward final payload when CHAT_RESPONSE arrives.
                if (not asr_received) or msg_type == "CHAT_RESPONSE":
                    if msg_type == "CHAT_RESPONSE":
                        self._parent.on_chat_response_outputs(self._device_id, outputs)
                    else:
                        self._parent.forward_ws_outputs(self._device_id, outputs)
                    pushed_robot_output = True

            if ingest.is_final and (final_text or pushed_robot_output):
                break

            # fallback for non-JSON plaintext servers
            if isinstance(incoming, bytes):
                try:
                    incoming = incoming.decode('utf-8')
                except Exception:
                    incoming = None
            if isinstance(incoming, str):
                incoming = incoming.strip()
                if incoming and incoming[0] != '{':
                    final_text = incoming

        return final_text, got_any_message, pushed_robot_output

    def _request_stt_ws(self):
        # Reuse a persistent WS connection per device_id; only reconnect when needed.
        send_modes = [self._send_binary_stream, self._send_base64_stream]
        return self._parent.request_stt_ws(
            self._device_id,
            self._stream_bytes,
            send_modes,
            self._recv_transcript
        )
    
    def perform(self):
        logger.info(f'Processing session_id {self._session_id} with {len(self._stream_bytes)} bytes')
        # Create proto response, send regardless
        resp = zmqSTTResponse()
        resp.uuid = self._session_id
        resp.type = resp.ResponseType.FINAL
        resp.timestamp = now_ms()

        try:
            transcript_text = self._request_stt_ws()
            resp.speech = transcript_text
            start_ts = self._start_ts if self._start_ts else now_ms()
            # If robot stream is PCM16 mono 16k this is the duration estimate in ms.
            est_duration_ms = int(len(self._stream_bytes) * 1000 / (WS_AUDIO_SAMPLE_RATE * 2))
            resp.start_timestamp = start_ts
            resp.end_timestamp = start_ts + max(est_duration_ms, 0)
            logger.info(f'STT-FINAL: {transcript_text}')
        except Exception as e:
            logger.warning(f'Exception handling websocket STT request: {e}')
            resp.error_code = 66
            resp.error_message = str(e)

        # send response to device
        self._parent.zmq_reply(self._device_id, resp)

        if LOG_WAV:
            logfile = f'{self._session_id}.wav'
            with wave.open(logfile, 'wb') as wav_file:
                wav_file.setnchannels(WS_AUDIO_CHANNELS)
                wav_file.setsampwidth(2)
                wav_file.setframerate(WS_AUDIO_SAMPLE_RATE)
                wav_file.writeframes(self._stream_bytes)
            logger.info(f'Wrote audio data to {logfile}')

'''
This is the handler for all Speech data packets.  By default, the Robot uses stt:4, which begins sending
audio data during session to be transcribed.  If Robot is using stt:0, no STT packets will arrive here.
This is also very simple.  We create unique sessions for each device_id / session pair, pass them all the
data inline, and when a session hits end-of-speech, queue transcription to run in the background.
'''
class STTHandler(ZMQHandler):

    def __init__(self, server):
        super().__init__(server)
        self._sessions = {}
        self._worker_queue = concurrent.futures.ThreadPoolExecutor(max_workers=5)
        self._stream_state = {}
        self._stream_state_lock = threading.Lock()
        self._ws_clients = {}
        self._ws_clients_lock = threading.Lock()
        self._running = True
        self._silence_thread = None
        if WS_SILENCE_PUSH_ENABLED:
            self._silence_thread = threading.Thread(
                target=self._silence_loop,
                name="stt-ws-silence-loop",
                daemon=True
            )
            self._silence_thread.start()

    def _create_opus_encoder(self):
        if pyogg_opus is None:
            detail = f' ({PYOGG_IMPORT_ERROR})' if PYOGG_IMPORT_ERROR else ''
            raise RuntimeError(
                'Missing Opus backend. Install pyogg with libopus runtime, or set OPENMOXIE_STT_WS_ENCODING=pcm'
                + detail
            )

        app = getattr(pyogg_opus, 'OPUS_APPLICATION_AUDIO', 2049)
        opus_ok = getattr(pyogg_opus, 'OPUS_OK', 0)
        error = ctypes.c_int(opus_ok)
        encoder = pyogg_opus.opus_encoder_create(
            WS_AUDIO_SAMPLE_RATE,
            WS_AUDIO_CHANNELS,
            app,
            ctypes.byref(error)
        )
        if not encoder or error.value != opus_ok:
            err = error.value
            err_desc = pyogg_opus.opus_strerror(err)
            try:
                err_desc = err_desc.decode('utf-8')
            except Exception:
                err_desc = str(err_desc)
            raise RuntimeError(f'Failed to initialize Opus encoder: {err} {err_desc}')
        return encoder

    def _encode_opus_packets(self, encoder, pending, pcm_bytes, finalize=False):
        packets = []
        if pcm_bytes:
            pending.extend(pcm_bytes)

        while len(pending) >= WS_OPUS_FRAME_BYTES:
            frame = bytes(pending[:WS_OPUS_FRAME_BYTES])
            del pending[:WS_OPUS_FRAME_BYTES]
            encoded = self._encode_single_opus_frame(encoder, frame)
            packets.append(encoded)

        if finalize and pending:
            frame = bytes(pending) + (b'\x00' * (WS_OPUS_FRAME_BYTES - len(pending)))
            pending.clear()
            encoded = self._encode_single_opus_frame(encoder, frame)
            packets.append(encoded)

        return packets

    def _encode_single_opus_frame(self, encoder, pcm_frame):
        pcm = (pyogg_opus.opus_int16 * (WS_OPUS_FRAME_SAMPLES * WS_AUDIO_CHANNELS)).from_buffer_copy(pcm_frame)
        out = (ctypes.c_ubyte * 4000)()
        packet_len = pyogg_opus.opus_encode(
            encoder,
            pcm,
            WS_OPUS_FRAME_SAMPLES,
            out,
            len(out)
        )
        if packet_len < 0:
            err_desc = pyogg_opus.opus_strerror(packet_len)
            try:
                err_desc = err_desc.decode('utf-8')
            except Exception:
                err_desc = str(err_desc)
            raise RuntimeError(f'Opus encode failed: {packet_len} {err_desc}')
        return bytes(out[:packet_len])

    def _create_ws_client(self):
        if websocket is None:
            raise RuntimeError('Missing dependency websocket-client. Please install from requirements.txt')
        if not WS_STT_ENDPOINT:
            raise RuntimeError('Missing OPENMOXIE_STT_WS_ENDPOINT environment variable')

        ws = websocket.create_connection(
            WS_STT_ENDPOINT,
            timeout=WS_CONNECT_TIMEOUT,
            sslopt={"cert_reqs": ssl.CERT_REQUIRED}
        )
        ws.settimeout(WS_RECV_TIMEOUT)
        # Start stream once per WS connection; do not tie this to START/END VAD.
        self._send_ws_start(ws)
        return {
            "ws": ws,
            "io_lock": threading.Lock(),
            "stream_open": True,
            "opus_encoder": self._create_opus_encoder() if WS_AUDIO_ENCODING == 'opus' else None,
            "opus_pending": bytearray(),
        }

    def _get_ws_client(self, device_id):
        with self._ws_clients_lock:
            client = self._ws_clients.get(device_id)
            if client:
                return client
            client = self._create_ws_client()
            self._ws_clients[device_id] = client
            logger.debug(f'Opened persistent WS STT connection for {device_id}')
            return client

    def _drop_ws_client(self, device_id):
        client = None
        with self._ws_clients_lock:
            client = self._ws_clients.pop(device_id, None)
        if client:
            if WS_AUDIO_ENCODING == 'opus':
                encoder = client.get("opus_encoder")
                if encoder is not None and pyogg_opus is not None:
                    try:
                        pyogg_opus.opus_encoder_destroy(encoder)
                    except Exception:
                        pass
            try:
                client["ws"].close()
            except Exception:
                pass
            logger.debug(f'Closed persistent WS STT connection for {device_id}')

    def request_stt_ws(self, device_id, stream_bytes, send_modes, recv_callback):
        # Keep one long-lived WS per device. On send/recv failure, reconnect and retry.
        last_error = None
        for send_mode in send_modes:
            for _ in range(2):
                client = None
                try:
                    client = self._get_ws_client(device_id)
                    with client["io_lock"]:
                        send_mode(client["ws"], stream_bytes)
                        text, got_any_message, pushed_robot_output = recv_callback(client["ws"])
                    if text or pushed_robot_output:
                        return text
                    if got_any_message:
                        return ""
                    break
                except Exception as e:
                    last_error = e
                    self._drop_ws_client(device_id)
                    continue

        if last_error:
            raise last_error
        return ""

    def _state(self, device_id):
        state = self._stream_state.get(device_id)
        if not state:
            state = {
                # Start paused: only stream to WS after first CHAT_RESPONSE.
                "can_stream": False,
                "pending_uuid": "",
                "pending_start_ts": 0,
                "pending_audio_bytes": 0,
                "resume_timer": None,
                "last_mqtt_ts": 0.0,
                "last_silence_ts": 0.0,
            }
            self._stream_state[device_id] = state
        return state

    def _silence_loop(self):
        while self._running:
            due_device_ids = []
            now = time.time()
            with self._stream_state_lock:
                for device_id, st in self._stream_state.items():
                    if not bool(st.get("can_stream")):
                        continue
                    last_mqtt_ts = float(st.get("last_mqtt_ts") or 0.0)
                    last_silence_ts = float(st.get("last_silence_ts") or 0.0)
                    if last_mqtt_ts > 0 and (now - last_mqtt_ts) < WS_SILENCE_CHUNK_SECONDS:
                        continue
                    if last_silence_ts > 0 and (now - last_silence_ts) < WS_SILENCE_CHUNK_SECONDS:
                        continue
                    st["last_silence_ts"] = now
                    due_device_ids.append(device_id)

            for device_id in due_device_ids:
                self._push_silence_chunk(device_id)

            time.sleep(WS_SILENCE_TICK_SECONDS)

    def _push_silence_chunk(self, device_id):
        try:
            client = self._get_ws_client(device_id)
            with client["io_lock"]:
                ws = client["ws"]
                if not client.get("stream_open"):
                    self._send_ws_start(ws)
                    client["stream_open"] = True
                if client.get("stream_open"):
                    self._send_ws_audio_chunks(client, WS_SILENCE_CHUNK)
                self._drain_ws_messages(device_id, ws, first_timeout=0.001)
        except Exception:
            self._drop_ws_client(device_id)

    def _cancel_resume_timer_locked(self, st):
        timer = st.get("resume_timer")
        st["resume_timer"] = None
        if timer:
            try:
                timer.cancel()
            except Exception:
                pass

    def on_asr_received(self, device_id):
        with self._stream_state_lock:
            st = self._state(device_id)
            self._cancel_resume_timer_locked(st)
            st["can_stream"] = False
            logger.debug(f'Pausing WS audio upload for {device_id} after ASR')

    def on_chat_response_audio(self, device_id):
        with self._stream_state_lock:
            st = self._state(device_id)
            st["resume_timer"] = None
            st["can_stream"] = True
            logger.debug(f'Resuming WS audio upload for {device_id} after CHAT_RESPONSE')

    def _estimate_resume_delay_seconds(self, outputs):
        if not outputs:
            return 0.0

        total_ms = 0
        for output in outputs:
            duration_ms = int(getattr(output, "duration_ms", 0) or 0)
            if duration_ms > 0:
                total_ms += duration_ms
            elif output.audio_url or output.media_url or output.text:
                total_ms += 2000

        # Add a small buffer to reduce overlap between playback tail and new recording.
        return min((total_ms / 1000.0) + 0.3, 180.0)

    def _schedule_stream_resume(self, device_id, delay_seconds):
        timer = None
        with self._stream_state_lock:
            st = self._state(device_id)
            self._cancel_resume_timer_locked(st)
            if delay_seconds <= 0:
                st["can_stream"] = True
                logger.debug(f'Resuming WS audio upload for {device_id} without delay')
                return
            st["can_stream"] = False
            timer = threading.Timer(delay_seconds, self.on_chat_response_audio, args=[device_id])
            timer.daemon = True
            st["resume_timer"] = timer

        timer.start()
        logger.debug(f'Scheduled WS audio resume in {delay_seconds:.2f}s for {device_id}')

    def on_chat_response_outputs(self, device_id, outputs):
        with self._stream_state_lock:
            st = self._state(device_id)
            st["can_stream"] = False

        self.forward_ws_outputs(device_id, outputs)
        delay_seconds = self._estimate_resume_delay_seconds(outputs)
        self._schedule_stream_resume(device_id, delay_seconds)

    def is_stream_paused(self, device_id):
        with self._stream_state_lock:
            st = self._state(device_id)
            return not bool(st.get("can_stream"))

    def _mark_mqtt_activity(self, device_id):
        with self._stream_state_lock:
            st = self._state(device_id)
            st["last_mqtt_ts"] = time.time()


    def _update_pending_meta(self, device_id, uuid, start_ts, audio_bytes):
        with self._stream_state_lock:
            st = self._state(device_id)
            st["pending_uuid"] = uuid or ""
            st["pending_start_ts"] = int(start_ts or 0)
            st["pending_audio_bytes"] = int(audio_bytes or 0)

    def _consume_pending_meta(self, device_id):
        with self._stream_state_lock:
            st = self._state(device_id)
            uuid = st.get("pending_uuid", "")
            start_ts = st.get("pending_start_ts", 0)
            audio_bytes = st.get("pending_audio_bytes", 0)
            st["pending_uuid"] = ""
            st["pending_start_ts"] = 0
            st["pending_audio_bytes"] = 0
            return uuid, start_ts, audio_bytes

    def _send_asr_to_robot(self, device_id, transcript, fallback_uuid="", fallback_start_ts=0, fallback_audio_bytes=0):
        puid, pstart, pbytes = self._consume_pending_meta(device_id)
        uuid = puid or fallback_uuid
        start_ts = pstart or fallback_start_ts or now_ms()
        audio_bytes = pbytes or fallback_audio_bytes
        est_duration_ms = int(audio_bytes * 1000 / (WS_AUDIO_SAMPLE_RATE * 2)) if audio_bytes > 0 else 0

        resp = zmqSTTResponse()
        resp.uuid = uuid
        resp.type = resp.ResponseType.FINAL
        resp.timestamp = now_ms()
        resp.speech = transcript or ""
        resp.start_timestamp = start_ts
        resp.end_timestamp = start_ts + max(est_duration_ms, 0)
        self.zmq_reply(device_id, resp)

    def _send_ws_start(self, ws):
        ws.send(json.dumps({
            "event": "start",
            "type": "start",
            "config": {
                "sample_rate": WS_AUDIO_SAMPLE_RATE,
                "channels": WS_AUDIO_CHANNELS,
                "encoding": WS_AUDIO_ENCODING,
                "chunk_size": WS_STREAM_CHUNK_BYTES,
            },
            "sample_rate": WS_AUDIO_SAMPLE_RATE,
            "channels": WS_AUDIO_CHANNELS,
            "encoding": WS_AUDIO_ENCODING,
            "chunk_size": WS_STREAM_CHUNK_BYTES,
        }))

    def _send_ws_end(self, ws):
        ws.send(json.dumps({
            "event": "end",
            "type": "end",
            "is_final": True
        }))

    def _send_ws_audio_chunks(self, client, audio_bytes):
        if not audio_bytes:
            return

        ws = client["ws"]
        if WS_AUDIO_ENCODING == 'opus':
            encoder = client.get("opus_encoder")
            pending = client.get("opus_pending")
            if encoder is None or pending is None:
                raise RuntimeError('WS client is missing Opus encoder state')
            packets = self._encode_opus_packets(encoder, pending, audio_bytes, finalize=False)
            for packet in packets:
                ws.send_binary(packet)
            return

        for i in range(0, len(audio_bytes), WS_AUDIO_CHUNK_BYTES):
            ws.send_binary(audio_bytes[i:i + WS_AUDIO_CHUNK_BYTES])

    def _drain_ws_messages(self, device_id, ws, fallback_uuid="", fallback_start_ts=0, fallback_audio_bytes=0, first_timeout=0.01):
        parser = WSResponseHandler()
        ws.settimeout(first_timeout)
        try:
            while True:
                incoming = ws.recv()
                if incoming is None:
                    break
                ingest = parser.ingest(incoming)
                msg_type = getattr(ingest, "message_type", "")

                if msg_type == "ASR" and ingest.transcript:
                    self.on_asr_received(device_id)
                    self._send_asr_to_robot(
                        device_id,
                        ingest.transcript,
                        fallback_uuid=fallback_uuid,
                        fallback_start_ts=fallback_start_ts,
                        fallback_audio_bytes=fallback_audio_bytes
                    )
                    continue

                if msg_type == "CHAT_RESPONSE":
                    outputs = ingest.robot_outputs or ([ingest.robot_output] if ingest.robot_output else [])
                    self.on_chat_response_outputs(device_id, outputs)
        except websocket.WebSocketTimeoutException:
            pass
        finally:
            ws.settimeout(WS_RECV_TIMEOUT)

    def forward_ws_output(self, device_id, output: WSRobotOutput):
        payload = {
            "text": output.text or ""
        }

        if output.audio_url:
            logger.info(f'Forwarding WS audio response to robot: {output.audio_url}')
            payload["markup"] = make_audio_markup(output.audio_url, output.text)
        elif output.text:
            logger.info(f'Forwarding WS text response to robot: {output.text}')

        if output.media_url:
            logger.info(f'Forwarding WS media response to robot: {output.media_url}')
            payload["media"] = {
                "type": output.media_type or "IMAGE",
                "url": output.media_url,
                "is_loop": bool(output.media_is_loop),
            }

        if not output.text and not output.audio_url and not output.media_url:
            return

        self._server.send_telehealth(device_id, {
            "action": "PLAY_OUTPUT",
            "output": payload
        })

    def forward_ws_outputs(self, device_id, outputs):
        for output in outputs:
            self.forward_ws_output(device_id, output)

    def handle_zmq(self, device_id, protoname, protodata):
        req = zmqSTTRequest()
        req.ParseFromString(protodata)
        self._mark_mqtt_activity(device_id)
        client = self._get_ws_client(device_id)
        with client["io_lock"]:
            ws = client["ws"]
            try:
                was_paused = self.is_stream_paused(device_id)
                # First, poll WS for control/result messages (ASR/CHAT_RESPONSE).
                self._drain_ws_messages(
                    device_id,
                    ws,
                    fallback_uuid=req.uuid,
                    fallback_start_ts=req.timestamp,
                    fallback_audio_bytes=len(req.audio_content),
                    first_timeout=0.01
                )

                if self.is_stream_paused(device_id):
                    logger.debug(f'WS bootstrapped but audio still paused for {device_id}; vad={req.vad}')
                    return
                if was_paused:
                    logger.debug(f'Audio resumed after control drain for {device_id}; vad={req.vad}')

                # Keep only active session for this device to avoid stale memory growth when WS mode is continuous.
                sesskey = (device_id, req.uuid)
                stale_keys = [k for k in self._sessions.keys() if k[0] == device_id and k != sesskey]
                for k in stale_keys:
                    self._sessions.pop(k, None)

                if sesskey not in self._sessions:
                    self._sessions[sesskey] = STTSession(self, sesskey[0], sesskey[1])
                total_sess_bytes = self._sessions[sesskey].on_request(req)
                self._update_pending_meta(device_id, req.uuid, self._sessions[sesskey]._start_ts, total_sess_bytes)
                logger.debug(f'ZMQ Speech VAD: {req.vad} TotalBytes: {total_sess_bytes}')

                if LOG_WAV and req.vad == req.VADState.END_OF_SPEECH:
                    logfile = f'{req.uuid}.wav'
                    with wave.open(logfile, 'wb') as wav_file:
                        wav_file.setnchannels(WS_AUDIO_CHANNELS)
                        wav_file.setsampwidth(2)
                        wav_file.setframerate(WS_AUDIO_SAMPLE_RATE)
                        wav_file.writeframes(self._sessions[sesskey]._stream_bytes)
                    logger.info(f'Wrote audio data to {logfile}')

                outgoing_audio = bytes(req.audio_content)

                if not client.get("stream_open"):
                    self._send_ws_start(ws)
                    client["stream_open"] = True

                if client.get("stream_open"):
                    self._send_ws_audio_chunks(client, outgoing_audio)

                self._drain_ws_messages(
                    device_id,
                    ws,
                    fallback_uuid=req.uuid,
                    fallback_start_ts=req.timestamp,
                    fallback_audio_bytes=total_sess_bytes,
                    first_timeout=0.01
                )
            except Exception:
                self._drop_ws_client(device_id)
                raise
