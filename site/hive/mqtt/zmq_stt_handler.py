from .moxie_zmq_handler import ZMQHandler
from .protos.embodied.perception.audio.zmqSTT_pb2 import zmqSTTRequest,zmqSTTResponse
import time
import logging
import concurrent.futures
import json
import base64
import os
import ssl
from .ws_response_handler import WSResponseHandler, WSRobotOutput, make_audio_markup

try:
    import websocket
except ImportError:
    websocket = None

LOG_WAV=False
WS_STT_ENDPOINT = os.getenv(
    'OPENMOXIE_STT_WS_ENDPOINT',
    ''
).strip()
WS_AUDIO_CHUNK_BYTES = 4096
WS_AUDIO_SAMPLE_RATE = 16000
WS_AUDIO_CHANNELS = 1
WS_AUDIO_ENCODING = 'opus'
WS_CONNECT_TIMEOUT = 20.0
WS_RECV_TIMEOUT = 2.0
WS_FINAL_WAIT_SECONDS = 8.0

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
                "chunk_size": WS_AUDIO_CHUNK_BYTES,
            },
            "sample_rate": WS_AUDIO_SAMPLE_RATE,
            "channels": WS_AUDIO_CHANNELS,
            "encoding": WS_AUDIO_ENCODING,
            "chunk_size": WS_AUDIO_CHUNK_BYTES,
        }))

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
            "chunk_size": WS_AUDIO_CHUNK_BYTES,
        }))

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
            if ingest.transcript:
                final_text = ingest.transcript

            if ingest.robot_output:
                self._parent.forward_ws_output(self._device_id, ingest.robot_output)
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
        if websocket is None:
            raise RuntimeError('Missing dependency websocket-client. Please install from requirements.txt')
        if not WS_STT_ENDPOINT:
            raise RuntimeError('Missing OPENMOXIE_STT_WS_ENDPOINT environment variable')

        # Try binary streaming first; if the endpoint requires JSON audio frames, fallback to base64 JSON chunks.
        send_modes = [self._send_binary_stream, self._send_base64_stream]
        last_error = None
        for send_mode in send_modes:
            ws = None
            try:
                ws = websocket.create_connection(
                    WS_STT_ENDPOINT,
                    timeout=WS_CONNECT_TIMEOUT,
                    sslopt={"cert_reqs": ssl.CERT_REQUIRED}
                )
                ws.settimeout(WS_RECV_TIMEOUT)
                send_mode(ws, self._stream_bytes)
                text, got_any_message, pushed_robot_output = self._recv_transcript(ws)
                if text or pushed_robot_output:
                    return text
                if got_any_message:
                    return ""
            except Exception as e:
                last_error = e
            finally:
                if ws:
                    try:
                        ws.close()
                    except Exception:
                        pass

        if last_error:
            raise last_error
        return ""
    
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
            logfile = f'{self._session_id}.bin'
            with open(logfile, 'wb') as f:
                f.write(self._stream_bytes)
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

    def forward_ws_output(self, device_id, output: WSRobotOutput):
        if output.audio_url:
            logger.info(f'Forwarding WS audio response to robot: {output.audio_url}')
            markup = make_audio_markup(output.audio_url, output.text)
            self._server.send_telehealth(device_id, {
                "action": "PLAY_OUTPUT",
                "output": {
                    "text": output.text,
                    "markup": markup
                }
            })
            return

        if output.text:
            logger.info(f'Forwarding WS text response to robot: {output.text}')
            self._server.send_telehealth_speech(device_id, output.text, "HAPPY", 0.6)

    def handle_zmq(self, device_id, protoname, protodata):
        req = zmqSTTRequest()
        req.ParseFromString(protodata)
        sesskey = ( device_id, req.uuid )
        if sesskey not in self._sessions:
            self._sessions[sesskey] = STTSession(self, sesskey[0], sesskey[1])
        total_sess_bytes = self._sessions[sesskey].on_request(req)
        # every time we reach EOS, we background it for work
        logger.debug(f'ZMQ Speech VAD: {req.vad} TotalBytes: {total_sess_bytes}')
        if req.vad == req.VADState.END_OF_SPEECH:
            logger.info(f'Session reached END OF SPEECH')
            # session is done, do the work
            sess = self._sessions.pop(sesskey)
            self._worker_queue.submit(sess.perform)
