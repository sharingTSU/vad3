import asyncio
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from audio_recorder import AudioRecorder
from latency_stats import LatencyStats


app = FastAPI(title="VAD Audio Streamer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUT_DIR = Path("./output")
OUTPUT_DIR.mkdir(exist_ok=True)


class AudioSession:
    def __init__(self, session_id: str):
        self.session_id = session_id
        self.latency_stats = LatencyStats()
        self.audio_recorder = AudioRecorder(sample_rate=16000, channels=1, sample_width=2)
        self.is_active = False
        self.is_speaking = False
        self.segment_count = 0
        self.segments_info: List[Dict[str, Any]] = []
        self.session_dir = OUTPUT_DIR / session_id
        self.session_dir.mkdir(exist_ok=True)
    
    def record_latency(self, send_timestamp: float) -> float:
        receive_timestamp = time.time() * 1000
        latency_ms = receive_timestamp - send_timestamp
        self.latency_stats.add_latency(latency_ms, send_timestamp)
        return latency_ms
    
    def start_segment(self):
        self.is_speaking = True
        self.audio_recorder.start_segment()
    
    def add_audio_data(self, audio_data: bytes):
        if self.is_speaking:
            self.audio_recorder.add_audio_data(audio_data)
    
    def end_segment(self) -> Optional[Dict[str, Any]]:
        if not self.is_speaking:
            return None
        
        self.is_speaking = False
        wav_data = self.audio_recorder.end_segment()
        
        if wav_data is None:
            return None
        
        self.segment_count += 1
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"segment_{self.segment_count:04d}_{timestamp}.wav"
        filepath = self.session_dir / filename
        
        with open(filepath, "wb") as f:
            f.write(wav_data)
        
        segment_info = {
            "segment_id": self.segment_count,
            "filename": filename,
            "filepath": str(filepath),
            "timestamp": time.time() * 1000,
            "duration_ms": None
        }
        self.segments_info.append(segment_info)
        
        return segment_info
    
    def get_statistics(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "segment_count": self.segment_count,
            "segments": self.segments_info,
            "latency": self.latency_stats.get_all_statistics()
        }
    
    def export_latency_data(self) -> str:
        return self.latency_stats.export_latency_data()


class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.sessions: Dict[str, AudioSession] = {}
    
    async def connect(self, websocket: WebSocket) -> str:
        await websocket.accept()
        session_id = str(uuid.uuid4())
        self.active_connections[session_id] = websocket
        self.sessions[session_id] = AudioSession(session_id)
        return session_id
    
    def disconnect(self, session_id: str):
        if session_id in self.active_connections:
            del self.active_connections[session_id]
    
    def get_session(self, session_id: str) -> Optional[AudioSession]:
        return self.sessions.get(session_id)


manager = ConnectionManager()


@app.get("/")
async def index():
    return FileResponse("static/index.html")


@app.get("/api/sessions/{session_id}/stats")
async def get_session_stats(session_id: str):
    session = manager.get_session(session_id)
    if not session:
        return {"error": "Session not found"}
    return session.get_statistics()


@app.get("/api/sessions/{session_id}/latency-export")
async def export_latency(session_id: str):
    session = manager.get_session(session_id)
    if not session:
        return {"error": "Session not found"}
    
    csv_data = session.export_latency_data()
    filename = f"latency_{session_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    filepath = OUTPUT_DIR / filename
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(csv_data)
    
    return {
        "success": True,
        "filename": filename,
        "filepath": str(filepath)
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    session_id = await manager.connect(websocket)
    session = manager.get_session(session_id)
    
    try:
        await websocket.send_json({
            "type": "connected",
            "session_id": session_id
        })
        
        while True:
            try:
                data = await websocket.receive_text()
                message = json.loads(data)
                
                msg_type = message.get("type")
                
                if msg_type == "start":
                    session.is_active = True
                    print(f"[{session_id}] Session started")
                    await websocket.send_json({
                        "type": "started",
                        "session_id": session_id
                    })
                
                elif msg_type == "audio":
                    if not session.is_active:
                        continue
                    
                    audio_data = message.get("audioData", "")
                    send_timestamp = message.get("timestamp", 0)
                    
                    try:
                        import base64
                        audio_bytes = base64.b64decode(audio_data)
                    except Exception as e:
                        print(f"[{session_id}] Failed to decode audio: {e}")
                        continue
                    
                    latency_ms = session.record_latency(send_timestamp)
                    
                    session.add_audio_data(audio_bytes)
                    
                    await websocket.send_json({
                        "type": "latency",
                        "latency_ms": latency_ms,
                        "send_timestamp": send_timestamp,
                        "receive_timestamp": time.time() * 1000
                    })
                
                elif msg_type == "speech_start":
                    if not session.is_active:
                        continue
                    
                    session.start_segment()
                    print(f"[{session_id}] Speech segment started")
                    await websocket.send_json({
                        "type": "speech_started",
                        "segment_id": session.segment_count + 1
                    })
                
                elif msg_type == "speech_end":
                    if not session.is_active:
                        continue
                    
                    segment_info = session.end_segment()
                    if segment_info:
                        print(f"[{session_id}] Speech segment ended: {segment_info['filename']}")
                        await websocket.send_json({
                            "type": "speech_ended",
                            "segment_info": segment_info
                        })
                
                elif msg_type == "stop":
                    if session.is_active and session.is_speaking:
                        session.end_segment()
                    
                    session.is_active = False
                    stats = session.get_statistics()
                    
                    print(f"[{session_id}] Session stopped. Stats: {stats['latency']}")
                    
                    await websocket.send_json({
                        "type": "stopped",
                        "statistics": stats
                    })
                
                elif msg_type == "ping":
                    await websocket.send_json({
                        "type": "pong",
                        "timestamp": time.time() * 1000
                    })
                
            except json.JSONDecodeError:
                print(f"[{session_id}] Invalid JSON message")
                continue
            
    except WebSocketDisconnect:
        print(f"[{session_id}] WebSocket disconnected")
        if session.is_active and session.is_speaking:
            session.end_segment()
        manager.disconnect(session_id)
    
    except Exception as e:
        print(f"[{session_id}] Error: {e}")
        manager.disconnect(session_id)


static_dir = Path("static")
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
