import os
import json
import asyncio
import websockets
from typing import Dict, List
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
import httpx
from openai import AsyncOpenAI
from dotenv import load_dotenv
import tempfile
import io
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import base64
import logging

# Load environment variables
load_dotenv()

app = FastAPI(title="LazyBum AI Classroom Assistant")

# OpenAI client setup
client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []
        self.openai_connections: Dict[WebSocket, any] = {}
        self.transcript_buffer: List[str] = []
        self.full_transcript: str = ""

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        if websocket in self.openai_connections:
            del self.openai_connections[websocket]

    async def send_personal_message(self, message: dict, websocket: WebSocket):
        try:
            await websocket.send_json(message)
        except Exception as e:
            logger.error(f"Error sending message: {e}")

    async def broadcast(self, message: dict):
        for connection in self.active_connections:
            await self.send_personal_message(message, connection)

    def add_to_transcript(self, text: str):
        self.transcript_buffer.append(text)
        self.full_transcript += " " + text
        # Keep only recent transcript for context (last 100 items)
        if len(self.transcript_buffer) > 100:
            self.transcript_buffer.pop(0)

    def get_recent_context(self, max_words: int = 300) -> str:
        recent_text = " ".join(self.transcript_buffer[-20:])  # Last ~20 segments
        words = recent_text.split()
        if len(words) > max_words:
            words = words[-max_words:]
        return " ".join(words)

manager = ConnectionManager()

# System prompt for real-time analysis
REALTIME_PROMPT = """You are an AI assistant helping students in a live lecture. Based on the recent transcript segment, provide:

1. A helpful answer or explanation that addresses what the lecturer just said
2. A thoughtful question that would help the student understand the topic better

Respond in this exact JSON format:
{
    "answer_to_lecturer": "Your helpful explanation or clarification",
    "question_for_student": "A thoughtful question to ask"
}

Keep responses concise but insightful. Focus on the most recent content."""

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await manager.connect(websocket)
    openai_ws = None
    
    try:
        # Connect to OpenAI Realtime API
        openai_ws = await connect_to_openai_realtime()
        manager.openai_connections[websocket] = openai_ws
        
        # Start OpenAI message handler
        asyncio.create_task(handle_openai_messages(openai_ws, websocket))
        
        while True:
            data = await websocket.receive_json()
            
            if data["type"] == "audio_stream":
                # Stream audio directly to OpenAI
                audio_data = base64.b64decode(data["audio"])
                await send_audio_to_openai(openai_ws, audio_data)
            
            elif data["type"] == "generate_notes":
                await generate_lecture_notes(websocket)
                
    except WebSocketDisconnect:
        if openai_ws:
            await openai_ws.close()
        manager.disconnect(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        if openai_ws:
            await openai_ws.close()
        manager.disconnect(websocket)

async def connect_to_openai_realtime():
    """Connect to OpenAI Realtime API"""
    try:
        headers = {
            "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}",
            "OpenAI-Beta": "realtime=v1"
        }
        
        uri = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview-2024-10-01"
        openai_ws = await websockets.connect(uri, extra_headers=headers)
        
        # Send session configuration
        session_config = {
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "instructions": REALTIME_PROMPT,
                "voice": "alloy",
                "input_audio_format": "pcm16",
                "output_audio_format": "pcm16",
                "input_audio_transcription": {
                    "model": "whisper-1"
                }
            }
        }
        
        await openai_ws.send(json.dumps(session_config))
        logger.info("Connected to OpenAI Realtime API")
        return openai_ws
        
    except Exception as e:
        logger.error(f"Failed to connect to OpenAI Realtime API: {e}")
        raise

async def send_audio_to_openai(openai_ws, audio_data: bytes):
    """Send audio data to OpenAI Realtime API"""
    try:
        audio_message = {
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(audio_data).decode()
        }
        await openai_ws.send(json.dumps(audio_message))
    except Exception as e:
        logger.error(f"Error sending audio to OpenAI: {e}")

async def handle_openai_messages(openai_ws, client_ws: WebSocket):
    """Handle messages from OpenAI Realtime API"""
    try:
        async for message in openai_ws:
            data = json.loads(message)
            
            if data["type"] == "input_audio_buffer.speech_started":
                await manager.send_personal_message({
                    "type": "speech_started"
                }, client_ws)
                
            elif data["type"] == "input_audio_buffer.speech_stopped":
                await manager.send_personal_message({
                    "type": "speech_stopped" 
                }, client_ws)
                
            elif data["type"] == "conversation.item.input_audio_transcription.completed":
                transcript = data.get("transcript", "")
                if transcript.strip():
                    manager.add_to_transcript(transcript)
                    await manager.send_personal_message({
                        "type": "transcript",
                        "text": transcript
                    }, client_ws)
                    
                    # Trigger AI analysis
                    await generate_realtime_analysis(client_ws)
                    
            elif data["type"] == "response.text.delta":
                content = data.get("delta", "")
                await manager.send_personal_message({
                    "type": "ai_stream_chunk",
                    "content": content
                }, client_ws)
                
            elif data["type"] == "error":
                logger.error(f"OpenAI Realtime API error: {data}")
                await manager.send_personal_message({
                    "type": "error",
                    "message": f"OpenAI error: {data.get('error', {}).get('message', 'Unknown error')}"
                }, client_ws)
                
    except Exception as e:
        logger.error(f"Error handling OpenAI messages: {e}")

async def generate_realtime_analysis(websocket: WebSocket):
    """Generate AI analysis using regular GPT API"""
    try:
        context = manager.get_recent_context()
        if not context.strip():
            return
            
        stream = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": REALTIME_PROMPT},
                {"role": "user", "content": f"Recent transcript: {context}"}
            ],
            temperature=0.7,
            stream=True
        )
        
        response_buffer = ""
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                response_buffer += content
        
        # Parse and send analysis
        try:
            if response_buffer.strip():
                json_start = response_buffer.find('{')
                json_end = response_buffer.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    json_str = response_buffer[json_start:json_end]
                    parsed_response = json.loads(json_str)
                    
                    await manager.send_personal_message({
                        "type": "ai_analysis",
                        "data": parsed_response
                    }, websocket)
        except json.JSONDecodeError:
            pass
            
    except Exception as e:
        logger.error(f"AI analysis error: {e}")

async def process_audio_chunk(audio_data: bytes, websocket: WebSocket):
    try:
        # Create temporary file for audio
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_data)
            temp_file_path = temp_file.name

        # Transcribe with Whisper
        with open(temp_file_path, "rb") as audio_file:
            transcript = await client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="text"
            )
        
        # Clean up temp file
        os.unlink(temp_file_path)
        
        if transcript.strip():
            # Add to transcript buffer
            manager.add_to_transcript(transcript.strip())
            
            # Send transcript to client
            await manager.send_personal_message({
                "type": "transcript",
                "text": transcript.strip()
            }, websocket)
            
            # Get AI analysis
            await generate_realtime_analysis(websocket)
            
    except Exception as e:
        await manager.send_personal_message({
            "type": "error",
            "message": f"Transcription error: {str(e)}"
        }, websocket)

async def generate_realtime_analysis(websocket: WebSocket):
    try:
        context = manager.get_recent_context()
        if not context.strip():
            return
            
        # Create streaming completion
        stream = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": REALTIME_PROMPT},
                {"role": "user", "content": f"Recent transcript: {context}"}
            ],
            temperature=0.7,
            stream=True
        )
        
        # Stream response back to client
        response_buffer = ""
        async for chunk in stream:
            if chunk.choices[0].delta.content:
                content = chunk.choices[0].delta.content
                response_buffer += content
                
                # Send chunk to client
                await manager.send_personal_message({
                    "type": "ai_stream_chunk",
                    "content": content
                }, websocket)
        
        # Try to parse complete response
        try:
            if response_buffer.strip():
                # Clean up response to extract JSON
                json_start = response_buffer.find('{')
                json_end = response_buffer.rfind('}') + 1
                if json_start != -1 and json_end > json_start:
                    json_str = response_buffer[json_start:json_end]
                    parsed_response = json.loads(json_str)
                    
                    await manager.send_personal_message({
                        "type": "ai_analysis",
                        "data": parsed_response
                    }, websocket)
        except json.JSONDecodeError:
            # If JSON parsing fails, send raw response
            await manager.send_personal_message({
                "type": "ai_response_raw",
                "content": response_buffer
            }, websocket)
            
    except Exception as e:
        await manager.send_personal_message({
            "type": "error",
            "message": f"AI analysis error: {str(e)}"
        }, websocket)

async def generate_lecture_notes(websocket: WebSocket):
    try:
        notes_prompt = """Generate comprehensive, well-structured lecture notes based on the following transcript. 
        Include:
        - Key concepts and definitions
        - Important examples
        - Main takeaways
        - Summary points
        
        Format as clear, organized text suitable for study notes."""
        
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": notes_prompt},
                {"role": "user", "content": f"Lecture transcript: {manager.full_transcript}"}
            ],
            temperature=0.3
        )
        
        notes_content = response.choices[0].message.content
        
        # Generate PDF
        pdf_path = create_pdf_notes(notes_content)
        
        await manager.send_personal_message({
            "type": "notes_generated",
            "pdf_url": f"/download-notes?file={os.path.basename(pdf_path)}"
        }, websocket)
        
    except Exception as e:
        await manager.send_personal_message({
            "type": "error",
            "message": f"Notes generation error: {str(e)}"
        }, websocket)

def create_pdf_notes(content: str) -> str:
    # Create PDF with reportlab
    temp_dir = tempfile.gettempdir()
    pdf_filename = f"lecture_notes_{int(asyncio.get_event_loop().time())}.pdf"
    pdf_path = os.path.join(temp_dir, pdf_filename)
    
    c = canvas.Canvas(pdf_path, pagesize=letter)
    width, height = letter
    
    # Add title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Lecture Notes")
    
    # Add content
    c.setFont("Helvetica", 12)
    y_position = height - 100
    
    lines = content.split('\n')
    for line in lines:
        if y_position < 50:  # Start new page
            c.showPage()
            c.setFont("Helvetica", 12)
            y_position = height - 50
            
        # Handle long lines by wrapping
        if len(line) > 80:
            words = line.split(' ')
            current_line = ""
            for word in words:
                if len(current_line + word) > 80:
                    c.drawString(50, y_position, current_line.strip())
                    y_position -= 20
                    current_line = word + " "
                else:
                    current_line += word + " "
            if current_line.strip():
                c.drawString(50, y_position, current_line.strip())
                y_position -= 20
        else:
            c.drawString(50, y_position, line)
            y_position -= 20
    
    c.save()
    return pdf_path

@app.get("/download-notes")
async def download_notes(file: str):
    temp_dir = tempfile.gettempdir()
    file_path = os.path.join(temp_dir, file)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(
        file_path,
        media_type="application/pdf",
        filename="lecture_notes.pdf"
    )

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
async def read_root():
    return HTMLResponse(open("static/index.html").read())

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)), reload=True)
