import asyncio
import json
import websockets
import base64
from src.models.audio_transcription import OfflineAudioTranscription
from src.models.sentinel_rag import SentinelRAG

HEARTBEAT = 5

async def HeartBeat(websocket):
    try:
        while True:
            try:
                heartbeat = {"Ping": "HEARTBEAT", "result": ""}
                data = json.dumps(heartbeat)
                await websocket.send(data)
                await asyncio.sleep(HEARTBEAT)
            except websockets.exceptions.ConnectionClosed:
                break
    except Exception as e:
        print(f"Heartbeat Error: {e}")

async def sentirag_handler(websocket):
    print("Handler Created")
    heartbeat_task = asyncio.create_task(HeartBeat(websocket))

    # Initialize models (Note: RAG initialized without ID)
    transcription_model = OfflineAudioTranscription()
    agentic_rag = SentinelRAG() 

    try:
        async for message in websocket:
            try:
                payload = json.loads(message)
                
                # --- 1. Validate User ID (Compulsory) ---
                user_id = payload.get("user_id")
                if not user_id:
                    error_msg = {"error": "Authentication Failed: user_id is missing."}
                    await websocket.send(json.dumps(error_msg))
                    continue # Skip processing this message

                msg_format = payload.get("format")
                data_content = payload.get("data")
                mode = payload.get("mode")
                
                response_payload = {}

                # --- 2. Handle Audio (Transcription Only) ---
                if msg_format == "audio":
                    print(f"User {user_id}: Received Audio. Transcribing...")
                    audio_bytes = base64.b64decode(data_content)
                    
                    transcribed_text = await asyncio.to_thread(transcription_model.transcribe, audio_bytes)
                    
                    response_payload = {
                        "type": "transcription",
                        "result": transcribed_text
                    }

                # --- 3. Handle Text (RAG Execution) ---
                elif msg_format == "text":
                    print(f"User {user_id}: RAG Request -> {data_content}")
                    
                    # Pass user_id dynamically during invoke
                    response = await asyncio.to_thread(
                        agentic_rag.invoke, 
                        data_content, 
                        user_id=user_id,
                        mode = mode
                    )
                    
                    response_payload = {
                        "type": "response",
                        "result": response
                    }

                else:
                    response_payload = {"error": "Unknown format"}

                await websocket.send(json.dumps(response_payload))

            except json.JSONDecodeError:
                print("Failed to decode JSON")
            except Exception as e:
                print(f"Error: {e}")
                await websocket.send(json.dumps({"error": str(e)}))

    except websockets.exceptions.ConnectionClosed:
        print("Connection closed")
    finally:
        heartbeat_task.cancel()