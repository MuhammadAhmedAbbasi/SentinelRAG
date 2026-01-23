import pyaudio
import websockets
import asyncio
import json

URL = "ws://localhost:8000"
FORMAT = pyaudio.paInt16
CHANNEL = 1
TIME = 7500
SAMPLE_RATE = 16000
CHUNK_SIZE = int(SAMPLE_RATE * (1/1000) * TIME)


async def send_bytes(websocket, stream):
    data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
    await websocket.send(data)
    print("Data Sent")
    await asyncio.sleep(TIME/1000.0)
    

async def receive_data(websocket):
    try:
        while True:
            # Wait for any message from the server
            raw_response = await websocket.recv()
            response = json.loads(raw_response)
            
            # Filter out heartbeats
            if response.get("Ping") == "HEARTBEAT":
                print("Heartbeat received, waiting for real data...")
                continue
            
            print(f"Final AI Response: {response.get('result')}")
            break # Exit loop once we get the actual RAG result
    except asyncio.TimeoutError:
        print("Timeout: Server took too long to respond.")
    


async def send_and_receive_data():
    async with websockets.connect(URL) as websocket:

        p = pyaudio.PyAudio()

        stream = p.open(format=FORMAT,
                channels=CHANNEL,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE)
        await  send_bytes(websocket, stream)
        await receive_data(websocket)

        stream.stop_stream()
        stream.close()
        p.terminate()

if __name__ == "__main__":
    asyncio.run(send_and_receive_data())