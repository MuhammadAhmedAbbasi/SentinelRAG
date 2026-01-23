import os
import sys
from pathlib import Path
import websockets
import asyncio
from dotenv import load_dotenv
import json

project_root = os.path.abspath(os.getcwd())
src_path = os.path.join(os.getcwd(), "src")

sys.path.append(src_path)
sys.path.append(project_root)

from src.handler.offline_handler import sentirag_handler

env_path = Path(project_root) / '.env'
load_dotenv(env_path)

async def websocket_service():
    print("Websocket Started")
    server = await websockets.serve(sentirag_handler, host = "0.0.0.0", port = 8000)
    await server.wait_closed()

if __name__ == "__main__":
    asyncio.run(websocket_service())