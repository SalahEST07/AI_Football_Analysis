from fastapi import FastAPI

app = FastAPI()

@app.post("/analyze")
def analyze_video(video_path:str):
    return {"status":"processing"}
