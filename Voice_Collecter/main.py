from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import logging
import os
import sys
from logging.handlers import RotatingFileHandler

# 프로젝트 루트를 경로에 추가 (파일 직접 실행 대비)
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from Voice_Collecter.database import engine, Base
from Voice_Collecter.routers import upload, predict
from Voice_Collecter.services.inference import AlcoholDetector

# 📝 서버 로그를 파일에 기록하기 위한 설정
LOG_DIR = os.path.join(CURRENT_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "server.log")

# 5MB 크기로 최대 5개까지 로테이팅 보관하는 핸들러 생성 (한글 깨짐 방지를 위해 utf-8)
file_handler = RotatingFileHandler(LOG_FILE, maxBytes=5*1024*1024, backupCount=5, encoding="utf-8")
file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))

# Uvicorn의 로거들에 파일 핸들러 추가
for logger_name in ["uvicorn", "uvicorn.error", "uvicorn.access"]:
    logging.getLogger(logger_name).addHandler(file_handler)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """서버 시작/종료 시 실행되는 lifespan 이벤트 핸들러."""
    # --- startup ---
    print("⏳ Connecting to Database and creating tables...")
    try:
        Base.metadata.create_all(bind=engine)
        print("✅ Database tables confirmed/created.")
    except Exception as e:
        print(f"❌ Database error during startup: {e}")

    print("⏳ Loading AI model (WavLM Contrastive)...")
    try:
        weight_path = os.path.join(PROJECT_ROOT, "weights", "wavlm_phase2_contrastive_best_final.pth")
        app.state.detector = AlcoholDetector(weight_path=weight_path)
        print("✅ AI model loaded successfully!")
    except Exception as e:
        print(f"❌ AI model loading failed: {e}")
        app.state.detector = None

    yield  # 서버 실행 중

    # --- shutdown (필요 시 정리 로직 추가) ---
    print("🛑 Server shutting down.")


app = FastAPI(lifespan=lifespan)

# 경로 설정
TEMPLATES_DIR = os.path.join(CURRENT_DIR, "templates")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

# 라우터 등록
app.include_router(upload.router)
app.include_router(predict.router)

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

if __name__ == '__main__':
    import uvicorn
    print("\n" + "="*50)
    print("🚀 Starting FastAPI server...")
    print("📍 URL: http://127.0.0.1:5000/")
    print("="*50 + "\n")
    uvicorn.run("Voice_Collecter.main:app", host="0.0.0.0", port=5000, reload=True)
