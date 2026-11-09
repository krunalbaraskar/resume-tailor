from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from resumepilot_api.http.routers import auth, chat, files, outputs, sessions

app = FastAPI(title="ResumePilot API")

# Lets the Next.js frontend (localhost:3000) call this API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(sessions.router)
app.include_router(files.router)
app.include_router(chat.router)
app.include_router(outputs.router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
