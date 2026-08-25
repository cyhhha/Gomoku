"""FastAPI adapter between the browser and the game rules."""

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from gomoku.game import GameState, IllegalMoveError, Move
from gomoku.search import SearchResult
from gomoku.web.ai import AIService
from gomoku.web.session import GameSession

FRONTEND_DIR = Path(__file__).resolve().parents[3] / "frontend"

app = FastAPI(title="Gomoku")
session = GameSession()
ai_service = AIService()


class MoveRequest(BaseModel):
    row: int
    column: int


def state_data(
    state: GameState,
    search_result: SearchResult | None = None,
) -> dict[str, Any]:
    last_move = None
    if state.last_move is not None:
        last_move = {
            "row": state.last_move.row,
            "column": state.last_move.column,
        }

    data: dict[str, Any] = {
        "board": state.board.tolist(),
        "current_player": state.current_player.name,
        "outcome": state.outcome.value,
        "last_move": last_move,
        "ai_available": ai_service.is_available,
    }
    if search_result is not None:
        ranked = sorted(
            search_result.action_stats,
            key=lambda item: item.visit_count,
            reverse=True,
        )
        data["search"] = [
            {
                "row": item.move.row,
                "column": item.move.column,
                "prior": item.prior,
                "visits": item.visit_count,
                "value": item.q_value,
            }
            for item in ranked[:10]
        ]
    return data


@app.get("/api/game")
def get_game() -> dict[str, Any]:
    return state_data(session.state)


@app.post("/api/move")
def make_move(request: MoveRequest) -> dict[str, Any]:
    try:
        state = session.play_move(Move(request.row, request.column))
    except IllegalMoveError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return state_data(state)


@app.post("/api/reset")
def reset_game() -> dict[str, Any]:
    return state_data(session.reset())


@app.post("/api/ai-move")
def make_ai_move() -> dict[str, Any]:
    if session.state.is_terminal:
        raise HTTPException(status_code=400, detail="cannot play after the game has ended")
    try:
        move, result = ai_service.select_move(session.state)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    state = session.play_move(move)
    return state_data(state, result)


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
