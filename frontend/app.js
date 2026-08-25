const boardCanvas = document.querySelector("#board");
const context = boardCanvas.getContext("2d");
const statusText = document.querySelector("#game-status");
const turnStone = document.querySelector("#turn-stone");
const message = document.querySelector("#message");
const resetButton = document.querySelector("#reset-button");
const aiButton = document.querySelector("#ai-button");
const gameMode = document.querySelector("#game-mode");

let game = null;
let drawing = null;
let requestPending = false;

async function request(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.detail || "请求失败");
  }
  return data;
}

function setMessage(text, isError = false) {
  message.textContent = text;
  message.classList.toggle("error", isError);
}

function updateControls() {
  aiButton.hidden = gameMode.value !== "manual";
  aiButton.disabled =
    requestPending || !game || game.outcome !== "ongoing" || !game.ai_available;
  resetButton.disabled = requestPending;
  gameMode.disabled = requestPending;
}

function humanColor() {
  if (gameMode.value === "human-black") {
    return "BLACK";
  }
  if (gameMode.value === "human-white") {
    return "WHITE";
  }
  return null;
}

function isHumanTurn() {
  const color = humanColor();
  return color === null || game?.current_player === color;
}

function isAiTurn() {
  const color = humanColor();
  return (
    color !== null &&
    game?.outcome === "ongoing" &&
    game.current_player !== color
  );
}

function updateStatus() {
  if (!game) {
    return;
  }

  turnStone.className = "turn-stone";
  boardCanvas.classList.toggle("finished", game.outcome !== "ongoing");
  updateControls();

  if (game.outcome === "black_win") {
    statusText.textContent = "黑方获胜";
    turnStone.classList.add("black");
    setMessage("本局结束，可以重新开始。", false);
  } else if (game.outcome === "white_win") {
    statusText.textContent = "白方获胜";
    turnStone.classList.add("white");
    setMessage("本局结束，可以重新开始。", false);
  } else if (game.outcome === "draw") {
    statusText.textContent = "和棋";
    turnStone.classList.add("finished");
    setMessage("棋盘已满，可以重新开始。", false);
  } else if (game.current_player === "BLACK") {
    statusText.textContent = "黑方落子";
    turnStone.classList.add("black");
    setMessage(isHumanTurn() ? "轮到你落子。" : "等待 AI 落子。", false);
  } else {
    statusText.textContent = "白方落子";
    turnStone.classList.add("white");
    setMessage(isHumanTurn() ? "轮到你落子。" : "等待 AI 落子。", false);
  }
}

function resizeCanvas() {
  const size = Math.max(280, Math.round(boardCanvas.clientWidth));
  const ratio = window.devicePixelRatio || 1;
  boardCanvas.width = Math.round(size * ratio);
  boardCanvas.height = Math.round(size * ratio);
  context.setTransform(ratio, 0, 0, ratio, 0, 0);

  const boardSize = game?.board.length || 15;
  const padding = size * 0.055;
  drawing = {
    size,
    padding,
    cell: (size - padding * 2) / (boardSize - 1),
    boardSize,
  };
  drawBoard();
}

function drawBoard() {
  if (!drawing) {
    return;
  }

  const { size, padding, cell, boardSize } = drawing;
  context.clearRect(0, 0, size, size);
  context.lineWidth = Math.max(1, size / 700);
  context.strokeStyle = "rgba(48, 32, 17, 0.78)";

  for (let index = 0; index < boardSize; index += 1) {
    const position = padding + index * cell;

    context.beginPath();
    context.moveTo(padding, position);
    context.lineTo(size - padding, position);
    context.stroke();

    context.beginPath();
    context.moveTo(position, padding);
    context.lineTo(position, size - padding);
    context.stroke();
  }

  if (boardSize === 15) {
    const starPoints = [
      [3, 3],
      [3, 11],
      [7, 7],
      [11, 3],
      [11, 11],
    ];
    context.fillStyle = "rgba(42, 27, 14, 0.86)";
    for (const [row, column] of starPoints) {
      context.beginPath();
      context.arc(
        padding + column * cell,
        padding + row * cell,
        Math.max(2.3, cell * 0.09),
        0,
        Math.PI * 2,
      );
      context.fill();
    }
  }

  if (!game) {
    return;
  }

  for (let row = 0; row < boardSize; row += 1) {
    for (let column = 0; column < boardSize; column += 1) {
      const player = game.board[row][column];
      if (player !== 0) {
        drawStone(row, column, player);
      }
    }
  }
}

function drawStone(row, column, player) {
  const { padding, cell } = drawing;
  const x = padding + column * cell;
  const y = padding + row * cell;
  const radius = cell * 0.43;

  const gradient = context.createRadialGradient(
    x - radius * 0.34,
    y - radius * 0.38,
    radius * 0.12,
    x,
    y,
    radius,
  );

  if (player === 1) {
    gradient.addColorStop(0, "#555451");
    gradient.addColorStop(0.42, "#242422");
    gradient.addColorStop(1, "#080808");
  } else {
    gradient.addColorStop(0, "#ffffff");
    gradient.addColorStop(0.62, "#f3f1eb");
    gradient.addColorStop(1, "#c9c5bd");
  }

  context.beginPath();
  context.arc(x, y, radius, 0, Math.PI * 2);
  context.fillStyle = gradient;
  context.shadowColor = "rgba(42, 26, 10, 0.32)";
  context.shadowBlur = radius * 0.32;
  context.shadowOffsetY = radius * 0.16;
  context.fill();
  context.shadowColor = "transparent";

  if (game.last_move?.row === row && game.last_move?.column === column) {
    context.beginPath();
    context.arc(x, y, Math.max(2, radius * 0.16), 0, Math.PI * 2);
    context.fillStyle = player === 1 ? "#e7c484" : "#8b5c29";
    context.fill();
  }
}

async function playAt(row, column) {
  requestPending = true;
  boardCanvas.classList.add("busy");
  try {
    game = await request("/api/move", {
      method: "POST",
      body: JSON.stringify({ row, column }),
    });
    updateStatus();
    drawBoard();
    if (isAiTurn()) {
      await performAiMove();
    }
  } catch (error) {
    setMessage(error.message, true);
  } finally {
    requestPending = false;
    boardCanvas.classList.remove("busy");
    updateControls();
  }
}

async function performAiMove() {
  setMessage("AI 正在搜索…", false);
  game = await request("/api/ai-move", { method: "POST" });
  updateStatus();
  drawBoard();
  if (game.search?.length) {
    const best = game.search[0];
    setMessage(
      `AI 搜索：访问 ${best.visits} 次，局面价值 ${best.value.toFixed(3)}`,
      false,
    );
  }
}

aiButton.addEventListener("click", async () => {
  if (!game || requestPending || game.outcome !== "ongoing") {
    return;
  }

  requestPending = true;
  boardCanvas.classList.add("busy");
  updateControls();
  try {
    await performAiMove();
  } catch (error) {
    setMessage(error.message, true);
  } finally {
    requestPending = false;
    boardCanvas.classList.remove("busy");
    updateControls();
  }
});

boardCanvas.addEventListener("pointerdown", (event) => {
  if (
    !game ||
    !drawing ||
    requestPending ||
    game.outcome !== "ongoing" ||
    !isHumanTurn()
  ) {
    return;
  }

  const bounds = boardCanvas.getBoundingClientRect();
  const x = event.clientX - bounds.left;
  const y = event.clientY - bounds.top;
  const column = Math.round((x - drawing.padding) / drawing.cell);
  const row = Math.round((y - drawing.padding) / drawing.cell);

  if (
    row < 0 ||
    row >= drawing.boardSize ||
    column < 0 ||
    column >= drawing.boardSize ||
    game.board[row][column] !== 0
  ) {
    return;
  }

  const targetX = drawing.padding + column * drawing.cell;
  const targetY = drawing.padding + row * drawing.cell;
  if (Math.hypot(x - targetX, y - targetY) <= drawing.cell * 0.48) {
    playAt(row, column);
  }
});

resetButton.addEventListener("click", async () => {
  if (requestPending) {
    return;
  }

  requestPending = true;
  try {
    game = await request("/api/reset", { method: "POST" });
    updateStatus();
    drawBoard();
    if (isAiTurn()) {
      await performAiMove();
    }
  } catch (error) {
    setMessage(error.message, true);
  } finally {
    requestPending = false;
    updateControls();
  }
});

gameMode.addEventListener("change", async () => {
  if (requestPending) {
    return;
  }

  requestPending = true;
  boardCanvas.classList.add("busy");
  updateControls();
  try {
    game = await request("/api/reset", { method: "POST" });
    updateStatus();
    drawBoard();
    if (isAiTurn()) {
      await performAiMove();
    }
  } catch (error) {
    setMessage(error.message, true);
  } finally {
    requestPending = false;
    boardCanvas.classList.remove("busy");
    updateControls();
  }
});

window.addEventListener("resize", resizeCanvas);

async function start() {
  try {
    game = await request("/api/game");
    updateStatus();
    resizeCanvas();
  } catch (error) {
    statusText.textContent = "无法连接棋局";
    turnStone.className = "turn-stone finished";
    setMessage(error.message, true);
  }
}

start();
