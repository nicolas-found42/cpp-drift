const gamesList = document.querySelector("#games");
const statusLine = document.querySelector("#status");
const tileTemplate = document.querySelector("#game-tile");

function renderGame(game) {
  const item = tileTemplate.content.firstElementChild.cloneNode(true);
  const link = item.querySelector(".game");
  const cover = item.querySelector(".cover");
  link.href = `cpp-drift-garage://play/${encodeURIComponent(game.id)}`;
  link.setAttribute("aria-label", `Launch ${game.name}`);
  item.querySelector(".game-name").textContent = game.name;
  item.querySelector(".game-detail").textContent = game.detail;

  const icon = game.icon ?? "garage-covers.webp";
  const tile = game.tile ?? (game.icon ? null : 5);
  cover.style.backgroundImage = `url("hub/icons/${encodeURIComponent(icon)}")`;
  if (Number.isInteger(tile)) {
    cover.style.backgroundSize = "300% 200%";
    cover.style.backgroundPosition = `${tile % 3 * 50}% ${Math.floor(tile / 3) * 100}%`;
  }
  return item;
}

if (Array.isArray(globalThis.driftGames) && globalThis.driftGames.length > 0) {
  gamesList.replaceChildren(...globalThis.driftGames.map(renderGame));
} else {
  statusLine.textContent = "Add a game to hub/games.js to get started.";
}
